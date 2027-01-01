"""
TUNIM - Agente de conteo (RF-DETR entrenado 2 clases -> Firestore)
==================================================================
VERSION FLUIDA (3 hilos), para que el video NO se congele en CPU:
  - Hilo CAMARA: solo lee y guarda el cuadro MAS NUEVO (descarta viejos -> sin lag).
  - Hilo DETECCION: corre RF-DETR + ByteTrack + conteo por linea, sin frenar el video.
  - Hilo FIRESTORE: sube SOLO numeros a conteo_vivo/{BUS_ID} (login anonimo, sin llaves).
  - Hilo PRINCIPAL: solo dibuja y muestra -> se ve fluido aunque la IA vaya mas lenta.

Cuenta por la clase CUERPO (class_id = 1). Solo cuenta ids de rastreo confirmados
(>=0) para no inflar el conteo con detecciones inestables. El video nunca se guarda.

Licencia: RF-DETR (Apache-2.0) + supervision (MIT). Comercial OK.
Requisitos: pip install rfdetr supervision trackers opencv-python requests
"""

import cv2, time, json, os, threading
from datetime import datetime, timezone
import requests
import supervision as sv
from rfdetr import RFDETRNano
from trackers import ByteTrackTracker

# ============================ CONFIGURACION ============================
ESP32_IP   = "192.168.40.85"
STREAM_URL = f"http://{ESP32_IP}:81/stream"
BUS_ID     = "BUS_001"

MODEL_PATH  = r"C:\tunim\checkpoint_best_total.pth"
NUM_CLASSES = 2
CUERPO_CLASS = 1           # 0 = Cabeza, 1 = Cuerpo  -> contamos CUERPO
CONF = 0.60                # subir a 0.65-0.70 si hay falsos positivos

INFERENCE_WIDTH = 480      # ancho al que se reduce para inferir
INFER_SLEEP = 0.0          # pausa opcional entre detecciones (sube para menos CPU/calor)

LINE_Y_FRAC = 0.50         # posicion de la linea de conteo (0=arriba,1=abajo)
SWAP_DIR    = False        # si suben/bajan salen al reves, ponlo True

API_KEY    = "AIzaSyB79LJkoSH9pGy7H7U3jAyRt0ge_Hm0Jvc"   # config PUBLICA (no es secreto)
PROJECT_ID = "tunim-9064e"
WRITE_EVERY_S = 2.0
STATE_FILE = r"C:\tunim\conteo_estado.json"
# ======================================================================

# --- estado que se sube a Firestore ---
estado = {"suben": 0, "bajan": 0, "aBordo": 0, "camara_ok": False}
estado_lock = threading.Lock()
detener = threading.Event()

# --- ultimo cuadro de la camara (productor: hilo camara) ---
frame_lock = threading.Lock()
frame_actual = {"img": None}

# --- ultimo resultado de deteccion (productor: hilo deteccion) ---
res_lock = threading.Lock()
resultado = {"det": None, "nw": 0, "nh": 0}


# ───────────────────── Firestore (REST, sin llaves) ─────────────────────
def login_anonimo():
    url = f"https://identitytoolkit.googleapis.com/v1/accounts:signUp?key={API_KEY}"
    r = requests.post(url, json={"returnSecureToken": True}, timeout=10)
    if r.status_code != 200:
        print("ERROR FIREBASE AUTH:", r.status_code, r.text[:300])
    r.raise_for_status()
    return r.json()["idToken"]

def escribir(token, s):
    url = (f"https://firestore.googleapis.com/v1/projects/{PROJECT_ID}"
           f"/databases/(default)/documents/conteo_vivo/{BUS_ID}")
    ahora = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    body = {"fields": {
        "placa":       {"stringValue": BUS_ID},
        "suben":       {"integerValue": str(s["suben"])},
        "bajan":       {"integerValue": str(s["bajan"])},
        "aBordo":      {"integerValue": str(s["aBordo"])},
        "actualizado": {"timestampValue": ahora},
        "camara":      {"stringValue": "ok" if s["camara_ok"] else "sin_senal"},
        "deteccion":   {"stringValue": "activa"},
    }}
    try:
        r = requests.patch(url, headers={"Authorization": f"Bearer {token}"}, json=body, timeout=8)
        if r.status_code in (401, 403):
            token = login_anonimo()
            r = requests.patch(url, headers={"Authorization": f"Bearer {token}"}, json=body, timeout=8)
        if r.status_code != 200:
            print("Firestore:", r.status_code, r.text[:140])
    except Exception as e:
        print("Sin red hacia Firestore (se reintenta):", type(e).__name__)
    return token

def firestore_loop():
    token = None
    while not detener.wait(WRITE_EVERY_S):
        if token is None:
            try:
                token = login_anonimo(); print("Login anonimo OK.")
            except Exception as e:
                print("No pude autenticar (reintenta):", type(e).__name__); continue
        with estado_lock:
            s = dict(estado)
        token = escribir(token, s)
        try:
            with open(STATE_FILE, "w") as f:
                json.dump({"suben": s["suben"], "bajan": s["bajan"]}, f)
        except Exception:
            pass


# ───────────────────── Acumulado local ─────────────────────
def cargar_estado():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE) as f:
                d = json.load(f)
                return int(d.get("suben", 0)), int(d.get("bajan", 0))
        except Exception:
            pass
    return 0, 0


# ───────────────────── Hilo CAMARA (siempre el cuadro mas nuevo) ─────────────────────
def abrir_camara():
    cap = cv2.VideoCapture(STREAM_URL)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # menos lag (si el backend lo respeta)
    except Exception:
        pass
    return cap

def grabber_loop():
    cap = abrir_camara()
    fallos = 0
    while not detener.is_set():
        if cap is None or not cap.isOpened():
            with estado_lock: estado["camara_ok"] = False
            time.sleep(1); cap = abrir_camara(); continue
        ret, frame = cap.read()
        if not ret:
            fallos += 1
            with estado_lock: estado["camara_ok"] = False
            if fallos >= 30:
                print("Reconectando camara...")
                cap.release(); time.sleep(1); cap = abrir_camara(); fallos = 0
            continue
        fallos = 0
        with frame_lock:
            frame_actual["img"] = frame          # guarda SOLO el mas nuevo
        with estado_lock:
            estado["camara_ok"] = True
    if cap is not None:
        cap.release()


# ───────────────────── Hilo DETECCION ─────────────────────
def inferencia_loop(model, tracker, base_sube, base_baja):
    line = None
    while not detener.is_set():
        with frame_lock:
            img = frame_actual["img"]
            img = img.copy() if img is not None else None
        if img is None:
            time.sleep(0.02); continue

        h, w = img.shape[:2]
        nw = INFERENCE_WIDTH
        nh = int(h * (nw / w))
        small = cv2.resize(img, (nw, nh))
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        det = model.predict(rgb, threshold=CONF)
        if det.class_id is not None:
            det = det[det.class_id == CUERPO_CLASS]        # solo CUERPO
        det = tracker.update(det, frame=small, timestamp=time.monotonic())

        # Contar SOLO ids confirmados (>=0): evita inflar con detecciones inestables
        if det.tracker_id is not None:
            det_contar = det[det.tracker_id >= 0]
        else:
            det_contar = det

        if line is None:
            y = int(nh * LINE_Y_FRAC)
            line = sv.LineZone(start=sv.Point(0, y), end=sv.Point(nw, y))
        line.trigger(det_contar)

        cur_sube = line.out_count if SWAP_DIR else line.in_count
        cur_baja = line.in_count if SWAP_DIR else line.out_count
        sube = base_sube + cur_sube
        baja = base_baja + cur_baja
        with estado_lock:
            estado.update(suben=sube, bajan=baja, aBordo=max(0, sube - baja))
        with res_lock:
            resultado["det"] = det; resultado["nw"] = nw; resultado["nh"] = nh

        if INFER_SLEEP > 0:
            time.sleep(INFER_SLEEP)


# ───────────────────── Programa principal (solo dibuja y muestra) ─────────────────────
def main():
    print("Cargando RF-DETR...")
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(f"No se encuentra el modelo: {MODEL_PATH}")
    model = RFDETRNano(pretrain_weights=MODEL_PATH, num_classes=NUM_CLASSES)
    tracker = ByteTrackTracker(frame_rate=10, track_activation_threshold=0.50,
                               high_conf_det_threshold=0.60, minimum_consecutive_frames=2)
    print("Modelo cargado.")

    base_sube, base_baja = cargar_estado()
    print(f"Acumulado previo -> suben:{base_sube} bajan:{base_baja}")

    threading.Thread(target=firestore_loop, daemon=True).start()
    threading.Thread(target=grabber_loop, daemon=True).start()
    threading.Thread(target=inferencia_loop, args=(model, tracker, base_sube, base_baja), daemon=True).start()

    print("Iniciando TUNIM... (tecla 'q' para salir)")
    try:
        while not detener.is_set():
            with frame_lock:
                img = frame_actual["img"]
                img = img.copy() if img is not None else None
            if img is None:
                if cv2.waitKey(30) & 0xFF == ord("q"):
                    break
                continue

            with res_lock:
                det = resultado["det"]; nw = resultado["nw"]; nh = resultado["nh"]

            if det is not None and nw > 0:
                h, w = img.shape[:2]
                sx, sy = w / nw, h / nh
                ids = det.tracker_id if det.tracker_id is not None else [None] * len(det)
                for box, tid in zip(det.xyxy, ids):
                    x1, y1, x2, y2 = box
                    x1, x2 = int(x1 * sx), int(x2 * sx)
                    y1, y2 = int(y1 * sy), int(y2 * sy)
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(img, f"id {tid}", (x1, max(18, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                ly = int(int(nh * LINE_Y_FRAC) * sy)
                cv2.line(img, (0, ly), (w, ly), (0, 255, 255), 2)

            with estado_lock:
                s = dict(estado)
            cv2.putText(img, f"Suben:{s['suben']}  Bajan:{s['bajan']}  A bordo:{s['aBordo']}",
                        (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            cv2.imshow("TUNIM - conteo RF-DETR (fluido)", img)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        detener.set()
        time.sleep(0.3)
        cv2.destroyAllWindows()
        print("TUNIM detenido.")


if __name__ == "__main__":
    main()
