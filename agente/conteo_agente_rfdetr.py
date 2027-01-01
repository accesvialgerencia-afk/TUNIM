"""
TUNIM - Agente de conteo (RF-DETR entrenado 2 clases -> Firestore)
==================================================================
Parte de tu codigo que ya detecta bien. Agrega:
  - Seguimiento (ByteTrack) + conteo por cruce de linea.
  - Cuenta por la clase CUERPO (class_id = 1). La clase CABEZA (0) se ignora.
  - Envia SOLO numeros a Firestore (conteo_vivo/{BUS_ID}) en un HILO APARTE,
    para que la red no congele el video (fluidez).
Mantiene tu optimizacion: procesa 1 de cada PROCESS_EVERY cuadros, inferencia
a INFERENCE_WIDTH px. El video nunca se guarda; a la nube solo van numeros.

Licencia: RF-DETR (Apache-2.0) + supervision/ByteTrack (MIT). Comercial OK.

Requisitos:
    pip install rfdetr supervision opencv-python requests

Requiere la regla de Firestore de conteo_vivo YA publicada (hecho).
"""

import cv2, time, json, os, threading
from datetime import datetime, timezone
import requests
import supervision as sv
from rfdetr import RFDETRNano

# ============================ CONFIGURACION ============================
ESP32_IP   = "192.168.40.85"
STREAM_URL = f"http://{ESP32_IP}:81/stream"
BUS_ID     = "BUS_001"                      # id del bus = documento en Firestore

MODEL_PATH = "checkpoint_best_total.pth"    # tu modelo entrenado (2 clases)
NUM_CLASSES = 2
CUERPO_CLASS = 1                            # 0 = Cabeza, 1 = Cuerpo  -> contamos CUERPO
CONFIDENCE = 0.50

# Rendimiento / fluidez
PROCESS_EVERY   = 3        # procesa 1 de cada N cuadros
INFERENCE_WIDTH = 480      # ancho al que se reduce para inferir

# Conteo
LINE_Y_FRAC = 0.50         # posicion de la linea (0=arriba,1=abajo) en la puerta
SWAP_DIR    = False        # si suben/bajan salen al reves, ponlo True

# Firebase (config PUBLICA de TUNIM; NO es secreto; login anonimo)
API_KEY    = "AIzaSyB79LJkoSH9pGy7H7U3jAyRt0ge_Hm0Jvc"
PROJECT_ID = "tunim-9064e"
WRITE_EVERY_S = 2.0        # cada cuanto sube a Firestore (hilo aparte)
STATE_FILE = "conteo_estado.json"
# ======================================================================

# Estado compartido entre el video (productor) y el envio (consumidor)
estado = {"suben": 0, "bajan": 0, "aBordo": 0, "camara_ok": False}
estado_lock = threading.Lock()
detener = False


# ───────────────────── Firebase (REST, sin llaves) ─────────────────────
def login_anonimo():
    url = f"https://identitytoolkit.googleapis.com/v1/accounts:signUp?key={API_KEY}"
    r = requests.post(url, json={"returnSecureToken": True}, timeout=10)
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
    """Hilo aparte: sube el estado cada WRITE_EVERY_S sin frenar el video."""
    token = None
    while not detener:
        time.sleep(WRITE_EVERY_S)
        if token is None:
            try:
                token = login_anonimo()
                print("Login anonimo OK.")
            except Exception as e:
                print("No pude autenticar (reintenta):", type(e).__name__)
                continue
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


# ───────────────────── Programa principal ─────────────────────
def abrir_camara():
    c = cv2.VideoCapture(STREAM_URL)
    return c

def main():
    print("Cargando RF-DETR...")
    model = RFDETRNano(pretrain_weights=MODEL_PATH, num_classes=NUM_CLASSES)
    tracker = sv.ByteTrack()
    print("Modelo cargado.")

    base_sube, base_baja = cargar_estado()
    print(f"Acumulado previo -> suben:{base_sube} bajan:{base_baja}")

    # Arranca el hilo de envio a Firestore
    threading.Thread(target=firestore_loop, daemon=True).start()

    cap = abrir_camara()
    if not cap.isOpened():
        raise ConnectionError("No se pudo conectar con ESP32-CAM")

    frame_count = 0
    fallos = 0
    line = None
    new_w = new_h = 0
    last_det = None

    print("Iniciando TUNIM... (tecla 'q' para salir)")
    while True:
        ret, frame = cap.read()
        if not ret:
            fallos += 1
            with estado_lock:
                estado["camara_ok"] = False
            if fallos >= 30:               # reconecta si se cae el stream
                print("Reconectando camara...")
                cap.release(); time.sleep(1); cap = abrir_camara(); fallos = 0
            continue
        fallos = 0
        frame_count += 1

        if frame_count % PROCESS_EVERY == 0:
            h, w = frame.shape[:2]
            new_w = INFERENCE_WIDTH
            new_h = int(h * (INFERENCE_WIDTH / w))
            small = cv2.resize(frame, (new_w, new_h))
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

            det = model.predict(rgb, threshold=CONFIDENCE)

            # Solo CUERPO (class_id = 1); se ignora CABEZA
            if det.class_id is not None:
                det = det[det.class_id == CUERPO_CLASS]

            # Seguimiento + conteo (todo en coordenadas de 'small')
            det = tracker.update_with_detections(det)
            if line is None:
                y = int(new_h * LINE_Y_FRAC)
                line = sv.LineZone(start=sv.Point(0, y), end=sv.Point(new_w, y))
            line.trigger(det)

            cur_sube = line.out_count if SWAP_DIR else line.in_count
            cur_baja = line.in_count if SWAP_DIR else line.out_count
            sube = base_sube + cur_sube
            baja = base_baja + cur_baja
            with estado_lock:
                estado.update(suben=sube, bajan=baja,
                              aBordo=max(0, sube - baja), camara_ok=True)
            last_det = det

        # ── Dibujo (cada cuadro, para que se vea fluido) ──
        if last_det is not None and new_w:
            h, w = frame.shape[:2]
            sx, sy = w / new_w, h / new_h
            ids = last_det.tracker_id if last_det.tracker_id is not None else [None] * len(last_det)
            for box, tid in zip(last_det.xyxy, ids):
                x1, y1, x2, y2 = box
                x1, x2 = int(x1 * sx), int(x2 * sx)
                y1, y2 = int(y1 * sy), int(y2 * sy)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"id {tid}", (x1, max(18, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            # Linea de conteo
            ly = int(int(new_h * LINE_Y_FRAC) * sy)
            cv2.line(frame, (0, ly), (w, ly), (0, 255, 255), 2)

        with estado_lock:
            s = dict(estado)
        cv2.putText(frame, f"Suben:{s['suben']}  Bajan:{s['bajan']}  A bordo:{s['aBordo']}",
                    (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        cv2.imshow("TUNIM - conteo (RF-DETR)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    global detener
    detener = True
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
