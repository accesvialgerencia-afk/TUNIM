"""
TUNIM - Agente de conteo (RF-DETR entrenado 2 clases -> Firestore)
==================================================================
VERSION FLUIDA (3 hilos) + F1: LIGADO AL TURNO ACTIVO.
  - Hilo CAMARA: solo lee y guarda el cuadro MAS NUEVO (descarta viejos -> sin lag).
  - Hilo DETECCION: RF-DETR + ByteTrack + conteo por linea (conteo por DELTAS).
  - Hilo FIRESTORE: resuelve el idTurno activo del vehiculo y sube SOLO numeros
    a conteo_vivo/{PLACA} (login anonimo, sin llaves).
  - Hilo PRINCIPAL: solo dibuja y muestra -> fluido.

F1 (integracion con TUNIM):
  - Ya NO usa "BUS_001". Se configura con la PLACA REAL del vehiculo.
  - Consulta turnos_activos (where placa == PLACA) para obtener el idTurno ACTIVO.
  - Estampa idTurno en conteo_vivo/{PLACA}  (requiere ampliar la regla de Firestore:
    agregar 'idTurno' a la lista de campos permitidos de conteo_vivo).
  - Si el turno cambia, REINICIA el conteo (no asocia eventos al turno anterior).
  - El acumulado local guarda el idTurno: al reiniciar, solo continua si es el mismo turno.
  - El conteo NUNCA escribe dinero ni toca liquidaciones/pasajeros.

Cuenta por la clase CUERPO (class_id = 1). Solo cuenta ids de rastreo confirmados.
Licencia: RF-DETR (Apache-2.0) + supervision (MIT). Comercial OK.
Requisitos: pip install rfdetr supervision trackers opencv-python requests
"""

import cv2, time, json, os, threading
from datetime import datetime, timezone, timedelta
import requests
import supervision as sv
from rfdetr import RFDETRNano
from trackers import ByteTrackTracker

# ============================ CONFIGURACION ============================
ESP32_IP   = "192.168.40.85"
STREAM_URL = f"http://{ESP32_IP}:81/stream"

PLACA      = "TAL-866"            # PLACA REAL del vehiculo (antes era BUS_001 fijo)
DOC_ID     = PLACA.replace("/", "-")   # id del documento en conteo_vivo

MODEL_PATH  = r"C:\tunim\checkpoint_best_total.pth"
NUM_CLASSES = 2
CUERPO_CLASS = 1
CONF = 0.60

INFERENCE_WIDTH = 480
INFER_SLEEP = 0.0

LINE_Y_FRAC = 0.50
SWAP_DIR    = False

API_KEY    = "AIzaSyB79LJkoSH9pGy7H7U3jAyRt0ge_Hm0Jvc"   # config PUBLICA (no es secreto)
PROJECT_ID = "tunim-9064e"
WRITE_EVERY_S  = 2.0
REFRESH_TURNO_S = 20.0            # cada cuanto re-consulta el turno activo
STATE_FILE = r"C:\tunim\conteo_estado.json"
# ======================================================================

# --- estado que se sube a Firestore ---
estado = {"suben": 0, "bajan": 0, "aBordo": 0, "camara_ok": False}
estado_lock = threading.Lock()
detener = threading.Event()

# --- turno activo resuelto desde turnos_activos ---
turno_lock = threading.Lock()
turno = {"idTurno": None}

# --- ultimo cuadro de la camara ---
frame_lock = threading.Lock()
frame_actual = {"img": None}

# --- ultimo resultado de deteccion ---
res_lock = threading.Lock()
resultado = {"det": None, "nw": 0, "nh": 0}


# ───────────────────── Utilidades de tiempo ─────────────────────
def yyyymmdd_col(offset_dias=0):
    # Fecha en Colombia (UTC-5), formato AAAAMMDD
    d = datetime.now(timezone.utc) - timedelta(hours=5) - timedelta(days=offset_dias)
    return d.strftime("%Y%m%d")


# ───────────────────── Firestore (REST, sin llaves) ─────────────────────
def login_anonimo():
    url = f"https://identitytoolkit.googleapis.com/v1/accounts:signUp?key={API_KEY}"
    r = requests.post(url, json={"returnSecureToken": True}, timeout=10)
    if r.status_code != 200:
        print("ERROR FIREBASE AUTH:", r.status_code, r.text[:300])
    r.raise_for_status()
    return r.json()["idToken"]

def resolver_idturno(token):
    """Consulta turnos_activos where placa == PLACA y devuelve el idTurno ACTIVO
    (el mas reciente por horaInicio, cuya fecha sea de hoy o ayer). None si no hay."""
    url = (f"https://firestore.googleapis.com/v1/projects/{PROJECT_ID}"
           f"/databases/(default)/documents:runQuery")
    body = {"structuredQuery": {
        "from": [{"collectionId": "turnos_activos"}],
        "where": {"fieldFilter": {
            "field": {"fieldPath": "placa"},
            "op": "EQUAL",
            "value": {"stringValue": PLACA}}},
        "limit": 20
    }}
    validas = {yyyymmdd_col(0), yyyymmdd_col(1)}   # hoy o ayer (turnos que cruzan medianoche)
    try:
        r = requests.post(url, headers={"Authorization": f"Bearer {token}"}, json=body, timeout=8)
        if r.status_code != 200:
            print("Consulta turno:", r.status_code, r.text[:140]); return None
        activos = []
        for fila in r.json():
            doc = fila.get("document")
            if not doc:
                continue
            f = doc.get("fields", {})
            idt   = f.get("idTurno", {}).get("stringValue", "")
            est   = f.get("estadoTurno", {}).get("stringValue", "")
            hora  = f.get("horaInicio", {}).get("stringValue", "")
            # idTurno = TUN-AAAAMMDD-PLACA-CEDULA -> extraer la fecha
            partes = idt.split("-")
            fecha_idt = partes[1] if len(partes) >= 2 else ""
            if idt and est == "Activo" and fecha_idt in validas:
                activos.append((hora, idt))
        if not activos:
            return None
        activos.sort()            # por horaInicio; el ultimo es el mas reciente
        return activos[-1][1]
    except Exception as e:
        print("Sin red al resolver turno:", type(e).__name__)
        return None

def escribir(token, s, idTurno):
    url = (f"https://firestore.googleapis.com/v1/projects/{PROJECT_ID}"
           f"/databases/(default)/documents/conteo_vivo/{DOC_ID}")
    ahora = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    body = {"fields": {
        "placa":       {"stringValue": PLACA},
        "idTurno":     {"stringValue": idTurno or ""},
        "suben":       {"integerValue": str(s["suben"])},
        "bajan":       {"integerValue": str(s["bajan"])},
        "aBordo":      {"integerValue": str(s["aBordo"])},
        "actualizado": {"timestampValue": ahora},
        "camara":      {"stringValue": "ok" if s["camara_ok"] else "sin_senal"},
        "deteccion":   {"stringValue": "activa" if idTurno else "sin_turno"},
    }}
    try:
        r = requests.patch(url, headers={"Authorization": f"Bearer {token}"}, json=body, timeout=8)
        if r.status_code in (401, 403):
            token = login_anonimo()
            r = requests.patch(url, headers={"Authorization": f"Bearer {token}"}, json=body, timeout=8)
        if r.status_code != 200:
            print("Firestore:", r.status_code, r.text[:160])
    except Exception as e:
        print("Sin red hacia Firestore (se reintenta):", type(e).__name__)
    return token

def firestore_loop():
    token = None
    ciclos = 0
    inicializado = False
    cada = max(1, int(REFRESH_TURNO_S / WRITE_EVERY_S))
    while not detener.wait(WRITE_EVERY_S):
        if token is None:
            try:
                token = login_anonimo(); print("Login anonimo OK.")
            except Exception as e:
                print("No pude autenticar (reintenta):", type(e).__name__); continue

        # ── Resolver / refrescar el turno activo ──
        if (not inicializado) or (ciclos % cada == 0):
            idt = resolver_idturno(token)
            with turno_lock:
                prev = turno["idTurno"]
            if not inicializado:
                # Primera resolucion: continuar el acumulado SOLO si es el mismo turno
                if idt and estado_guardado and estado_guardado.get("idTurno") == idt:
                    with estado_lock:
                        estado["suben"] = estado_guardado.get("suben", 0)
                        estado["bajan"] = estado_guardado.get("bajan", 0)
                        estado["aBordo"] = max(0, estado["suben"] - estado["bajan"])
                    print("Reanudando turno", idt)
                else:
                    with estado_lock:
                        estado["suben"] = 0; estado["bajan"] = 0; estado["aBordo"] = 0
                    print("Turno activo:", idt)
                with turno_lock:
                    turno["idTurno"] = idt
                inicializado = True
            elif idt != prev:
                # Cambio de turno -> NO asociar eventos al turno anterior: reiniciar
                with estado_lock:
                    estado["suben"] = 0; estado["bajan"] = 0; estado["aBordo"] = 0
                with turno_lock:
                    turno["idTurno"] = idt
                print("Turno cambio ->", idt)
        ciclos += 1

        with estado_lock:
            s = dict(estado)
        with turno_lock:
            idt_actual = turno["idTurno"]
        token = escribir(token, s, idt_actual)
        try:
            with open(STATE_FILE, "w") as f:
                json.dump({"idTurno": idt_actual, "suben": s["suben"], "bajan": s["bajan"]}, f)
        except Exception:
            pass


# ───────────────────── Acumulado local ─────────────────────
def cargar_estado():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE) as f:
                d = json.load(f)
                return {"idTurno": d.get("idTurno"),
                        "suben": int(d.get("suben", 0)),
                        "bajan": int(d.get("bajan", 0))}
        except Exception:
            pass
    return None


# ───────────────────── Hilo CAMARA (siempre el cuadro mas nuevo) ─────────────────────
def abrir_camara():
    cap = cv2.VideoCapture(STREAM_URL)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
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
            frame_actual["img"] = frame
        with estado_lock:
            estado["camara_ok"] = True
    if cap is not None:
        cap.release()


# ───────────────────── Hilo DETECCION (conteo por DELTAS) ─────────────────────
def inferencia_loop(model, tracker):
    line = None
    prev_in = 0
    prev_out = 0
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
            det = det[det.class_id == CUERPO_CLASS]
        det = tracker.update(det, frame=small, timestamp=time.monotonic())

        if det.tracker_id is not None:
            det_contar = det[det.tracker_id >= 0]
        else:
            det_contar = det

        if line is None:
            y = int(nh * LINE_Y_FRAC)
            line = sv.LineZone(start=sv.Point(0, y), end=sv.Point(nw, y))
        line.trigger(det_contar)

        # Conteo por DELTAS: permite reiniciar al cambiar de turno sin tocar la linea
        ci, co = line.in_count, line.out_count
        d_in = ci - prev_in
        d_out = co - prev_out
        prev_in, prev_out = ci, co
        d_sube = d_out if SWAP_DIR else d_in
        d_baja = d_in if SWAP_DIR else d_out
        if d_sube or d_baja:
            with estado_lock:
                estado["suben"] += d_sube
                estado["bajan"] += d_baja
                estado["aBordo"] = max(0, estado["suben"] - estado["bajan"])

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
    print("Modelo cargado. Placa:", PLACA)

    threading.Thread(target=firestore_loop, daemon=True).start()
    threading.Thread(target=grabber_loop, daemon=True).start()
    threading.Thread(target=inferencia_loop, args=(model, tracker), daemon=True).start()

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
            with turno_lock:
                idt = turno["idTurno"]
            etiqueta = (idt or "SIN TURNO")
            cv2.putText(img, f"{PLACA}  {etiqueta}", (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 176, 32), 2)
            cv2.putText(img, f"Suben:{s['suben']}  Bajan:{s['bajan']}  A bordo:{s['aBordo']}",
                        (15, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            cv2.imshow("TUNIM - conteo RF-DETR (F1)", img)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        detener.set()
        time.sleep(0.3)
        cv2.destroyAllWindows()
        print("TUNIM detenido.")


# Acumulado previo (para reanudar solo si es el mismo turno)
estado_guardado = cargar_estado()

if __name__ == "__main__":
    main()
