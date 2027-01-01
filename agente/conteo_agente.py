"""
TUNIM - Agente de conteo de pasajeros (RF-DETR -> Firestore)
============================================================
Corre LOCAL en tu computador. Recibe el video de la ESP32-CAM (OV3660),
detecta personas con RF-DETR (Apache-2.0), las sigue con ByteTrack y cuenta
cuantas SUBEN y BAJAN al cruzar una linea virtual. Envia SOLO NUMEROS a
Firestore (conteo_vivo/{PLACA}), que la pagina conteo.html muestra en vivo.

PRIVACIDAD: nunca guarda cuadros a disco. El video solo se ve en la ventana
local. A Firestore solo van numeros. Clip de prueba: adultos que aceptan.

SEGURIDAD: usa la config PUBLICA de Firebase + login ANONIMO por REST.
NO usa ninguna llave de cuenta de servicio. Requiere que la regla de
Firestore para conteo_vivo este aprobada e instalada (ver el chat).

Licencia del stack: RF-DETR (Apache-2.0) + supervision (MIT) + ByteTrack
(MIT). Libre para uso comercial. Confirma la licencia en cada repo.

Instalar (una vez, en un entorno virtual):
    pip install rfdetr supervision opencv-python requests pillow

Correr:
    python conteo_agente.py
"""

import cv2, json, time, threading, os
from datetime import datetime, timezone
import numpy as np
import requests
from PIL import Image
import supervision as sv
from rfdetr import RFDETRNano

# ============================ CONFIGURACION ============================
CAM_URL   = "http://192.168.1.50/stream"      # <-- stream MJPEG de tu ESP32-CAM
PLACA     = "TAL-866"                           # <-- placa del bus (doc en Firestore)

# Firebase (config PUBLICA, la misma de TUNIM; NO es secreto)
API_KEY    = "AIzaSyB79LJkoSH9pGy7H7U3jAyRt0ge_Hm0Jvc"
PROJECT_ID = "tunim-9064e"

LINE_Y_FRAC   = 0.50      # posicion de la linea (0=arriba, 1=abajo) en la puerta
CONF          = 0.5       # umbral de deteccion 0-1
PERSON_CLASS  = 1         # en COCO de RF-DETR "person" suele ser 1; si no detecta, prueba 0
SWAP_DIR      = False     # si subir/bajar salen al reves, ponlo True
WRITE_EVERY_S = 3.0       # cada cuanto refresca Firestore (heartbeat "en vivo")
SIN_SENAL_S   = 3.0       # sin cuadro nuevo por mas de esto = camara caida
SHOW_WINDOW   = True      # ventana local con el video anotado
DEBUG_CLASES  = True      # imprime las clases detectadas en los primeros cuadros
STATE_FILE    = "conteo_estado.json"   # acumulado local (sobrevive reinicios)
FONT = cv2.FONT_HERSHEY_SIMPLEX
# ======================================================================


class LectorMJPEG:
    """Lee el stream en segundo plano y reconecta solo si se corta."""
    def __init__(self, url):
        self.url = url
        self.frame = None
        self.ts = 0.0
        self.activo = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.activo:
            try:
                with requests.get(self.url, stream=True, timeout=(3, 4)) as r:
                    r.raise_for_status()
                    buf = b""
                    for chunk in r.iter_content(chunk_size=4096):
                        if not self.activo:
                            return
                        buf += chunk
                        while True:
                            a = buf.find(b"\xff\xd8")
                            if a == -1:
                                buf = b""; break
                            b2 = buf.find(b"\xff\xd9", a + 2)
                            if b2 == -1:
                                buf = buf[a:]; break
                            jpg, buf = buf[a:b2 + 2], buf[b2 + 2:]
                            img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                            if img is not None:
                                self.frame, self.ts = img, time.time()
            except Exception as e:
                print("Reconectando camara...", type(e).__name__)
            time.sleep(1)

    def cerrar(self):
        self.activo = False


# ── Acumulado local (para no perder el conteo al reiniciar) ──
def cargar_estado():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE) as f:
                d = json.load(f)
                return int(d.get("suben", 0)), int(d.get("bajan", 0))
        except Exception:
            pass
    return 0, 0

def guardar_estado(suben, bajan):
    try:
        with open(STATE_FILE, "w") as f:
            json.dump({"suben": suben, "bajan": bajan,
                       "actualizado": datetime.now().isoformat()}, f)
    except Exception as e:
        print("No pude guardar estado local:", e)


# ── Firebase: login anonimo por REST (sin llaves) ──
def login_anonimo():
    url = f"https://identitytoolkit.googleapis.com/v1/accounts:signUp?key={API_KEY}"
    r = requests.post(url, json={"returnSecureToken": True}, timeout=10)
    r.raise_for_status()
    return r.json()["idToken"]

def escribir_firestore(token, suben, bajan, aBordo, camara_ok):
    """Escribe el doc conteo_vivo/{PLACA}. Devuelve el token (renovado si hizo falta)."""
    url = (f"https://firestore.googleapis.com/v1/projects/{PROJECT_ID}"
           f"/databases/(default)/documents/conteo_vivo/{PLACA}")
    ahora = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    body = {"fields": {
        "placa":       {"stringValue": PLACA},
        "suben":       {"integerValue": str(suben)},
        "bajan":       {"integerValue": str(bajan)},
        "aBordo":      {"integerValue": str(aBordo)},
        "actualizado": {"timestampValue": ahora},
        "camara":      {"stringValue": "ok" if camara_ok else "sin_senal"},
        "deteccion":   {"stringValue": "activa"},
    }}
    for intento in range(2):
        try:
            resp = requests.patch(url, headers={"Authorization": f"Bearer {token}"},
                                  json=body, timeout=8)
            if resp.status_code == 200:
                return token
            if resp.status_code in (401, 403) and intento == 0:
                token = login_anonimo()     # token vencido -> renueva y reintenta
                continue
            print("Firestore respondio", resp.status_code, resp.text[:160])
            return token
        except Exception as e:
            print("Sin red hacia Firestore (se reintenta):", type(e).__name__)
            return token
    return token


def main():
    print("Cargando RF-DETR...")
    model = RFDETRNano()
    tracker = sv.ByteTrack()
    line = None   # se crea al conocer el tamano del cuadro

    box_ann = sv.BoxAnnotator()
    line_ann = sv.LineZoneAnnotator(thickness=2, text_scale=0.7)

    base_sube, base_baja = cargar_estado()
    print(f"Acumulado previo -> suben:{base_sube} bajan:{base_baja}")

    try:
        token = login_anonimo()
        print("Login anonimo OK.")
    except Exception as e:
        print("No pude autenticar con Firebase:", e)
        print("Reviso API_KEY y que el login anonimo este habilitado. Sigo mostrando el video.")
        token = None

    lector = LectorMJPEG(CAM_URL)
    ultimo_write = 0.0
    frames_dbg = 0

    while True:
        frame, ts = lector.frame, lector.ts
        camara_ok = frame is not None and (time.time() - ts) <= SIN_SENAL_S

        if not camara_ok:
            if SHOW_WINDOW:
                p = np.zeros((360, 640, 3), np.uint8)
                cv2.putText(p, "SIN SENAL - reconectando...", (30, 170), FONT, 0.9, (0, 0, 255), 2)
                cv2.imshow("TUNIM - agente", p)
                if cv2.waitKey(100) & 0xFF == ord("q"):
                    break
            else:
                time.sleep(0.3)
            # Heartbeat aunque no haya senal, para que la web marque "sin senal"
            if token and time.time() - ultimo_write >= WRITE_EVERY_S:
                sube = base_sube + (line.out_count if (line and SWAP_DIR) else (line.in_count if line else 0))
                baja = base_baja + (line.in_count if (line and SWAP_DIR) else (line.out_count if line else 0))
                token = escribir_firestore(token, sube, baja, max(0, sube - baja), False)
                ultimo_write = time.time()
            continue

        h, w = frame.shape[:2]
        if line is None:
            y = int(h * LINE_Y_FRAC)
            line = sv.LineZone(start=sv.Point(0, y), end=sv.Point(w, y))

        # 1) Deteccion con RF-DETR (espera imagen RGB)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        detections = model.predict(Image.fromarray(rgb), threshold=CONF)

        if DEBUG_CLASES and frames_dbg < 30:
            frames_dbg += 1
            if detections.class_id is not None and len(detections) > 0:
                print("clases detectadas:", sorted(set(int(c) for c in detections.class_id)))

        # Solo personas
        if detections.class_id is not None:
            detections = detections[detections.class_id == PERSON_CLASS]

        # 2) Seguimiento y 3) conteo por linea
        detections = tracker.update_with_detections(detections)
        line.trigger(detections)

        cur_sube = line.out_count if SWAP_DIR else line.in_count
        cur_baja = line.in_count if SWAP_DIR else line.out_count
        sube = base_sube + cur_sube
        baja = base_baja + cur_baja
        abordo = max(0, sube - baja)

        # 4) Envio a Firestore (throttle / heartbeat)
        if token and time.time() - ultimo_write >= WRITE_EVERY_S:
            token = escribir_firestore(token, sube, baja, abordo, True)
            guardar_estado(sube, baja)
            ultimo_write = time.time()

        # 5) Ventana local (nada se guarda a disco)
        if SHOW_WINDOW:
            vista = box_ann.annotate(scene=frame.copy(), detections=detections)
            line_ann.annotate(frame=vista, line_counter=line)
            cv2.putText(vista, f"Suben:{sube}  Bajan:{baja}  A bordo:{abordo}",
                        (15, 30), FONT, 0.8, (0, 255, 255), 2)
            cv2.imshow("TUNIM - agente", vista)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    guardar_estado(base_sube + (line.out_count if (line and SWAP_DIR) else (line.in_count if line else 0)),
                   base_baja + (line.in_count if (line and SWAP_DIR) else (line.out_count if line else 0)))
    lector.cerrar()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
