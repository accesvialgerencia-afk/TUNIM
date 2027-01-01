# Agente de conteo de pasajeros — TUNIM

Programa local (Python) que recibe el video de la **ESP32-CAM (OV3660)**, detecta
personas con **RF-DETR**, las sigue con **ByteTrack** y cuenta cuántas **suben** y
**bajan** al cruzar una línea virtual. Envía **solo números** a Firestore
(`conteo_vivo/{PLACA}`), que la página **`conteo.html`** muestra en vivo.

## Arquitectura

```
ESP32-CAM (OV3660) → Wi-Fi (MJPEG) → Python: RF-DETR + ByteTrack + conteo de línea
   → Firestore (conteo_vivo/PLACA, solo números) → conteo.html (en vivo)
```

El **video nunca sale** del computador. A la nube solo van números.

## Requisitos

```
pip install rfdetr supervision opencv-python requests pillow
```

## Uso

1. Edita en `conteo_agente.py`: `CAM_URL` (stream de tu ESP32-CAM) y `PLACA`.
2. Ejecuta: `python conteo_agente.py`
3. Ajusta `LINE_Y_FRAC` hasta que la línea cruce la puerta. Si subir/bajar salen
   al revés, pon `SWAP_DIR = True`. Si no detecta personas, prueba `PERSON_CLASS = 0`.

## Seguridad

- Usa la **config pública** de Firebase + **login anónimo** por REST. **Sin llaves
  de cuenta de servicio.**
- Requiere que la **regla de Firestore** para `conteo_vivo` esté **aprobada e
  instalada** (ver el plan de reglas).
- **Privacidad:** no guarda imágenes; clip de prueba solo con adultos que aceptan.

## Licencias (uso comercial)

RF-DETR (Apache-2.0) · supervision (MIT) · ByteTrack (MIT). Libres para comercial.
Confirma la licencia en cada repositorio antes de producción.
