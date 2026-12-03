
# Monitor Local 4K de Caídas y Agresiones para Adultos Mayores

Aplicación full-stack local orientada al monitoreo de adultos mayores mediante webcam 4K (ubicada a la altura de los hombros) y GPU dedicada. Combina **RF-DETR Keypoint** en local con **TypeSafe Jev (`jev-latest`)** para clasificar caídas y agresiones físicas, transmitiendo el video anotado por **WebRTC** hacia un dashboard en **Astro.js** y registrando los eventos y sus horarios en **SQLite** (sin almacenar imágenes en disco).

---

## Cómo se construyó con EGM (Elephant & Goldfish Model)

El proyecto siguió el flujo estructurado de EGM antes y durante el desarrollo:

1. **Ideación y evaluación de modelos (`/egm-brainstorm`):**
   - Se evaluaron modelos de *keypoint detection* del blog de Roboflow (**RF-DETR Keypoint**, `YOLO26-pose` y `MediaPipe/OpenPose`).
   - Se eligió **RF-DETR Keypoint** por su arquitectura transformer sin NMS (evita suprimir cuerpos superpuestos durante forcejeos o caídas asistidas), su salida probabilística de incertidumbre por articulación y su licencia **Apache 2.0** (frente a AGPL-3.0 de YOLO26).
2. **Diseño técnico (`/egm-draft`):**
   - Se redactó la especificación arquitectónica en [docs/designs/elderly_fall_aggression_monitor.md](docs/designs/elderly_fall_aggression_monitor.md).
   - Se definió la abstracción `FrameSource` y la lógica temporal basada en `dt` real para permitir que el backend actual con webcam 4K pueda recibir streams de módulos **ESP32** por WebSocket en el futuro.
3. **Implementación y refinamiento iterativo:**
   - Se desacopló la visualización WebRTC (30 FPS fluidos) de la inferencia de pose.
   - Se integró **TypeSafe Jev** con grillas temporales 2×2 para distinguir caídas reales de sentarse en una silla y detectar peleas con 2 o más personas, incorporando sliders de calibración en vivo en la interfaz web.

---

## Arquitectura y Modelos

```text
[Webcam 4K USB/V4L2 (MJPG 30fps)]
        │
        ▼
[CaptureWorker + RingBuffer en RAM]
        ├──► [Display Loop 30 FPS (1280x720 + esqueletos)] ──► (WebRTC aiortc) ──► [Astro.js]
        │
        ▼ (448 px en GPU CUDA)
[RF-DETR Keypoint (RFDETRKeypointPreview)]
        │ (Cajas + 17 keypoints COCO + covarianza + conteo de personas)
        ▼
[TemporalEventEngine (_IoUTracker)] ──► (si hay >= 1 persona o vista reciente)
                                            │
                                            ▼ (Grilla 2x2 1280x720: T1 -> T4)
                                    [TypeSafe Jev (jev-latest)]
                                            │
                                            ├──► Telemetría en vivo (WS /ws/events)
                                            └──► Eventos confirmados -> SQLite (sin imágenes)
```

### Qué hace cada componente

1. **Ingesta y Buffer Temporal ([backend/app/capture.py](backend/app/capture.py)):**
   - `WebcamSource` captura cuadros 4K (`3840×2160`) vía OpenCV/V4L2 y los guarda en `RingBuffer` en RAM.
   - `get_sequence()` extrae 4 cuadros espaciados en los últimos `1.2s` (`T1` → `T4`) para capturar el movimiento real entre cuadros.
2. **Modelo Local de Pose ([backend/app/pose_engine.py](backend/app/pose_engine.py)):**
   - Ejecuta **RF-DETR Keypoint** (`RFDETRKeypointPreview`) en GPU NVIDIA (`cuda` cuando está disponible, con fallback a `cpu`) sobre cuadros reescalados a `448 px`.
   - Extrae 17 articulaciones COCO, cajas delimitadoras y confianza articular derivada de la matriz de covarianza (`covariance`).
   - Cuenta las personas visibles (`person_count`) y dibuja esqueletos e IDs en el stream WebRTC.
3. **Clasificador Visual Temporal con TypeSafe Jev ([backend/app/jev_classifier.py](backend/app/jev_classifier.py)):**
   - Toma los 4 cuadros secuenciales del `RingBuffer` y arma una grilla 2×2 de `1280×720` (4 paneles `640×360` etiquetados `T1` a `T4`).
   - Envía la grilla a `POST https://api.typesafe.ai/v1/systemone` (modelo `jev-latest`, header `TypeSafe-Danger-Zone-Images: true`) evaluando dos preguntas `noul` (`0.0` a `1.0`):
     - **`fall`:** Detecta caídas o personas colapsadas en el suelo, filtrando personas sentadas en silla/sillón o de pie. Incluso si RF-DETR pierde el esqueleto al caer al suelo, sigue evaluando durante `8s` desde la última vez que vio una persona.
     - **`aggression`:** **Solo se consulta y evalúa cuando `person_count >= 2`**, detectando golpes, empujones o forcejeos físicos y filtrando abrazos suaves o interacciones tranquilas.
   - Si no hay `TYPESAFE_API_KEY` configurada, el sistema usa como respaldo el motor cinemático local `TemporalEventEngine` ([backend/app/temporal_engine.py](backend/app/temporal_engine.py)).
4. **Backend FastAPI, WebRTC y SQLite ([backend/app/server.py](backend/app/server.py), [backend/app/storage.py](backend/app/storage.py), [backend/app/webrtc.py](backend/app/webrtc.py)):**
   - `POST /api/webrtc/offer`: Negociación SDP con `aiortc` para video anotado a 30 FPS.
   - `WS /ws/events`: Emite scores en vivo (`kind: "telemetry"`) y eventos confirmados (`kind: "event"`).
   - `GET /api/events` y `PATCH /api/events/{id}`: Persiste en SQLite (`data/events.db`) únicamente tipo, fecha/hora, confianza y estado (`pending`, `confirmed`, `false_positive`), **sin guardar archivos de imagen**.
   - `GET /api/settings` y `PATCH /api/settings`: Permite ajustar en vivo `jev_fall_threshold` y `jev_aggression_threshold`.
5. **Frontend Astro.js ([frontend/src/pages/index.astro](frontend/src/pages/index.astro), [frontend/src/components/LiveMonitor.ts](frontend/src/components/LiveMonitor.ts)):**
   - Muestra el video WebRTC en vivo, barra de scores en tiempo real (`Personas`, `Caída`, `Agresión`), sliders de umbral en vivo, tarjeta de evento activo (`Confirmar evento` / `Falso positivo`) y listado histórico con fecha y hora.

---

## Requisitos

- Linux con GPU NVIDIA/CUDA recomendada (probado en RTX 3050) o CPU en modo fallback.
- Webcam USB/V4L2 (por defecto `/dev/video0`).
- `uv` (`>= 0.5`) y Node.js (`>= 20`).
- API Key de TypeSafe AI en `backend/.env`:
  ```env
  TYPESAFE_API_KEY=tu_api_key_aqui
  ```

---

## Instalación y Arranque

### 1. Instalar dependencias

```bash
# Backend
cd backend && uv sync

# Frontend
cd ../frontend && npm install
```

### 2. Iniciar todo el stack con un solo comando

Desde la raíz del proyecto:

```bash
npm run dev
```

Esto inicia simultáneamente el backend (`http://127.0.0.1:8000`) y el frontend en Astro.js (`http://127.0.0.1:4321/`).

---

## Verificación

```bash
# Backend: linter y tests unitarios/integración
cd backend
uv run ruff check .
uv run pytest -v

# Frontend: typecheck y build
cd ../frontend
npx astro check
npm run build
```
