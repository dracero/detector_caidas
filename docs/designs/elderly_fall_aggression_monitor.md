# Monitor Local 4K de Caídas y Agresiones para Adultos Mayores

*   **Author:** dracero
*   **Status:** Proposed
*   **Date:** 2026-11-30

--------------------------------------------------------------------------------

## Overview

Sistema web full-stack de ejecución local diseñado para monitorear en tiempo real a adultos mayores mediante una webcam 4K ubicada a la altura de los hombros y una GPU dedicada. El sistema identifica caídas y cualquier forma de agresión o forcejeo físico (maltrato de un cuidador, altercados entre residentes o forcejeos), mostrando el video en vivo en una interfaz web en Astro.js y presentando debajo del cuadro el evento detectado junto con una captura de pantalla (screenshot) en resolución 4K del momento exacto.

## The Problem

En entornos de cuidado de adultos mayores, las caídas y los episodios de agresión física requieren detección inmediata y evidencia visual clara para intervenir a tiempo. Un modelo de estimación de pose (*keypoint detection*) por sí solo únicamente entrega coordenadas de articulaciones cuadro por cuadro y no distingue una caída de alguien que se agacha o se sienta, ni una agresión de un abrazo o asistencia física normal. Además, cuando dos personas interactúan de cerca (forcejeo o caída asistida), los detectores convencionales con supresión no máxima (NMS) suelen ocultar a una de las personas por oclusión.

El sistema resuelve esto combinando **RF-DETR Keypoint** (detección de pose sin NMS con incertidumbre probabilística por articulación) con un motor temporal de confirmación multi-señal que equilibra alta sensibilidad (no perder incidentes reales) y baja tasa de falsos positivos (evitar fatiga de alarmas), respaldado por un backend Python (`uv`) y una interfaz web local (`Astro.js`).

## Goals

*   Detectar en tiempo real (en GPU dedicada local) caídas y agresiones/forcejeos físicos en una escena monitoreada por webcam 4K a la altura de los hombros.
*   Equilibrar alta sensibilidad (no omitir eventos reales) con baja tasa de falsos positivos mediante confirmación temporal multi-señal (`~0.8s–1.2s`).
*   Mantener un flujo de video fluido en el navegador sin saturar VRAM ni red, capturando y mostrando el screenshot en resolución **4K real** debajo del cuadro de video cuando se confirma un evento.
*   Fijar el último evento confirmado debajo del video hasta que el operador lo revise (**Confirmado / Falso Positivo**) y conservar una tira de eventos recientes para evitar que una alerta tape otra anterior.
*   Operar 100% en local con stack Python gestionado mediante `uv` y frontend en `Astro.js`.

## Non-Goals

*   Despliegue en la nube o envío de video a servidores externos.
*   Soporte multi-cámara distribuido en esta primera versión (enfocado en 1 webcam 4K local).
*   Envío de notificaciones externas (SMS, WhatsApp, Telegram o correo) en esta fase.
*   Gestión multi-usuario, autenticación compleja o control de acceso por roles.

## Open Questions

*   **Question 1**: ¿Cuál es la tasa de cuadros real (`FPS`) y formato de salida (`MJPG` vs `YUYV`) que entrega la webcam 4K específica en Linux (`v4l2-ctl`)?

## Critical User Journeys (CUJs)

### CUJ 1: Detección y verificación de una caída

*   **Given**: El sistema está activo con la webcam 4K a la altura de los hombros y la interfaz en Astro.js abierta mostrando el video en vivo.
*   **When**: Un adulto mayor sufre una caída (descenso vertical rápido seguido de postura horizontal o permanencia en zona baja durante `0.8s–1.2s`).
*   **Then**: El sistema captura el cuadro 4K del momento pico, promueve la alerta al superar la ventana de confirmación, muestra el evento `CAÍDA` con su timestamp y screenshot 4K debajo del video, y lo mantiene fijado hasta que el operador lo valide.

### CUJ 2: Detección de agresión o forcejeo entre dos personas

*   **Given**: Dos personas (por ejemplo, cuidador y adulto mayor, o dos residentes) están dentro del campo visual de la webcam.
*   **When**: Ocurre un forcejeo, empujón o golpe con proximidad estrecha, aceleración súbita de extremidades y/u oclusión parcial de articulaciones sostenida en la ventana temporal.
*   **Then**: RF-DETR Keypoint mantiene ambos esqueletos rastreados sin suprimir a ninguno por NMS, dispara el evento `AGRESIÓN` debajo del video junto con el screenshot 4K del instante del incidente y lo registra en el historial local.

### CUJ 3: Filtrado de acciones cotidianas (sin falsos positivos)

*   **Given**: Una o más personas realizan actividades normales frente a la cámara (sentarse en una silla, agacharse brevemente a recoger un objeto, darse un abrazo lento o ayudar a caminar).
*   **When**: El motor temporal evalúa la velocidad de descenso, ángulo sostenido del torso y aceleración de extremidades durante la ventana de confirmación.
*   **Then**: Los filtros multi-señal descartan el evento antes de promoverlo a alerta, evitando interrupciones o capturas innecesarias en la pantalla.

## Technical Plan (Architecture)

El sistema se divide en un backend Python gestionado con **`uv`** (ingesta, inferencia GPU, lógica temporal, WebRTC y API REST/WebSocket) y un frontend en **`Astro.js`** que consume el stream de video y los eventos en tiempo real.

### 1. Flujo de Datos y Desacoplamiento 4K

```text
[Webcam 4K USB/V4L2]
        │ (MJPG 30fps, 3840x2160)
        ▼
[CaptureWorker] ──────► [RingBuffer 4K en RAM (últimos 10s)]
        │                                  │
        │ (Reescalado GPU ~672x672)        │ (Extracción asíncrona del cuadro t pico)
        ▼                                  ▼
[RF-DETR Keypoint (GPU FP16)] ──► [ScreenshotWorker] ──► [Disco: /data/screenshots/*.jpg]
        │ (Cajas + 17 keypoints + incertidumbre)
        ▼
[ByteTrack (supervision)]
        │ (Track IDs + historial de velocidades/ángulos)
        ▼
[TemporalEventEngine (Fall + Aggression FSM)]
        │
        ├──► [Anotador 1080p + aiortc VideoTrack] ──► (WebRTC) ──► [Astro.js: <video> en vivo]
        └──► [SQLite + WebSocket /ws/events] ────────► (JSON)   ──► [Astro.js: Evento + Screenshot 4K]
```

### 2. Componentes del Backend (`backend/`, Python + `uv`)

*   **Ingesta, `FrameSource` y Ring Buffer (`capture.py`):** Interfaz `FrameSource` desacoplada (implementación `WebcamSource` para esta versión; extensible a `Esp32WebSocketSource` en el futuro sin modificar el motor de inferencia). Un hilo dedicado lee cuadros 4K (`3840×2160`) desde la webcam en formato `MJPG` a 30 FPS y los almacena etiquetados con `camera_id`, `timestamp` y `frame_id` en un `RingBuffer` por cámara (ventana de 10 segundos en RAM). Nunca bloquea esperando escritura en disco.
*   **Motor de Pose (`pose_engine.py`):** Toma el último cuadro disponible, lo reescala en GPU a la resolución de entrada de **RF-DETR Keypoint** (`~672×672`) y ejecuta inferencia FP16 (PyTorch/ONNX/TensorRT). Devuelve cajas delimitadoras, 17 articulaciones COCO y la matriz/nivel de incertidumbre probabilística por articulación.
*   **Seguimiento y Lógica Temporal (`temporal_engine.py`):**
    *   Mantiene instancias aisladas por `camera_id` de `ByteTrack` (`supervision`) y de la máquina de estados temporal.
    *   Calcula derivadas cinemáticas usando el delta de tiempo real **`dt`** entre timestamps (no conteo fijo de cuadros), de modo que el motor siga siendo válido tanto a 30 FPS (webcam 4K) como a 10–15 FPS (streams futuros de ESP32).
    *   Mantiene una ventana deslizante de cinemática por persona (`dy/dt` de hombros/cadera, ángulo del torso respecto a la vertical, relación de aspecto de la caja, aceleración `d²x/dt²` de muñecas/codos/tobillos y distancia entre pares de personas).
    *   **Regla de Caída:** Descenso vertical rápido + torso horizontal sostenido (`> 60°`) o permanencia en zona baja durante `0.8s–1.2s`. En oclusión inferior (detrás de cama/silla), usa caída de cabeza/hombros + aumento de incertidumbre de articulaciones inferiores.
    *   **Regla de Agresión:** Proximidad estrecha (`< 1.2× ancho de hombros`) + aceleración súbita y repetitiva de extremidades hacia otro cuerpo o sacudidas rápidas de torso, reforzada por alta incertidumbre articular en contacto cercano.
    *   Al iniciar una ventana candidata (`t_peak`), referencia el cuadro 4K en el `RingBuffer`; si la condición supera la ventana de confirmación (`~0.8s–1.2s`), envía la orden al `ScreenshotWorker` para guardar el JPEG 4K en segundo plano y publica el evento.
*   **Servidor WebRTC y API (`server.py`, `webrtc.py`, `storage.py`):**
    *   **`POST /api/webrtc/offer`:** Recibe la oferta SDP del navegador, crea un `RTCPeerConnection` con `aiortc` y devuelve la respuesta SDP conectada a un `MediaStreamTrack` que emite cuadros anotados a 1080p (esqueletos y cajas de alerta dibujadas con `supervision`).
    *   **`WS /ws/events`:** Envía en tiempo real objetos JSON `{ id, type, timestamp, confidence, screenshot_url, status }` cuando se confirma un evento.
    *   **`GET /api/events` y `PATCH /api/events/{id}`:** Consulta historial en **SQLite** y permite al operador marcar un evento como `confirmed` o `false_positive`.
    *   **`GET /screenshots/{filename}`:** Sirve las capturas 4K almacenadas localmente.

### 3. Componentes del Frontend (`frontend/`, `Astro.js`)

*   **Página Principal (`src/pages/index.astro`):** Layout de una sola pantalla optimizado para monitoreo continuo sin scroll innecesario.
*   **Visor WebRTC en Vivo:** Elemento `<video autoplay playsinline muted>` conectado vía `RTCPeerConnection` al endpoint `/api/webrtc/offer`, con indicador de estado de conexión y FPS.
*   **Panel Inferior de Evento Detectado + Screenshot 4K:** Ubicado directamente debajo del cuadro de video. Muestra el último evento confirmado (`CAÍDA` o `AGRESIÓN`), hora exacta, captura 4K (`<img>`) y botones de validación (`Confirmado` / `Falso Positivo`). El evento activo permanece fijado hasta que el operador lo valide.
*   **Tira de Eventos Recientes:** Lista compacta con miniaturas de los últimos 5–10 eventos para inspeccionar incidentes previos sin perder alertas concurrentes.

## Alternatives Considered

### Alternative A: YOLO26-pose / YOLOv8-pose en lugar de RF-DETR Keypoint

*   **Pros**: Ecosistema maduro en Ultralytics, exportación directa a TensorRT y muy alta velocidad en variantes pequeñas (`s`/`m`).
*   **Cons**: Licencia **AGPL-3.0** en versiones recientes de YOLO (obliga a liberar código o adquirir licencia comercial en despliegues de red/auto-hospedados) y menor desempeño que RF-DETR Keypoint bajo oclusión severa de extremidades.
*   **Reason for Rejection**: Rejected by author: RF-DETR Keypoint ofrece licencia Apache 2.0, arquitectura sin NMS ideal para cuerpos superpuestos en peleas/caídas e incertidumbre probabilística por articulación.

### Alternative B: MediaPipe / OpenPose

*   **Pros**: MediaPipe es liviano en CPU y Apache 2.0; OpenPose fue un estándar histórico de pose multi-persona.
*   **Cons**: MediaPipe está diseñado como *top-down* para una sola persona (falla en forcejeos multi-persona sin detector externo) y OpenPose tiene alto costo computacional, menor precisión moderna y licencia restrictiva no comercial.
*   **Reason for Rejection**: Rejected by author: Inadecuados para detección confiable de agresiones y caídas asistidas con múltiples personas en tiempo real.

### Alternative C: Inferencia directa en 4K nativo

*   **Pros**: No requiere mantener un *ring buffer* ni coordinar dos resoluciones distintas.
*   **Cons**: Satura VRAM y aumenta drásticamente la latencia sin mejorar la detección, ya que los modelos de pose reescalan internamente a ~640–672 px.
*   **Reason for Rejection**: Rejected by author: El desacoplamiento mediante *ring buffer* 4K + inferencia reescalada obtiene la misma calidad de pose en tiempo real preservando screenshots en 4K.

### Alternative D: Stream HTTP MJPEG o WebSocket binario JPEG hacia Astro.js

*   **Pros**: Implementación más simple en backend y cero negociación SDP/ICE en el navegador.
*   **Cons**: Mayor consumo de ancho de banda y CPU al codificar/decodificar 30 cuadros JPEG por segundo en el navegador frente a H.264/VP8 acelerado por hardware.
*   **Reason for Rejection**: Rejected by author: Se eligió **WebRTC (`aiortc`)** para el video en vivo a 1080p combinado con WebSocket dedicado para eventos JSON.

--------------------------------------------------------------------------------

## Non-Functional Requirements

*   **Performance & Latency:** Inferencia GPU FP16 sostenida a `≥ 25–30 FPS` en cuadros reescalados (`~672×672`), latencia de video WebRTC `< 150 ms` en red local, y escritura de screenshots 4K en disco ejecutada en hilo separado sin bloquear el ciclo de inferencia.
*   **Memory Footprint:** El `RingBuffer` 4K en RAM se limita a una ventana configurable (por defecto 10 segundos a 30 FPS, con capacidad máxima acotada y descarte FIFO) para evitar crecimiento ilimitado de memoria.
*   **Local Binding:** El servidor FastAPI escucha en `127.0.0.1` por defecto (configurable para LAN si se conectan clientes o futuros ESP32).

--------------------------------------------------------------------------------

## Detailed Implementation Plan

### Target Files to Create/Modify

#### 1. `backend/pyproject.toml` (Create)

*   **Type / Scope**: Python `uv` project configuration.
*   **Proposed Changes**: Definir dependencias principales (`fastapi`, `uvicorn[standard]`, `aiortc`, `av`, `opencv-python`, `rfdetr`, `supervision`, `torch`, `pydantic`, `aiosqlite`) y grupo `dev` (`pytest`, `pytest-asyncio`, `ruff`, `httpx`) para gestión reproducible con `uv sync`.

#### 2. `backend/app/config.py` (Create)

*   **Type / Scope**: Configuration module (Pydantic Settings).
*   **Proposed Changes**: Centralizar variables de entorno y parámetros calibrables: índice/dispositivo de cámara (`0` o `/dev/video0`), resolución de captura (`3840×2160`), FPS objetivo (`30`), resolución de inferencia (`672`), ventana de confirmación (`1.0s`), umbrales de caída (`dy_dt_threshold`, `torso_angle_deg`) y agresión (`proximity_ratio`, `limb_accel_threshold`), y directorio de almacenamiento (`data/screenshots/` y `data/events.db`).

#### 3. `backend/app/capture.py` (Create)

*   **Type / Scope**: Video ingestion & ring buffer module.
*   **Proposed Changes**: Definir la interfaz base `FrameSource` (métodos `start()`, `read() -> FramePacket | None`, `stop()`) y la implementación `WebcamSource` usando OpenCV/V4L2 en modo `MJPG` 4K. Implementar `RingBuffer` thread-safe indexado por `camera_id` y `frame_id`/`timestamp` para recuperar el cuadro 4K exacto del instante pico sin bloquear el hilo de captura.

#### 4. `backend/app/pose_engine.py` (Create)

*   **Type / Scope**: GPU keypoint inference wrapper.
*   **Proposed Changes**: Cargar el checkpoint de **RF-DETR Keypoint** en GPU (FP16), implementar `infer(frame_bgr) -> list[PoseDetection]` reescalando el cuadro de entrada a ~672 px y devolviendo cajas delimitadoras, 17 keypoints COCO `(x, y)` normalizados y valores de incertidumbre/confianza por articulación.

#### 5. `backend/app/temporal_engine.py` (Create)

*   **Type / Scope**: Multi-person tracking & temporal state machine.
*   **Proposed Changes**: Administrar instancias por `camera_id` de `ByteTrack` (`supervision`) y el historial cinemático basado en **`dt` real** (segundos entre timestamps). Implementar `FallDetector` (descenso vertical + ángulo horizontal del torso o permanencia baja + fallback por oclusión/incertidumbre inferior) y `AggressionDetector` (proximidad `< 1.2× ancho de hombros` + aceleración súbita de muñecas/codos/tobillos + incertidumbre articular en contacto cercano). Incluir máquina de estados con ventana de confirmación (`0.8s–1.2s`) que referencia el `frame_id` pico al iniciar la ventana candidata.

#### 6. `backend/app/storage.py` (Create)

*   **Type / Scope**: SQLite persistence & async 4K screenshot writer.
*   **Proposed Changes**: Inicializar esquema SQLite (`events` table: `id`, `camera_id`, `event_type`, `timestamp`, `confidence`, `screenshot_path`, `status` [`pending` | `confirmed` | `false_positive`]). Exponer `ScreenshotWorker` con cola asíncrona para codificar y guardar el cuadro 4K en disco sin bloquear inferencia, y funciones CRUD para listar eventos y actualizar su estado de validación.

#### 7. `backend/app/webrtc.py` (Create)

*   **Type / Scope**: WebRTC signaling & annotated video track (`aiortc`).
*   **Proposed Changes**: Implementar `AnnotatedVideoTrack(VideoStreamTrack)` que toma el último cuadro anotado a 1080p (esqueletos, `track_id` y cajas de alerta dibujadas con `supervision`), gestiona el ciclo de vida de `RTCPeerConnection` y procesa ofertas SDP desde FastAPI.

#### 8. `backend/app/server.py` (Create)

*   **Type / Scope**: FastAPI application & WebSocket event bus.
*   **Proposed Changes**: Orquestar el ciclo de vida (`lifespan`) de `CaptureWorker`, `PoseEngine`, `TemporalEventEngine` y `ScreenshotWorker`. Exponer endpoints `POST /api/webrtc/offer`, `WS /ws/events`, `GET /api/events`, `PATCH /api/events/{event_id}`, `GET /api/health` y montaje estático `/screenshots` para servir las capturas 4K. Configurar CORS para el servidor de desarrollo de Astro.js.

#### 9. `backend/tests/test_temporal_engine.py` (Create)

*   **Type / Scope**: Unit tests (`pytest`).
*   **Proposed Changes**: Probar secuencias sintéticas de keypoints con timestamps variables (simulando tanto 30 FPS como 12 FPS): caída real confirmada, sentarse/agacharse descartado (sin falso positivo), agresión entre dos IDs cercanos confirmada, abrazo lento descartado, y oclusión parcial de piernas.

#### 10. `backend/tests/test_api_and_storage.py` (Create)

*   **Type / Scope**: Integration & API tests (`pytest` + `httpx`).
*   **Proposed Changes**: Verificar creación de tabla SQLite, escritura asíncrona de `RingBuffer` + `ScreenshotWorker` con cuadro sintético, endpoints `GET /api/events` y `PATCH /api/events/{id}`, y conexión/emisión en `WS /ws/events`.

#### 11. `frontend/package.json` & `frontend/astro.config.mjs` (Create)

*   **Type / Scope**: Astro.js project configuration.
*   **Proposed Changes**: Configurar proyecto **Astro.js** con TypeScript estricto y proxy/variables de entorno (`PUBLIC_BACKEND_URL`) apuntando al backend FastAPI local.

#### 12. `frontend/src/pages/index.astro` (Create)

*   **Type / Scope**: Main monitoring page.
*   **Proposed Changes**: Estructurar la vista única de monitoreo: cabecera compacta con estado del sistema (`WebRTC` y `WebSocket`), contenedor superior para el stream de video en vivo, panel inferior fijado para el evento detectado + screenshot 4K, y tira de últimos eventos recientes.

#### 13. `frontend/src/components/LiveMonitor.ts` (Create)

*   **Type / Scope**: Client-side WebRTC & WebSocket controller (TypeScript).
*   **Proposed Changes**: Gestionar la negociación `RTCPeerConnection` contra `POST /api/webrtc/offer` con reconexión automática, suscribirse a `WS /ws/events` para actualizar la tarjeta del evento activo fijado (manteniéndolo visible hasta validación), renderizar el screenshot 4K, enviar `PATCH /api/events/{id}` al pulsar `Confirmado` o `Falso Positivo`, y actualizar la tira de miniaturas recientes.

#### 14. `README.md` (Create)

*   **Type / Scope**: Project documentation.
*   **Proposed Changes**: Documentar requisitos de sistema (GPU NVIDIA/CUDA, webcam 4K con verificación `v4l2-ctl --list-formats-ext`), instalación y ejecución del backend con `uv sync && uv run uvicorn app.server:app` y del frontend con `npm install && npm run dev`.

### Verification Plan

*   **Compilation/Build**:
    *   Frontend: `cd frontend && npm run build`
    *   Backend dependency resolution: `cd backend && uv sync --check`
*   **Unit Tests**:
    *   `cd backend && uv run pytest tests/test_temporal_engine.py -v`
*   **Static Analysis & Linting**:
    *   Backend: `cd backend && uv run ruff check .`
    *   Frontend: `cd frontend && npx astro check`
*   **E2E/Integration**:
    *   `cd backend && uv run pytest tests/test_api_and_storage.py -v`
    *   Prueba manual en vivo con webcam 4K local: verificar stream WebRTC 1080p en Astro.js, simular caída controlada frente a cámara a altura de hombros y confirmar aparición del evento `CAÍDA` + screenshot 4K debajo del cuadro en `< 2s`.

--------------------------------------------------------------------------------

<!-- Provenance: Indicates initial structural drafting via EGM. -->

*Drafted with EGM*
