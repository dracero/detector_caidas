# Monitor Local 4K de Caídas y Agresiones para Adultos Mayores

Aplicación full-stack local para monitoreo de adultos mayores mediante webcam 4K (a la altura de los hombros) y GPU dedicada, usando **RF-DETR Keypoint** + motor temporal (`ByteTrack` + confirmación multi-señal), backend Python con **`uv`** (`FastAPI` + `aiortc` WebRTC + SQLite) y frontend en **`Astro.js`**.

## Requisitos

- Linux con GPU NVIDIA/CUDA recomendada (o CPU en modo fallback para pruebas).
- Webcam 4K USB/V4L2 (verificar soporte `MJPG` 30 FPS con `v4l2-ctl --list-formats-ext`).
- `uv` (`>= 0.5`) y Node.js (`>= 20`).

## Instalación y Ejecución

### 1. Backend (`uv`)

```bash
cd backend
uv sync
uv run uvicorn app.server:app --host 127.0.0.1 --port 8000
```

Variables de entorno opcionales (prefijo `POSE_`):
- `POSE_CAMERA_DEVICE=0` (o `/dev/video0`)
- `POSE_CAPTURE_WIDTH=3840`, `POSE_CAPTURE_HEIGHT=2160`, `POSE_CAPTURE_FPS=30`
- `POSE_INFERENCE_SIZE=672`
- `POSE_CONFIRMATION_WINDOW_S=1.0`

### 2. Frontend (`Astro.js`)

```bash
cd frontend
npm install
npm run dev
```

Abrir `http://127.0.0.1:4321` en el navegador.

## Verificación

```bash
# Backend tests y lint
cd backend
uv run pytest -v
uv run ruff check .

# Frontend typecheck y build
cd ../frontend
npx astro check
npm run build
```
