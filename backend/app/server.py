"""FastAPI application orchestrating capture, GPU pose inference, WebRTC, and events."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Literal
from urllib.parse import urlparse

import cv2
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.capture import CaptureWorker, RingBuffer, WebcamSource, YouTubeSource
from app.config import settings
from app.jev_classifier import JevClassifier
from app.pose_engine import PoseEngine
from app.storage import EventRecord, EventStatus, EventStore, EventType
from app.temporal_engine import ConfirmedEvent, PoseDetection, TemporalEventEngine
from app.webrtc import LatestFrameHolder, WebRTCManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("pose_estimator")


class WebRTCOffer(BaseModel):
    sdp: str
    type: str


class EventStatusUpdate(BaseModel):
    status: EventStatus


class ThresholdSettingsUpdate(BaseModel):
    jev_fall_threshold: float | None = None
    jev_aggression_threshold: float | None = None


class SourceSwitchRequest(BaseModel):
    mode: Literal["webcam", "youtube"]
    url: str | None = None


def _validate_youtube_url(raw_url: str | None) -> str:
    url = (raw_url or "").strip()
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise HTTPException(status_code=400, detail="Invalid YouTube URL")
    return url


class EventBroadcaster:
    """Broadcasts confirmed EventRecord and telemetry JSON payloads to WebSocket clients."""

    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        async with self._lock:
            self._clients.add(ws)

    async def disconnect(self, ws: WebSocket) -> None:
        async with self._lock:
            self._clients.discard(ws)

    async def broadcast(self, record: EventRecord) -> None:
        await self.broadcast_json({"kind": "event", **record.model_dump()})

    async def broadcast_json(self, payload: dict[str, object]) -> None:
        async with self._lock:
            clients = list(self._clients)
        for ws in clients:
            try:
                await ws.send_json(payload)
            except Exception:
                await self.disconnect(ws)


def _draw_annotations(
    frame_bgr,
    tracked_poses: list[tuple[int, PoseDetection]],
    active_alert: str | None = None,
    target_size: tuple[int, int] = (1280, 720),
):
    """Resize to stream resolution first, then draw pose skeletons and track IDs."""
    h, w = frame_bgr.shape[:2]
    tw, th = target_size
    if w != tw or h != th:
        annotated = cv2.resize(frame_bgr, (tw, th), interpolation=cv2.INTER_LINEAR)
    else:
        annotated = frame_bgr.copy()

    for tid, det in tracked_poses:
        x1, y1, x2, y2 = det.bbox_xyxy
        p1 = (int(x1 * tw), int(y1 * th))
        p2 = (int(x2 * tw), int(y2 * th))
        color = (0, 60, 255) if active_alert else (0, 220, 120)
        cv2.rectangle(annotated, p1, p2, color, 2)
        cv2.putText(
            annotated,
            f"ID {tid}",
            (p1[0], max(22, p1[1] - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )
        for kp_idx in range(det.keypoints_xy.shape[0]):
            if det.keypoint_conf[kp_idx] >= 0.3:
                kx = int(det.keypoints_xy[kp_idx, 0] * tw)
                ky = int(det.keypoints_xy[kp_idx, 1] * th)
                cv2.circle(annotated, (kx, ky), 4, (255, 220, 0), -1)

    if active_alert:
        cv2.putText(
            annotated,
            f"ALERTA: {active_alert}",
            (24, 46),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (0, 40, 255),
            3,
            cv2.LINE_AA,
        )
    return annotated


class InferencePipeline:
    """Runs pose estimation asynchronously while a 30 FPS display loop feeds WebRTC."""

    def __init__(
        self,
        ring_buffer: RingBuffer,
        pose_engine: PoseEngine,
        temporal_engine: TemporalEventEngine,
        event_store: EventStore,
        broadcaster: EventBroadcaster,
        frame_holder: LatestFrameHolder,
        loop: asyncio.AbstractEventLoop,
        camera_id: str,
        jev_classifier: JevClassifier | None = None,
    ) -> None:
        self.ring_buffer = ring_buffer
        self.pose_engine = pose_engine
        self.temporal_engine = temporal_engine
        self.event_store = event_store
        self.broadcaster = broadcaster
        self.frame_holder = frame_holder
        self.loop = loop
        self.camera_id = camera_id
        self.jev_classifier = jev_classifier
        self._stop_event = threading.Event()
        self._inf_thread: threading.Thread | None = None
        self._disp_thread: threading.Thread | None = None
        self._state_lock = threading.Lock()
        self._latest_poses: list[tuple[int, PoseDetection]] = []
        self._alert_label: str | None = None
        self._alert_until: float = 0.0
        self._last_processed_id = -1
        self._last_jev_ts = 0.0
        self._last_person_seen_ts = 0.0
        self._last_multi_person_ts = 0.0
        self._jev_in_flight = False
        self._last_jev_event_ts: dict[EventType, float] = {}
        self._jev_aggression_streak = 0
        self.fps = 0.0

    def start(self) -> None:
        self._stop_event.clear()
        self._inf_thread = threading.Thread(
            target=self._run_inference, name="inference-pipeline", daemon=True
        )
        self._disp_thread = threading.Thread(
            target=self._run_display, name="display-pipeline", daemon=True
        )
        self._inf_thread.start()
        self._disp_thread.start()

    def _run_display(self) -> None:
        last_disp_id = -1
        target_size = (self.frame_holder.width, self.frame_holder.height)
        while not self._stop_event.is_set():
            packet = self.ring_buffer.get_latest(self.camera_id)
            if packet is None or packet.frame_id == last_disp_id:
                time.sleep(0.01)
                continue
            last_disp_id = packet.frame_id
            with self._state_lock:
                poses = list(self._latest_poses)
                alert = self._alert_label if time.time() < self._alert_until else None
            annotated = _draw_annotations(packet.frame_bgr, poses, alert, target_size)
            self.frame_holder.update(annotated)

    def _run_inference(self) -> None:
        last_ts = time.time()
        while not self._stop_event.is_set():
            packet = self.ring_buffer.get_latest(self.camera_id)
            if packet is None or packet.frame_id == self._last_processed_id:
                time.sleep(0.005)
                continue

            self._last_processed_id = packet.frame_id
            detections = self.pose_engine.infer(packet.frame_bgr)
            tracked_poses, confirmed_events = self.temporal_engine.process_frame(
                camera_id=packet.camera_id,
                frame_id=packet.frame_id,
                timestamp=packet.timestamp,
                detections=detections,
            )

            with self._state_lock:
                self._latest_poses = tracked_poses
                if confirmed_events and self.jev_classifier is None:
                    self._alert_label = confirmed_events[0].event_type
                    self._alert_until = time.time() + 3.0

            if self.jev_classifier is not None:
                now_jev = time.time()
                person_count = len(detections)
                if person_count >= 1:
                    self._last_person_seen_ts = now_jev
                if person_count >= 2:
                    self._last_multi_person_ts = now_jev
                recently_seen = (now_jev - self._last_person_seen_ts) <= 8.0
                recently_multi = (now_jev - self._last_multi_person_ts) <= 5.0
                if (
                    (person_count >= 1 or recently_seen)
                    and not self._jev_in_flight
                    and (now_jev - self._last_jev_ts) >= settings.jev_interval_s
                ):
                    self._last_jev_ts = now_jev
                    self._jev_in_flight = True
                    seq = self.ring_buffer.get_sequence(packet.camera_id)
                    if not seq:
                        seq = [packet.frame_bgr.copy()]
                    asyncio.run_coroutine_threadsafe(
                        self._classify_with_jev(
                            seq,
                            packet.camera_id,
                            packet.frame_id,
                            packet.timestamp,
                            person_count,
                            allow_fall_without_pose=recently_seen,
                            allow_aggression_occlusion=recently_multi,
                        ),
                        self.loop,
                    )
            else:
                for ev in confirmed_events:
                    asyncio.run_coroutine_threadsafe(
                        self._persist_and_broadcast(ev),
                        self.loop,
                    )

            now = time.time()
            dt = max(1e-3, now - last_ts)
            self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt)
            last_ts = now

    async def _classify_with_jev(
        self,
        frames_bgr: list,
        camera_id: str,
        frame_id: int,
        timestamp: float,
        person_count: int,
        allow_fall_without_pose: bool = False,
        allow_aggression_occlusion: bool = False,
    ) -> None:
        try:
            assert self.jev_classifier is not None
            res = await self.jev_classifier.classify(
                frames_bgr,
                person_count,
                allow_fall_without_pose=allow_fall_without_pose,
                allow_aggression_occlusion=allow_aggression_occlusion,
            )
            if res is None:
                return

            logger.info(
                "Jev scores (persons=%d): fall=%.2f aggression=%.2f",
                person_count,
                res.fall_score,
                res.aggression_score,
            )
            await self.broadcaster.broadcast_json(
                {
                    "kind": "telemetry",
                    "persons": person_count,
                    "fall_score": round(res.fall_score, 2),
                    "aggression_score": round(res.aggression_score, 2),
                }
            )

            triggered: list[tuple[EventType, float]] = []
            if res.fall_score >= settings.jev_fall_threshold:
                triggered.append(("FALL", res.fall_score))

            aggression_eligible = person_count >= 2 or allow_aggression_occlusion
            if aggression_eligible and res.aggression_score >= settings.jev_aggression_threshold:
                self._jev_aggression_streak += 1
                if self._jev_aggression_streak >= 2:
                    triggered.append(("AGGRESSION", res.aggression_score))
            else:
                self._jev_aggression_streak = 0

            for ev_type, conf in triggered:
                last_ts = self._last_jev_event_ts.get(ev_type, 0.0)
                if (timestamp - last_ts) < settings.event_cooldown_s:
                    continue
                self._last_jev_event_ts[ev_type] = timestamp
                with self._state_lock:
                    self._alert_label = ev_type
                    self._alert_until = time.time() + 3.0
                ev = ConfirmedEvent(
                    event_id=str(uuid.uuid4()),
                    camera_id=camera_id,
                    event_type=ev_type,
                    timestamp=timestamp,
                    peak_frame_id=frame_id,
                    confidence=conf,
                )
                await self._persist_and_broadcast(ev)
        finally:
            self._jev_in_flight = False

    async def _persist_and_broadcast(self, ev) -> None:
        record = await self.event_store.create_event(
            event_id=ev.event_id,
            camera_id=ev.camera_id,
            event_type=ev.event_type,
            timestamp=ev.timestamp,
            confidence=ev.confidence,
        )
        await self.broadcaster.broadcast(record)

    def reset_state(self) -> None:
        """Reset transient tracking and grace timers when switching video sources."""
        with self._state_lock:
            self._latest_poses = []
            self._alert_label = None
            self._alert_until = 0.0
        self._last_processed_id = -1
        self._last_person_seen_ts = 0.0
        self._last_multi_person_ts = 0.0
        self._jev_aggression_streak = 0
        self.temporal_engine.reset_camera(self.camera_id)

    def stop(self) -> None:
        self._stop_event.set()
        if self._inf_thread is not None:
            self._inf_thread.join(timeout=3.0)
            self._inf_thread = None
        if self._disp_thread is not None:
            self._disp_thread.join(timeout=2.0)
            self._disp_thread = None


def create_app(enable_hardware: bool = True) -> FastAPI:
    """Create FastAPI app; set enable_hardware=False in unit/API tests."""
    event_store = EventStore(settings.db_path)
    broadcaster = EventBroadcaster()
    frame_holder = LatestFrameHolder(settings.stream_width, settings.stream_height)
    webrtc_manager = WebRTCManager(frame_holder, target_fps=settings.capture_fps)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await event_store.init()

        capture_worker: CaptureWorker | None = None
        pipeline: InferencePipeline | None = None
        jev_classifier: JevClassifier | None = None

        if enable_hardware:
            if settings.typesafe_api_key:
                jev_classifier = JevClassifier(
                    api_key=settings.typesafe_api_key,
                    model=settings.jev_model,
                )
                logger.info("JevClassifier enabled (model=%s)", settings.jev_model)

            max_frames = int(settings.capture_fps * settings.ring_buffer_seconds)
            ring_buffer = RingBuffer(max_frames=max_frames)
            source = WebcamSource(
                camera_id=settings.camera_id,
                device=settings.camera_device,
                width=settings.capture_width,
                height=settings.capture_height,
                fps=settings.capture_fps,
            )
            capture_worker = CaptureWorker(source=source, ring_buffer=ring_buffer)
            try:
                capture_worker.start()
            except Exception as exc:
                logger.warning("Camera source unavailable at startup: %s", exc)
                capture_worker = None

            pose_engine = PoseEngine(
                inference_size=settings.inference_size,
                confidence_threshold=settings.confidence_threshold,
                device=settings.device,
            )
            temporal_engine = TemporalEventEngine(
                confirmation_window_s=settings.confirmation_window_s,
                fall_dy_dt_threshold=settings.fall_dy_dt_threshold,
                fall_torso_angle_deg=settings.fall_torso_angle_deg,
                aggression_proximity_ratio=settings.aggression_proximity_ratio,
                aggression_limb_accel_threshold=settings.aggression_limb_accel_threshold,
                event_cooldown_s=settings.event_cooldown_s,
            )
            pipeline = InferencePipeline(
                ring_buffer=ring_buffer,
                pose_engine=pose_engine,
                temporal_engine=temporal_engine,
                event_store=event_store,
                broadcaster=broadcaster,
                frame_holder=frame_holder,
                loop=asyncio.get_running_loop(),
                camera_id=settings.camera_id,
                jev_classifier=jev_classifier,
            )
            pipeline.start()

        app.state.event_store = event_store
        app.state.broadcaster = broadcaster
        app.state.capture_worker = capture_worker
        app.state.ring_buffer = ring_buffer if enable_hardware else None
        app.state.pipeline = pipeline
        app.state.source_mode = "webcam"
        app.state.source_title = "Webcam"
        app.state.source_lock = asyncio.Lock()

        try:
            yield
        finally:
            if pipeline is not None:
                pipeline.stop()
            if app.state.capture_worker is not None:
                app.state.capture_worker.stop()
            if jev_classifier is not None:
                await jev_classifier.close()
            await webrtc_manager.close_all()
            await event_store.close()

    app = FastAPI(title="Elderly Care Fall & Aggression Monitor", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    async def health() -> dict[str, object]:
        pipeline = getattr(app.state, "pipeline", None)
        capture_worker = getattr(app.state, "capture_worker", None)
        source_status = (
            getattr(
                capture_worker.source,
                "status",
                "running" if capture_worker.running else "idle",
            )
            if capture_worker is not None
            else "unavailable"
        )
        return {
            "status": "ok",
            "camera_running": bool(capture_worker and capture_worker.running),
            "inference_fps": round(pipeline.fps, 1) if pipeline else 0.0,
            "source_mode": getattr(app.state, "source_mode", "webcam"),
            "source_title": getattr(app.state, "source_title", "Webcam"),
            "source_status": source_status,
        }

    @app.post("/api/source")
    async def switch_source(body: SourceSwitchRequest) -> dict[str, str]:
        ring_buffer = getattr(app.state, "ring_buffer", None)
        pipeline = getattr(app.state, "pipeline", None)
        if ring_buffer is None or pipeline is None:
            raise HTTPException(status_code=503, detail="Hardware pipeline not initialized")

        async with app.state.source_lock:
            if body.mode == "youtube":
                url = _validate_youtube_url(body.url)
                new_source = YouTubeSource(camera_id=settings.camera_id, url=url)
            else:
                new_source = WebcamSource(
                    camera_id=settings.camera_id,
                    device=settings.camera_device,
                    width=settings.capture_width,
                    height=settings.capture_height,
                    fps=settings.capture_fps,
                )

            old_worker: CaptureWorker | None = getattr(app.state, "capture_worker", None)
            if old_worker is not None:
                await asyncio.to_thread(old_worker.stop)
                app.state.capture_worker = None

            ring_buffer.clear(settings.camera_id)
            pipeline.reset_state()

            new_worker = CaptureWorker(source=new_source, ring_buffer=ring_buffer)
            try:
                await asyncio.to_thread(new_worker.start)
            except Exception as exc:
                await asyncio.to_thread(new_worker.stop)
                app.state.capture_worker = None
                app.state.source_mode = body.mode
                app.state.source_title = getattr(new_source, "title", "Webcam")
                raise HTTPException(
                    status_code=400, detail=f"Failed to open source: {exc}"
                ) from exc

            app.state.capture_worker = new_worker
            app.state.source_mode = body.mode
            app.state.source_title = getattr(new_source, "title", "Webcam")
            return {
                "status": "ok",
                "mode": body.mode,
                "title": app.state.source_title,
            }

    @app.post("/api/webrtc/offer")
    async def webrtc_offer(offer: WebRTCOffer) -> dict[str, str]:
        return await webrtc_manager.handle_offer(offer.sdp, offer.type)

    @app.get("/api/events", response_model=list[EventRecord])
    async def list_events(limit: int = 20) -> list[EventRecord]:
        return await event_store.list_events(limit=limit)

    @app.get("/api/settings")
    async def get_settings() -> dict[str, float]:
        return {
            "jev_fall_threshold": settings.jev_fall_threshold,
            "jev_aggression_threshold": settings.jev_aggression_threshold,
        }

    @app.patch("/api/settings")
    async def update_settings(body: ThresholdSettingsUpdate) -> dict[str, float]:
        if body.jev_fall_threshold is not None:
            settings.jev_fall_threshold = max(0.1, min(0.95, body.jev_fall_threshold))
        if body.jev_aggression_threshold is not None:
            settings.jev_aggression_threshold = max(0.1, min(0.95, body.jev_aggression_threshold))
        return {
            "jev_fall_threshold": settings.jev_fall_threshold,
            "jev_aggression_threshold": settings.jev_aggression_threshold,
        }

    @app.patch("/api/events/{event_id}", response_model=EventRecord)
    async def update_event_status(event_id: str, body: EventStatusUpdate) -> EventRecord:
        updated = await event_store.update_status(event_id, body.status)
        if updated is None:
            raise HTTPException(status_code=404, detail="Event not found")
        return updated

    @app.websocket("/ws/events")
    async def ws_events(ws: WebSocket) -> None:
        await broadcaster.connect(ws)
        try:
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            await broadcaster.disconnect(ws)

    return app


app = create_app(enable_hardware=True)
