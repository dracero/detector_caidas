"""FastAPI application orchestrating capture, GPU pose inference, WebRTC, and events."""

from __future__ import annotations

import asyncio
import inspect
import logging
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Any, Literal
from urllib.parse import urlparse

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.capture import CaptureWorker, FramePacket, RingBuffer, WebcamSource, YouTubeSource
from app.config import settings
from app.jev_classifier import JevClassification, JevClassifier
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
    frame_bgr: np.ndarray,
    tracked_poses: list[tuple[int, PoseDetection]],
    active_alert: str | None = None,
    target_size: tuple[int, int] = (1280, 720),
) -> np.ndarray:
    """Letterbox to stream resolution preserving aspect ratio, then draw skeletons & track IDs."""
    tw, th = target_size
    if frame_bgr.size == 0 or frame_bgr.shape[0] <= 0 or frame_bgr.shape[1] <= 0:
        return np.zeros((th, tw, 3), dtype=np.uint8)

    h, w = frame_bgr.shape[:2]
    scale = min(tw / float(w), th / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    pad_x = (tw - new_w) // 2
    pad_y = (th - new_h) // 2

    if w == tw and h == th:
        annotated = frame_bgr.copy()
    elif new_w == tw and new_h == th:
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        annotated = cv2.resize(frame_bgr, (tw, th), interpolation=interp)
    else:
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=interp)
        annotated = np.zeros((th, tw, 3), dtype=np.uint8)
        annotated[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

    for tid, det in tracked_poses:
        x1, y1, x2, y2 = det.bbox_xyxy
        p1 = (pad_x + int(round(float(x1) * new_w)), pad_y + int(round(float(y1) * new_h)))
        p2 = (pad_x + int(round(float(x2) * new_w)), pad_y + int(round(float(y2) * new_h)))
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
                kx = pad_x + int(round(float(det.keypoints_xy[kp_idx, 0]) * new_w))
                ky = pad_y + int(round(float(det.keypoints_xy[kp_idx, 1]) * new_h))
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


def _classifier_label(clf: Any) -> str:
    label = getattr(clf, "model_label", None)
    return label if isinstance(label, str) and label else "local-gpu"


def _format_fallback_warning(reason: str, local_label: str | None) -> str:
    if "401" in reason:
        prefix = "TypeSafe API key inválida (401)"
    elif "403" in reason:
        prefix = "TypeSafe API key rechazada (403)"
    else:
        prefix = f"TypeSafe Jev no disponible ({reason})"
    if local_label:
        return f"{prefix} — usando detector local ({local_label})"
    return f"{prefix} — usando modo cinemático local"


def _build_local_vision_classifier() -> Any | None:
    """Lazily import and construct LocalVisionClassifier when enabled and available."""
    if not getattr(settings, "local_vision_enabled", True):
        return None
    try:
        from app.local_vision_classifier import LocalVisionClassifier
    except Exception as exc:
        logger.warning("LocalVisionClassifier module unavailable: %s", exc)
        return None
    model_name = getattr(settings, "local_vision_model", "") or None
    try:
        clf = LocalVisionClassifier(device=settings.device, model_name=model_name)
    except Exception as exc:
        logger.warning("Failed to initialize LocalVisionClassifier: %s", exc)
        return None
    if not bool(getattr(clf, "is_available", False)):
        logger.warning("LocalVisionClassifier is unavailable on this host")
        return None
    logger.info("LocalVisionClassifier enabled (%s)", _classifier_label(clf))
    return clf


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
        local_classifier: Any | None = None,
        local_classifier_factory: Callable[[], Any | None] | None = None,
        source_status_fn: Callable[[], str] | None = None,
        telemetry_interval_s: float = 0.75,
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
        self.local_classifier = local_classifier
        self._local_classifier_factory = local_classifier_factory
        self._source_status_fn = source_status_fn
        self._telemetry_interval_s = max(0.25, float(telemetry_interval_s))
        self._stop_event = threading.Event()
        self._inf_thread: threading.Thread | None = None
        self._disp_thread: threading.Thread | None = None
        self._state_lock = threading.Lock()
        self._local_init_lock = asyncio.Lock()
        self._local_init_failed = False
        self._jev_consecutive_errors = 0
        self._jev_fallback_ts = 0.0
        self._source_generation = 0
        self._latest_poses: list[tuple[int, PoseDetection]] = []
        self._alert_label: str | None = None
        self._alert_until: float = 0.0
        self._last_processed_id = -1
        self._last_jev_ts = 0.0
        self._last_vision_sample_ts = 0.0
        self._last_person_seen_ts = 0.0
        self._last_multi_person_ts = 0.0
        self._jev_in_flight = False
        self._last_jev_event_ts: dict[EventType, float] = {}
        self._jev_aggression_streak = 0
        self._last_kinematic_aggression_ts = 0.0
        self._eof_flushed = False
        self._last_telemetry_ts = 0.0
        self._last_person_count = 0
        self._last_focus_boxes: list[tuple[float, float, float, float]] = []
        self._last_fall_score = 0.0
        self._last_aggression_score = 0.0
        self.fps = 0.0

        if self.jev_classifier is not None:
            self._classifier_mode = "jev"
        elif self.local_classifier is not None and bool(
            getattr(self.local_classifier, "is_available", True)
        ):
            self._classifier_mode = "local_gpu"
        else:
            self._classifier_mode = "kinematic"
        self._classifier_warning: str | None = None

    @property
    def classifier_mode(self) -> str:
        with self._state_lock:
            return self._classifier_mode

    @property
    def classifier_warning(self) -> str | None:
        with self._state_lock:
            return self._classifier_warning

    def _get_source_status(self) -> str:
        if self._source_status_fn is None:
            return "running"
        try:
            return str(self._source_status_fn())
        except Exception:
            return "unknown"

    def _jev_is_usable(self) -> bool:
        if self.jev_classifier is None:
            return False
        if getattr(self.jev_classifier, "auth_failed", False) is True:
            return False
        return self._jev_consecutive_errors < 3

    def _local_is_usable(self) -> bool:
        return self.local_classifier is not None and bool(
            getattr(self.local_classifier, "is_available", True)
        )

    def _is_kinematic_fallback(self) -> bool:
        if self._jev_is_usable():
            return False
        if self._local_is_usable():
            return False
        if self._local_classifier_factory is not None and not self._local_init_failed:
            return False
        return True

    def build_telemetry_payload(
        self,
        *,
        persons: int | None = None,
        fall_score: float | None = None,
        aggression_score: float | None = None,
    ) -> dict[str, object]:
        with self._state_lock:
            p_count = self._last_person_count if persons is None else persons
            f_score = self._last_fall_score if fall_score is None else fall_score
            a_score = self._last_aggression_score if aggression_score is None else aggression_score
            mode = self._classifier_mode
            warning = self._classifier_warning
            fps = round(self.fps, 1)
        return {
            "kind": "telemetry",
            "persons": p_count,
            "fall_score": round(float(f_score), 2),
            "aggression_score": round(float(a_score), 2),
            "classifier_mode": mode,
            "classifier_warning": warning,
            "inference_fps": fps,
            "source_status": self._get_source_status(),
        }

    def _schedule_coro(self, coro: Any) -> bool:
        try:
            asyncio.run_coroutine_threadsafe(coro, self.loop)
            return True
        except Exception:
            coro.close()
            return False

    def _maybe_emit_heartbeat(self, now_wall: float) -> None:
        with self._state_lock:
            if (now_wall - self._last_telemetry_ts) < self._telemetry_interval_s:
                return
            self._last_telemetry_ts = now_wall
        payload = self.build_telemetry_payload()
        self._schedule_coro(self.broadcaster.broadcast_json(payload))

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

    def _maybe_flush_eof(self, packet: FramePacket, now_wall: float) -> None:
        if self._get_source_status() != "eof":
            return
        if self._is_kinematic_fallback():
            with self._state_lock:
                self._eof_flushed = True
            return

        with self._state_lock:
            if self._eof_flushed or self._jev_in_flight:
                return
            unseen_frames = packet.timestamp > self._last_vision_sample_ts
            stranded_streak = self._jev_aggression_streak >= 1
            if not unseen_frames and not stranded_streak:
                self._eof_flushed = True
                return
            person_count = self._last_person_count
            focus_boxes = list(self._last_focus_boxes)
            recently_seen = (now_wall - self._last_person_seen_ts) <= 8.0
            recently_multi = (now_wall - self._last_multi_person_ts) <= 12.0
            if not (person_count >= 1 or recently_seen or recently_multi):
                self._eof_flushed = True
                return
            last_sample_ts = self._last_vision_sample_ts
            gen = self._source_generation
            self._eof_flushed = True
            self._last_jev_ts = now_wall
            self._last_vision_sample_ts = packet.timestamp
            self._jev_in_flight = True

        seq = self.ring_buffer.get_sequence(
            packet.camera_id,
            since_ts=last_sample_ts,
            max_window_s=1.2,
        )
        if not seq:
            seq = [packet.frame_bgr.copy()]
        scheduled = self._schedule_coro(
            self._classify_with_jev(
                seq,
                packet.camera_id,
                packet.frame_id,
                packet.timestamp,
                person_count,
                allow_fall_without_pose=recently_seen or recently_multi,
                allow_aggression_occlusion=recently_multi,
                focus_boxes=focus_boxes or None,
                source_generation=gen,
            )
        )
        if not scheduled:
            with self._state_lock:
                if gen == self._source_generation:
                    self._jev_in_flight = False

    def _run_inference(self) -> None:
        last_ts = time.time()
        while not self._stop_event.is_set():
            now_wall = time.time()
            packet = self.ring_buffer.get_latest(self.camera_id)
            if packet is None:
                if (now_wall - last_ts) > 2.0:
                    self.fps = 0.0
                self._maybe_emit_heartbeat(now_wall)
                time.sleep(0.005)
                continue

            with self._state_lock:
                last_proc_id = self._last_processed_id

            if packet.frame_id == last_proc_id:
                if (now_wall - last_ts) > 2.0:
                    self.fps = 0.0
                self._maybe_flush_eof(packet, now_wall)
                self._maybe_emit_heartbeat(now_wall)
                time.sleep(0.005)
                continue

            with self._state_lock:
                self._last_processed_id = packet.frame_id
                self._eof_flushed = False

            detections = self.pose_engine.infer(packet.frame_bgr)
            tracked_poses, confirmed_events = self.temporal_engine.process_frame(
                camera_id=packet.camera_id,
                frame_id=packet.frame_id,
                timestamp=packet.timestamp,
                detections=detections,
            )

            person_count = len(detections)
            focus_boxes = [
                (
                    float(d.bbox_xyxy[0]),
                    float(d.bbox_xyxy[1]),
                    float(d.bbox_xyxy[2]),
                    float(d.bbox_xyxy[3]),
                )
                for d in detections
            ]
            kinematic_aggression = any(ev.event_type == "AGGRESSION" for ev in confirmed_events)
            kinematic_hit = bool(confirmed_events)

            # Periodically recover from transient Jev fallback (never if auth_failed)
            with self._state_lock:
                if (
                    self._classifier_mode == "jev_fallback_kinematic"
                    and self.jev_classifier is not None
                    and getattr(self.jev_classifier, "auth_failed", False) is not True
                    and (now_wall - self._jev_fallback_ts) >= 30.0
                ):
                    self._jev_consecutive_errors = 0
                    self._classifier_mode = "jev"
                    self._classifier_warning = None

            kinematic_fallback = self._is_kinematic_fallback()

            with self._state_lock:
                self._latest_poses = tracked_poses
                self._last_person_count = person_count
                self._last_focus_boxes = focus_boxes
                if person_count >= 1:
                    self._last_person_seen_ts = now_wall
                if person_count >= 2:
                    self._last_multi_person_ts = now_wall
                if kinematic_aggression:
                    self._last_kinematic_aggression_ts = packet.timestamp
                emitted_kinematic_events: list[ConfirmedEvent] = []
                if confirmed_events and kinematic_fallback:
                    for ev in confirmed_events:
                        thresh = (
                            settings.jev_fall_threshold
                            if ev.event_type == "FALL"
                            else settings.jev_aggression_threshold
                        )
                        if ev.confidence >= thresh:
                            emitted_kinematic_events.append(ev)
                    if emitted_kinematic_events:
                        self._alert_label = emitted_kinematic_events[0].event_type
                        self._alert_until = now_wall + 3.0
                        for ev in emitted_kinematic_events:
                            if ev.event_type == "FALL":
                                self._last_fall_score = ev.confidence
                            elif ev.event_type == "AGGRESSION":
                                self._last_aggression_score = ev.confidence
                elif kinematic_fallback and now_wall >= self._alert_until:
                    self._last_fall_score = 0.0
                    self._last_aggression_score = 0.0
                elif person_count == 0 and (now_wall - self._last_person_seen_ts) > 12.0:
                    self._last_fall_score = 0.0
                    self._last_aggression_score = 0.0

                recently_seen = (now_wall - self._last_person_seen_ts) <= 8.0
                recently_multi = (now_wall - self._last_multi_person_ts) <= 12.0
                in_flight = self._jev_in_flight
                last_jev_ts = self._last_jev_ts
                last_sample_ts = self._last_vision_sample_ts
                gen = self._source_generation

            if not kinematic_fallback:
                min_interval = 0.25 if kinematic_hit else settings.jev_interval_s
                if (
                    (person_count >= 1 or recently_seen or recently_multi)
                    and not in_flight
                    and (now_wall - last_jev_ts) >= min_interval
                ):
                    with self._state_lock:
                        self._last_jev_ts = now_wall
                        self._last_vision_sample_ts = packet.timestamp
                        self._jev_in_flight = True
                    seq = self.ring_buffer.get_sequence(
                        packet.camera_id,
                        since_ts=last_sample_ts,
                        max_window_s=1.2,
                    )
                    if not seq:
                        seq = [packet.frame_bgr.copy()]
                    scheduled = self._schedule_coro(
                        self._classify_with_jev(
                            seq,
                            packet.camera_id,
                            packet.frame_id,
                            packet.timestamp,
                            person_count,
                            allow_fall_without_pose=recently_seen or recently_multi,
                            allow_aggression_occlusion=recently_multi,
                            focus_boxes=focus_boxes or None,
                            source_generation=gen,
                        )
                    )
                    if not scheduled:
                        with self._state_lock:
                            if gen == self._source_generation:
                                self._jev_in_flight = False
            else:
                for ev in emitted_kinematic_events:
                    self._schedule_coro(self._persist_and_broadcast(ev))

            now = time.time()
            dt = max(1e-3, now - last_ts)
            self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt)
            last_ts = now
            self._maybe_emit_heartbeat(now)

    async def _ensure_local_classifier(self, reason: str | None = None) -> Any | None:
        if self._local_is_usable():
            return self.local_classifier
        if self._local_init_failed or self._local_classifier_factory is None:
            return None

        async with self._local_init_lock:
            if self._local_is_usable():
                return self.local_classifier
            if self._local_init_failed:
                return None

            if reason:
                with self._state_lock:
                    self._classifier_warning = (
                        f"{reason} — cargando detector local en GPU..."
                    )
                    self._last_telemetry_ts = time.time()
                await self.broadcaster.broadcast_json(self.build_telemetry_payload())

            try:
                clf = await asyncio.to_thread(self._local_classifier_factory)
            except Exception as exc:
                logger.warning("Lazy LocalVisionClassifier init failed: %s", exc)
                clf = None

            if clf is not None and bool(getattr(clf, "is_available", True)):
                self.local_classifier = clf
                return clf
            self._local_init_failed = True
            return None

    async def _activate_jev_fallback(self, reason: str) -> Any | None:
        local_clf = await self._ensure_local_classifier(reason=reason)
        if local_clf is not None:
            label = _classifier_label(local_clf)
            warning = _format_fallback_warning(reason, local_label=label)
            with self._state_lock:
                self._classifier_mode = "jev_fallback_local"
                self._classifier_warning = warning
                self._last_telemetry_ts = time.time()
            logger.warning("Switched visual classifier to local GPU fallback: %s", warning)
            await self.broadcaster.broadcast_json(self.build_telemetry_payload())
            return local_clf

        warning = _format_fallback_warning(reason, local_label=None)
        with self._state_lock:
            self._classifier_mode = "jev_fallback_kinematic"
            self._classifier_warning = warning
            self._jev_fallback_ts = time.time()
            self._last_telemetry_ts = time.time()
        logger.warning("Switched to kinematic fallback: %s", warning)
        await self.broadcaster.broadcast_json(self.build_telemetry_payload())
        return None

    async def _classify_with_jev(
        self,
        frames_bgr: list,
        camera_id: str,
        frame_id: int,
        timestamp: float,
        person_count: int,
        allow_fall_without_pose: bool = False,
        allow_aggression_occlusion: bool = False,
        focus_boxes: list[tuple[float, float, float, float]] | None = None,
        source_generation: int | None = None,
    ) -> None:
        try:
            res: JevClassification | None = None
            active_source = "jev"

            if self._jev_is_usable():
                assert self.jev_classifier is not None
                res = await self.jev_classifier.classify(
                    frames_bgr,
                    person_count,
                    allow_fall_without_pose=allow_fall_without_pose,
                    allow_aggression_occlusion=allow_aggression_occlusion,
                    focus_boxes=focus_boxes,
                )
                if res is not None:
                    self._jev_consecutive_errors = 0
                else:
                    auth_failed = getattr(self.jev_classifier, "auth_failed", False) is True
                    raw_err = getattr(self.jev_classifier, "last_error", None)
                    err_str = raw_err if isinstance(raw_err, str) and raw_err else None
                    if auth_failed:
                        reason = err_str or "TypeSafe API key rejected (HTTP 401/403)"
                        local_clf = await self._activate_jev_fallback(reason)
                        if local_clf is None:
                            return
                        if source_generation is not None:
                            with self._state_lock:
                                if source_generation != self._source_generation:
                                    return
                        active_source = "local"
                        res = await local_clf.classify(
                            frames_bgr,
                            person_count,
                            allow_fall_without_pose=allow_fall_without_pose,
                            allow_aggression_occlusion=allow_aggression_occlusion,
                            focus_boxes=focus_boxes,
                        )
                    elif err_str is not None:
                        self._jev_consecutive_errors += 1
                        if self._jev_consecutive_errors >= 3:
                            local_clf = await self._activate_jev_fallback(err_str)
                            if local_clf is None:
                                return
                            if source_generation is not None:
                                with self._state_lock:
                                    if source_generation != self._source_generation:
                                        return
                            active_source = "local"
                            res = await local_clf.classify(
                                frames_bgr,
                                person_count,
                                allow_fall_without_pose=allow_fall_without_pose,
                                allow_aggression_occlusion=allow_aggression_occlusion,
                                focus_boxes=focus_boxes,
                            )
                        else:
                            return
                    else:
                        return
            else:
                if self.jev_classifier is not None and self._classifier_mode == "jev":
                    raw_err = getattr(self.jev_classifier, "last_error", None)
                    reason = (
                        raw_err
                        if isinstance(raw_err, str) and raw_err
                        else "TypeSafe API key rejected (HTTP 401/403)"
                    )
                    local_clf = await self._activate_jev_fallback(reason)
                else:
                    local_clf = self.local_classifier
                    if not self._local_is_usable():
                        local_clf = await self._ensure_local_classifier()
                if local_clf is None:
                    return
                if source_generation is not None:
                    with self._state_lock:
                        if source_generation != self._source_generation:
                            return
                active_source = "local"
                res = await local_clf.classify(
                    frames_bgr,
                    person_count,
                    allow_fall_without_pose=allow_fall_without_pose,
                    allow_aggression_occlusion=allow_aggression_occlusion,
                    focus_boxes=focus_boxes,
                )

            if res is None:
                return

            with self._state_lock:
                if source_generation is not None and source_generation != self._source_generation:
                    logger.debug("Dropping stale visual classification result from previous source")
                    return
                self._last_person_count = person_count
                self._last_fall_score = res.fall_score
                self._last_aggression_score = res.aggression_score
                self._last_telemetry_ts = time.time()

            logger.info(
                "Vision scores [%s] (persons=%d): fall=%.2f aggression=%.2f",
                active_source,
                person_count,
                res.fall_score,
                res.aggression_score,
            )
            await self.broadcaster.broadcast_json(
                self.build_telemetry_payload(
                    persons=person_count,
                    fall_score=res.fall_score,
                    aggression_score=res.aggression_score,
                )
            )

            triggered: list[tuple[EventType, float]] = []
            if res.fall_score >= settings.jev_fall_threshold:
                triggered.append(("FALL", res.fall_score))

            agg_threshold = settings.jev_aggression_threshold
            high_conf_threshold = max(
                agg_threshold,
                float(getattr(settings, "jev_high_conf_aggression_threshold", 0.85)),
            )
            aggression_eligible = person_count >= 2 or allow_aggression_occlusion
            with self._state_lock:
                if aggression_eligible and res.aggression_score >= agg_threshold:
                    self._jev_aggression_streak += 1
                    high_conf_hit = res.aggression_score >= high_conf_threshold
                    last_kin_ts = self._last_kinematic_aggression_ts
                    kinematic_corroborated = (
                        last_kin_ts > 0.0 and -0.5 <= (timestamp - last_kin_ts) <= 1.5
                    )
                    if (
                        high_conf_hit
                        or kinematic_corroborated
                        or self._jev_aggression_streak >= 2
                    ):
                        triggered.append(("AGGRESSION", res.aggression_score))
                else:
                    self._jev_aggression_streak = 0

            for ev_type, conf in triggered:
                with self._state_lock:
                    if (
                        source_generation is not None
                        and source_generation != self._source_generation
                    ):
                        return
                    last_ts = self._last_jev_event_ts.get(ev_type, 0.0)
                    if (timestamp - last_ts) < settings.event_cooldown_s:
                        continue
                    self._last_jev_event_ts[ev_type] = timestamp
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
            with self._state_lock:
                if source_generation is None or source_generation == self._source_generation:
                    self._jev_in_flight = False

    async def _persist_and_broadcast(self, ev: ConfirmedEvent) -> None:
        record = await self.event_store.create_event(
            event_id=ev.event_id,
            camera_id=ev.camera_id,
            event_type=ev.event_type,
            timestamp=ev.timestamp,
            confidence=ev.confidence,
        )
        await self.broadcaster.broadcast(record)

    def reset_state(self) -> None:
        """Reset transient tracking, cooldowns, and grace timers when switching video sources."""
        with self._state_lock:
            self._source_generation += 1
            self._latest_poses = []
            self._alert_label = None
            self._alert_until = 0.0
            self._last_processed_id = -1
            self._last_jev_ts = 0.0
            self._last_vision_sample_ts = 0.0
            self._last_person_seen_ts = 0.0
            self._last_multi_person_ts = 0.0
            self._last_jev_event_ts.clear()
            self._jev_aggression_streak = 0
            self._last_kinematic_aggression_ts = 0.0
            self._jev_in_flight = False
            self._eof_flushed = False
            self._last_person_count = 0
            self._last_focus_boxes = []
            self._last_fall_score = 0.0
            self._last_aggression_score = 0.0
            if (
                self.jev_classifier is not None
                and getattr(self.jev_classifier, "auth_failed", False) is not True
            ):
                self._jev_consecutive_errors = 0
                self._jev_fallback_ts = 0.0
                self._classifier_mode = "jev"
                self._classifier_warning = None
        self.temporal_engine.reset_camera(self.camera_id)

    def stop(self) -> None:
        self._stop_event.set()
        if self._inf_thread is not None:
            self._inf_thread.join(timeout=3.0)
            self._inf_thread = None
        if self._disp_thread is not None:
            self._disp_thread.join(timeout=2.0)
            self._disp_thread = None

    async def close_classifiers(self) -> None:
        if self.jev_classifier is not None:
            await self.jev_classifier.close()
        if self.local_classifier is not None and hasattr(self.local_classifier, "close"):
            await self.local_classifier.close()


def create_app(enable_hardware: bool = True) -> FastAPI:
    """Create FastAPI app; set enable_hardware=False in unit/API tests."""
    event_store = EventStore(settings.db_path)
    broadcaster = EventBroadcaster()
    frame_holder = LatestFrameHolder(settings.stream_width, settings.stream_height)
    webrtc_manager = WebRTCManager(frame_holder, target_fps=settings.capture_fps)

    def _source_status_for(app_ref: FastAPI) -> str:
        cw = getattr(app_ref.state, "capture_worker", None)
        if cw is None:
            return "unavailable"
        return str(getattr(cw.source, "status", "running" if cw.running else "idle"))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await event_store.init()

        capture_worker: CaptureWorker | None = None
        pipeline: InferencePipeline | None = None
        jev_classifier: JevClassifier | None = None
        local_classifier: Any | None = None
        local_classifier_factory: Callable[[], Any | None] | None = None

        app.state.event_store = event_store
        app.state.broadcaster = broadcaster
        app.state.capture_worker = None
        app.state.ring_buffer = None
        app.state.pipeline = None
        app.state.source_mode = "webcam"
        app.state.source_title = "Webcam"
        app.state.source_lock = asyncio.Lock()

        if enable_hardware:
            local_enabled = bool(getattr(settings, "local_vision_enabled", True))
            if settings.typesafe_api_key:
                jev_classifier = JevClassifier(
                    api_key=settings.typesafe_api_key,
                    model=settings.jev_model,
                )
                logger.info("JevClassifier enabled (model=%s)", settings.jev_model)
                if local_enabled:
                    local_classifier_factory = _build_local_vision_classifier
            elif local_enabled:
                local_classifier = await asyncio.to_thread(_build_local_vision_classifier)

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

            pose_kwargs: dict[str, Any] = {
                "inference_size": settings.inference_size,
                "confidence_threshold": settings.confidence_threshold,
                "device": settings.device,
            }
            pose_sig = inspect.signature(PoseEngine.__init__)
            for attr, default in (
                ("model_resolution", 0),
                ("use_fp16", True),
                ("nms_iou_threshold", 0.65),
            ):
                if attr in pose_sig.parameters:
                    pose_kwargs[attr] = getattr(settings, attr, default)
            pose_engine = PoseEngine(**pose_kwargs)

            temporal_engine = TemporalEventEngine(
                confirmation_window_s=settings.confirmation_window_s,
                fall_dy_dt_threshold=settings.fall_dy_dt_threshold,
                fall_torso_angle_deg=settings.fall_torso_angle_deg,
                aggression_proximity_ratio=settings.aggression_proximity_ratio,
                aggression_limb_accel_threshold=settings.aggression_limb_accel_threshold,
                event_cooldown_s=settings.event_cooldown_s,
            )
            app.state.capture_worker = capture_worker
            app.state.ring_buffer = ring_buffer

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
                local_classifier=local_classifier,
                local_classifier_factory=local_classifier_factory,
                source_status_fn=lambda: _source_status_for(app),
            )
            app.state.pipeline = pipeline
            pipeline.start()

        try:
            yield
        finally:
            if pipeline is not None:
                pipeline.stop()
            if app.state.capture_worker is not None:
                app.state.capture_worker.stop()
            if pipeline is not None:
                await pipeline.close_classifiers()
            else:
                if jev_classifier is not None:
                    await jev_classifier.close()
                if local_classifier is not None and hasattr(local_classifier, "close"):
                    await local_classifier.close()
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
        source_status = _source_status_for(app)
        classifier_mode = (
            getattr(pipeline, "classifier_mode", "kinematic")
            if pipeline is not None
            else "kinematic"
        )
        classifier_warning = (
            getattr(pipeline, "classifier_warning", None) if pipeline is not None else None
        )
        return {
            "status": "ok",
            "camera_running": bool(capture_worker and capture_worker.running),
            "inference_fps": round(pipeline.fps, 1) if pipeline else 0.0,
            "source_mode": getattr(app.state, "source_mode", "webcam"),
            "source_title": getattr(app.state, "source_title", "Webcam"),
            "source_status": source_status,
            "classifier_mode": classifier_mode,
            "classifier_warning": classifier_warning,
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
        pipeline = getattr(app.state, "pipeline", None)
        if pipeline is not None and hasattr(pipeline, "build_telemetry_payload"):
            try:
                await ws.send_json(pipeline.build_telemetry_payload())
            except Exception:
                await broadcaster.disconnect(ws)
                return
        try:
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            await broadcaster.disconnect(ws)

    return app


app = create_app(enable_hardware=True)
