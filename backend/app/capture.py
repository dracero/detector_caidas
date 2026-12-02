"""Video ingestion abstraction (FrameSource) and 4K RAM ring buffer."""

from __future__ import annotations

import platform
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np
import yt_dlp


@dataclass(slots=True)
class FramePacket:
    """Single captured frame with camera identity and monotonic wall timestamp."""

    camera_id: str
    frame_id: int
    timestamp: float
    frame_bgr: np.ndarray


class FrameSource(Protocol):
    """Abstract frame source allowing local webcam or future ESP32 WebSocket streams."""

    camera_id: str

    def start(self) -> None: ...

    def read(self) -> FramePacket | None: ...

    def stop(self) -> None: ...


class WebcamSource:
    """Local USB/V4L2 webcam source configured for 4K MJPG capture."""

    def __init__(
        self,
        camera_id: str,
        device: int | str = 0,
        width: int = 3840,
        height: int = 2160,
        fps: int = 30,
    ) -> None:
        self.camera_id = camera_id
        self.device = device
        self.width = width
        self.height = height
        self.fps = fps
        self._cap: cv2.VideoCapture | None = None
        self._frame_id = 0

    def start(self) -> None:
        backend = cv2.CAP_V4L2 if platform.system() == "Linux" else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.device, backend)
        if not cap.isOpened() and backend != cv2.CAP_ANY:
            cap = cv2.VideoCapture(self.device)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open camera device: {self.device}")

        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap = cap

    def read(self) -> FramePacket | None:
        if self._cap is None:
            return None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        self._frame_id += 1
        return FramePacket(
            camera_id=self.camera_id,
            frame_id=self._frame_id,
            timestamp=time.time(),
            frame_bgr=frame,
        )

    def stop(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class YouTubeSource:
    """Streams a YouTube video URL at real-time 1x FPS via yt-dlp + OpenCV."""

    def __init__(self, camera_id: str, url: str) -> None:
        self.camera_id = camera_id
        self.url = url
        self.title = url
        self._cap: cv2.VideoCapture | None = None
        self._frame_id = 0
        self._frame_interval = 1.0 / 30.0
        self._last_read_ts = 0.0

    def start(self) -> None:
        ydl_opts = {
            "format": "best[ext=mp4][height<=720]/best[height<=720]/best",
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(self.url, download=False)
            stream_url = info.get("url")
            self.title = info.get("title") or self.url
        if not stream_url:
            raise RuntimeError("No playable stream URL found for YouTube link")

        cap = cv2.VideoCapture(stream_url)
        if not cap.isOpened():
            raise RuntimeError("Unable to open resolved YouTube video stream")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps and 5.0 <= fps <= 60.0:
            self._frame_interval = 1.0 / float(fps)
        self._cap = cap
        self._last_read_ts = time.time()

    def read(self) -> FramePacket | None:
        if self._cap is None:
            return None
        now = time.time()
        elapsed = now - self._last_read_ts
        if elapsed < self._frame_interval:
            time.sleep(self._frame_interval - elapsed)
        self._last_read_ts = time.time()

        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        self._frame_id += 1
        return FramePacket(
            camera_id=self.camera_id,
            frame_id=self._frame_id,
            timestamp=time.time(),
            frame_bgr=frame,
        )

    def stop(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class RingBuffer:
    """Thread-safe bounded RAM buffer storing recent raw frames per camera."""

    def __init__(self, max_frames: int = 300) -> None:
        self._max_frames = max(1, max_frames)
        self._buffers: dict[str, deque[FramePacket]] = {}
        self._lock = threading.Lock()

    def push(self, packet: FramePacket) -> None:
        with self._lock:
            buf = self._buffers.get(packet.camera_id)
            if buf is None:
                buf = deque(maxlen=self._max_frames)
                self._buffers[packet.camera_id] = buf
            buf.append(packet)

    def get_latest(self, camera_id: str) -> FramePacket | None:
        with self._lock:
            buf = self._buffers.get(camera_id)
            return buf[-1] if buf else None

    def get_by_id(self, camera_id: str, frame_id: int) -> FramePacket | None:
        with self._lock:
            buf = self._buffers.get(camera_id)
            if not buf:
                return None
            for packet in reversed(buf):
                if packet.frame_id == frame_id:
                    return packet
            # Fallback to closest frame if exact frame was evicted
            return min(buf, key=lambda p: abs(p.frame_id - frame_id))

    def clear(self, camera_id: str) -> None:
        with self._lock:
            self._buffers.pop(camera_id, None)

    def get_sequence(
        self, camera_id: str, offsets_s: tuple[float, ...] = (0.9, 0.6, 0.3, 0.0)
    ) -> list[np.ndarray]:
        """Return frames closest to (latest_ts - offset) for temporal classification."""
        with self._lock:
            buf = self._buffers.get(camera_id)
            if not buf:
                return []
            latest_ts = buf[-1].timestamp
            frames: list[np.ndarray] = []
            for off in offsets_s:
                target_ts = latest_ts - off
                closest = min(buf, key=lambda p: abs(p.timestamp - target_ts))
                frames.append(closest.frame_bgr.copy())
            return frames


class CaptureWorker:
    """Background capture loop populating a RingBuffer from a FrameSource."""

    def __init__(self, source: FrameSource, ring_buffer: RingBuffer) -> None:
        self.source = source
        self.ring_buffer = ring_buffer
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.running = False

    def start(self) -> None:
        self.source.start()
        self._stop_event.clear()
        self.running = True
        self._thread = threading.Thread(target=self._run, name="capture-worker", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop_event.is_set():
            packet = self.source.read()
            if packet is not None:
                self.ring_buffer.push(packet)
            else:
                time.sleep(0.005)

    def stop(self) -> None:
        self._stop_event.set()
        self.running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self.source.stop()
