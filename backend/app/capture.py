"""Video ingestion abstraction (FrameSource) and 4K RAM ring buffer."""

from __future__ import annotations

import platform
import shutil
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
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
        self.title = "Webcam"
        self.status = "idle"
        self._cap: cv2.VideoCapture | None = None
        self._temp_dir: Path | None = None
        self._frame_id = 0

    def start(self) -> None:
        backend = cv2.CAP_V4L2 if platform.system() == "Linux" else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.device, backend)
        if not cap.isOpened() and backend != cv2.CAP_ANY:
            cap.release()
            cap = cv2.VideoCapture(self.device)
        if not cap.isOpened():
            cap.release()
            self.status = "error"
            raise RuntimeError(f"Unable to open camera device: {self.device}")

        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap = cap
        self.status = "running"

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
        if self.status != "error":
            self.status = "stopped"


YOUTUBE_FORMAT = (
    "bestvideo[ext=mp4][protocol=https][height<=720]/"
    "bestvideo[protocol=https][height<=720]/"
    "bestvideo[height<=720]/best[height<=720]/bestvideo/best"
)


def _pick_stream_url(info: dict) -> str | None:
    """Resolve a direct video stream URL from a yt-dlp info dictionary."""
    if info.get("entries"):
        first = next((entry for entry in info["entries"] if entry), None)
        if first is not None:
            info = first

    stream_url = info.get("url")
    if stream_url:
        return str(stream_url)

    for key, reverse in (("requested_formats", False), ("formats", True)):
        formats = info.get(key) or []
        candidates = reversed(formats) if reverse else formats
        video_url: str | None = None
        fallback_url: str | None = None
        for fmt in candidates:
            url = fmt.get("url")
            if not url:
                continue
            if fmt.get("vcodec") not in (None, "none"):
                video_url = str(url)
                break
            if fallback_url is None:
                fallback_url = str(url)
        if video_url:
            return video_url
        if fallback_url:
            return fallback_url
    return None


class YouTubeSource:
    """Streams a YouTube video URL at real-time 1x FPS via yt-dlp + OpenCV."""

    def __init__(
        self,
        camera_id: str,
        url: str,
        max_read_retries: int = 3,
        retry_delay_s: float = 0.05,
    ) -> None:
        self.camera_id = camera_id
        self.url = url
        self.title = url
        self.status = "idle"
        self._cap: cv2.VideoCapture | None = None
        self._temp_dir: Path | None = None
        self._frame_id = 0
        self._frame_interval = 1.0 / 30.0
        self._last_read_ts = 0.0
        self._max_read_retries = max(0, max_read_retries)
        self._retry_delay_s = max(0.0, retry_delay_s)
        self._stop_requested = False

    def start(self) -> None:
        self._stop_requested = False
        self.status = "starting"
        ydl_opts = {
            "format": YOUTUBE_FORMAT,
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
        }
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(self.url, download=False)
        except Exception as exc:
            self.status = "error"
            raise RuntimeError(f"Failed to resolve YouTube stream: {exc}") from exc

        if not info:
            self.status = "error"
            raise RuntimeError("No metadata returned for YouTube link")

        if info.get("entries"):
            first = next((entry for entry in info["entries"] if entry), None)
            if first is None:
                self.status = "error"
                raise RuntimeError("No playable entries found for YouTube link")
            info = first

        stream_url = _pick_stream_url(info)
        raw_title = info.get("title")
        self.title = str(raw_title).strip() if raw_title and str(raw_title).strip() else self.url
        if not stream_url:
            self.status = "error"
            raise RuntimeError("No playable stream URL found for YouTube link")

        cap = cv2.VideoCapture(stream_url)
        if not cap.isOpened():
            cap.release()
            # OpenCV ffmpeg TLS may fail on googlevideo URLs; download to temp file via yt-dlp
            temp_dir = Path(tempfile.mkdtemp(prefix="pose_yt_"))
            self._temp_dir = temp_dir
            dl_opts = {
                **ydl_opts,
                "outtmpl": str(temp_dir / "%(id)s.%(ext)s"),
            }
            try:
                with yt_dlp.YoutubeDL(dl_opts) as ydl:
                    dl_info = ydl.extract_info(self.url, download=True)
                    local_path = ydl.prepare_filename(dl_info)
            except Exception as exc:
                self._cleanup_temp()
                self.status = "error"
                raise RuntimeError(f"Failed to download YouTube stream: {exc}") from exc

            cap = cv2.VideoCapture(local_path)
            if not cap.isOpened():
                cap.release()
                self._cleanup_temp()
                self.status = "error"
                raise RuntimeError("Unable to open resolved YouTube video stream")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps and 5.0 <= fps <= 60.0:
            self._frame_interval = 1.0 / float(fps)
        self._cap = cap
        self._last_read_ts = time.time()
        self.status = "running"

    def read(self) -> FramePacket | None:
        if self._cap is None or self._stop_requested or self.status in ("eof", "stopped", "error"):
            return None

        now = time.time()
        elapsed = now - self._last_read_ts
        if elapsed < self._frame_interval:
            time.sleep(self._frame_interval - elapsed)
        self._last_read_ts = time.time()

        attempts = 1 + self._max_read_retries
        for attempt in range(attempts):
            if self._cap is None or self._stop_requested:
                return None
            ok, frame = self._cap.read()
            if ok and frame is not None:
                self.status = "running"
                self._frame_id += 1
                return FramePacket(
                    camera_id=self.camera_id,
                    frame_id=self._frame_id,
                    timestamp=time.time(),
                    frame_bgr=frame,
                )
            if attempt < attempts - 1:
                self.status = "retrying"
                if self._retry_delay_s > 0:
                    time.sleep(self._retry_delay_s)

        self.status = "eof"
        return None

    def _cleanup_temp(self) -> None:
        if self._temp_dir is not None:
            shutil.rmtree(self._temp_dir, ignore_errors=True)
            self._temp_dir = None

    def stop(self) -> None:
        self._stop_requested = True
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._cleanup_temp()
        if self.status != "error":
            self.status = "stopped"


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
        self,
        camera_id: str,
        offsets_s: tuple[float, ...] = (0.9, 0.6, 0.3, 0.0),
        *,
        since_ts: float | None = None,
        max_window_s: float = 1.2,
        num_frames: int = 4,
    ) -> list[np.ndarray]:
        """Return distinct chronological frames covering the requested temporal window.

        When ``since_ts`` is provided, samples ``num_frames`` evenly spaced frames across
        ``[max(since_ts, latest_ts - max_window_s) .. latest_ts]`` to eliminate RTT blind
        gaps while capping the span at ``max_window_s``. Never duplicates identical frames
        when the buffer is fresher than the requested window.
        """
        with self._lock:
            buf = self._buffers.get(camera_id)
            if not buf:
                return []

            packets = list(buf)
            latest_ts = packets[-1].timestamp

            if since_ts is not None:
                k = max(1, int(num_frames))
                window_start = (
                    max(since_ts, latest_ts - max_window_s)
                    if since_ts > 0.0
                    else latest_ts - max_window_s
                )
                window_start = min(window_start, latest_ts)
                candidates = [p for p in packets if p.timestamp >= window_start]
                if len(candidates) < k and len(packets) > len(candidates):
                    # Ensure enough temporal context within max_window_s (or tail of fresh buffer)
                    recent = [p for p in packets if p.timestamp >= latest_ts - max_window_s]
                    if len(recent) >= k:
                        candidates = recent[-k:]
                    elif len(recent) > len(candidates):
                        candidates = recent
                    else:
                        candidates = packets[-min(k, len(packets)) :]

                if len(candidates) <= k:
                    return [p.frame_bgr.copy() for p in candidates]

                start_ts = candidates[0].timestamp
                end_ts = candidates[-1].timestamp
                if k == 1:
                    return [candidates[-1].frame_bgr.copy()]
                targets = [start_ts + (end_ts - start_ts) * (i / (k - 1)) for i in range(k)]
            else:
                k = len(offsets_s)
                if k == 0:
                    return []
                candidates = packets
                if len(candidates) <= k:
                    return [p.frame_bgr.copy() for p in candidates]

                max_off = max(offsets_s)
                available_span = latest_ts - candidates[0].timestamp
                if available_span < max_off and k > 1:
                    start_ts = candidates[0].timestamp
                    targets = [
                        start_ts + (latest_ts - start_ts) * (i / (k - 1)) for i in range(k)
                    ]
                else:
                    targets = [latest_ts - off for off in offsets_s]

            n_cand = len(candidates)
            chosen_indices: list[int] = []
            for i, target_ts in enumerate(targets):
                lo = (chosen_indices[-1] + 1) if chosen_indices else 0
                hi = n_cand - (k - i)
                best_idx = min(
                    range(lo, hi + 1),
                    key=lambda idx: abs(candidates[idx].timestamp - target_ts),
                )
                chosen_indices.append(best_idx)
            return [candidates[idx].frame_bgr.copy() for idx in chosen_indices]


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
                if getattr(self.source, "status", None) == "eof":
                    self.running = False
                    break
                time.sleep(0.005)

    def stop(self) -> None:
        self._stop_event.set()
        self.running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self.source.stop()
