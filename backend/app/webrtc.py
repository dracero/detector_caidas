"""WebRTC signaling and 1080p annotated VideoStreamTrack using aiortc."""

from __future__ import annotations

import asyncio
import threading

import cv2
import numpy as np
from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
from av import VideoFrame


class LatestFrameHolder:
    """Thread-safe container for the latest 1080p annotated BGR frame."""

    def __init__(self, width: int = 1920, height: int = 1080) -> None:
        self.width = width
        self.height = height
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None

    def update(self, frame_bgr: np.ndarray) -> None:
        if frame_bgr.shape[1] != self.width or frame_bgr.shape[0] != self.height:
            resized = cv2.resize(
                frame_bgr, (self.width, self.height), interpolation=cv2.INTER_LINEAR
            )
        else:
            resized = frame_bgr
        with self._lock:
            self._frame = resized

    def get(self) -> np.ndarray:
        with self._lock:
            if self._frame is not None:
                return self._frame.copy()
        placeholder = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        cv2.putText(
            placeholder,
            "Waiting for camera stream...",
            (60, self.height // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.4,
            (180, 180, 180),
            2,
            cv2.LINE_AA,
        )
        return placeholder


class AnnotatedVideoTrack(VideoStreamTrack):
    """aiortc VideoStreamTrack emitting the latest annotated 1080p frame."""

    kind = "video"

    def __init__(self, holder: LatestFrameHolder, target_fps: int = 30) -> None:
        super().__init__()
        self._holder = holder
        self._frame_interval = 1.0 / max(1, target_fps)

    async def recv(self) -> VideoFrame:
        pts, time_base = await self.next_timestamp()
        await asyncio.sleep(self._frame_interval * 0.25)
        bgr = self._holder.get()
        frame = VideoFrame.from_ndarray(bgr, format="bgr24")
        frame.pts = pts
        frame.time_base = time_base
        return frame


class WebRTCManager:
    """Manages active RTCPeerConnection sessions."""

    def __init__(self, frame_holder: LatestFrameHolder, target_fps: int = 30) -> None:
        self._holder = frame_holder
        self._target_fps = target_fps
        self._pcs: set[RTCPeerConnection] = set()

    async def handle_offer(self, sdp: str, sdp_type: str) -> dict[str, str]:
        pc = RTCPeerConnection()
        self._pcs.add(pc)

        @pc.on("connectionstatechange")
        async def on_state_change() -> None:
            if pc.connectionState in {"failed", "closed", "disconnected"}:
                await self._close_pc(pc)

        pc.addTrack(AnnotatedVideoTrack(self._holder, target_fps=self._target_fps))
        await pc.setRemoteDescription(RTCSessionDescription(sdp=sdp, type=sdp_type))
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)

        return {
            "sdp": pc.localDescription.sdp,
            "type": pc.localDescription.type,
        }

    async def _close_pc(self, pc: RTCPeerConnection) -> None:
        if pc in self._pcs:
            self._pcs.discard(pc)
            await pc.close()

    async def close_all(self) -> None:
        for pc in list(self._pcs):
            await self._close_pc(pc)
