"""Integration tests for SQLite EventStore, RingBuffer, and FastAPI."""

from __future__ import annotations

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import capture as capture_mod
from app import server as server_mod
from app.capture import YOUTUBE_FORMAT, FramePacket, RingBuffer, YouTubeSource
from app.config import settings
from app.jev_classifier import JevClassification
from app.server import InferencePipeline, _draw_annotations, create_app
from app.temporal_engine import PoseDetection


def test_ring_buffer_stores_and_retrieves_frame() -> None:
    buf = RingBuffer(max_frames=5)
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    buf.push(FramePacket(camera_id="cam-0", frame_id=10, timestamp=1.0, frame_bgr=frame))
    buf.push(FramePacket(camera_id="cam-0", frame_id=11, timestamp=1.1, frame_bgr=frame))

    exact = buf.get_by_id("cam-0", 10)
    assert exact is not None and exact.frame_id == 10


def test_api_events_lifecycle_without_saving_images(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    app = create_app(enable_hardware=False)

    with TestClient(app) as client:
        res_health = client.get("/api/health")
        assert res_health.status_code == 200
        health_body = res_health.json()
        assert health_body["status"] == "ok"
        assert health_body["classifier_mode"] == "kinematic"
        assert health_body["classifier_warning"] is None

        store = app.state.event_store
        asyncio.get_event_loop().run_until_complete(
            store.create_event(
                event_id="evt-1",
                camera_id="cam-0",
                event_type="FALL",
                timestamp=time.time(),
                confidence=0.88,
            )
        )

        res_list = client.get("/api/events")
        assert res_list.status_code == 200
        items = res_list.json()
        assert len(items) == 1
        assert items[0]["id"] == "evt-1"
        assert items[0]["status"] == "pending"
        assert "screenshot_url" not in items[0]

        res_patch = client.patch("/api/events/evt-1", json={"status": "confirmed"})
        assert res_patch.status_code == 200
        assert res_patch.json()["status"] == "confirmed"

        # Ensure no image files were created on disk
        assert not (tmp_path / "screenshots").exists()


class _FakePipeline:
    def __init__(self) -> None:
        self.fps = 29.9
        self.reset_calls = 0
        self.classifier_mode = "jev_fallback_local"
        self.classifier_warning = "TypeSafe API key inválida (401) — usando detector local"

    def reset_state(self) -> None:
        self.reset_calls += 1


class _FakeCap:
    def __init__(
        self,
        responses: list[tuple[bool, np.ndarray | None]],
        opened: bool = True,
    ) -> None:
        self._responses = list(responses)
        self._opened = opened
        self.released = False

    def isOpened(self) -> bool:  # noqa: N802
        return self._opened

    def get(self, _prop: int) -> float:
        return 30.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._responses:
            return self._responses.pop(0)
        return (False, None)

    def release(self) -> None:
        self.released = True


def test_youtube_source_format_fallback_and_read_retries(monkeypatch) -> None:
    captured_opts: dict[str, object] = {}
    frame = np.zeros((72, 128, 3), dtype=np.uint8)
    fake_cap = _FakeCap(
        responses=[
            (False, None),
            (False, None),
            (True, frame),
            (False, None),
            (False, None),
            (False, None),
        ]
    )

    class _FakeYDL:
        def __init__(self, opts: dict[str, object]) -> None:
            captured_opts.update(opts)

        def __enter__(self) -> _FakeYDL:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def extract_info(self, _url: str, download: bool = False) -> dict[str, object]:
            assert download is False
            return {
                "title": "Sample Stream",
                "requested_formats": [
                    {"url": "https://cdn.example.com/audio.m4a", "vcodec": "none"},
                    {"url": "https://cdn.example.com/video.mp4", "vcodec": "avc1"},
                ],
            }

    monkeypatch.setattr(capture_mod.yt_dlp, "YoutubeDL", _FakeYDL)
    monkeypatch.setattr(capture_mod.cv2, "VideoCapture", lambda _url: fake_cap)

    src = YouTubeSource(
        camera_id="cam-0",
        url="https://youtube.com/watch?v=test",
        max_read_retries=2,
        retry_delay_s=0.0,
    )
    src.start()

    assert captured_opts["format"] == YOUTUBE_FORMAT
    assert src.title == "Sample Stream"
    assert src.status == "running"

    # Recovers from 2 transient read failures before returning a frame
    pkt = src.read()
    assert pkt is not None
    assert pkt.frame_id == 1
    assert src.status == "running"

    # Exhausts retries and transitions cleanly to EOF
    assert src.read() is None
    assert src.status == "eof"
    # Subsequent reads after EOF return None immediately
    assert src.read() is None

    src.stop()
    assert fake_cap.released is True
    assert src.status == "stopped"


def test_api_source_validation_and_switching(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    app = create_app(enable_hardware=False)

    created_sources: list[object] = []
    webcam_should_fail = False

    class _MockYouTubeSource:
        def __init__(self, camera_id: str, url: str) -> None:
            self.camera_id = camera_id
            self.url = url
            self.title = f"YT:{url.rsplit('/', 1)[-1]}"
            self.status = "idle"
            self.started = False
            self.stopped = False
            created_sources.append(self)

        def start(self) -> None:
            self.started = True
            self.status = "running"

        def read(self) -> FramePacket | None:
            time.sleep(0.01)
            return None

        def stop(self) -> None:
            self.stopped = True
            self.status = "stopped"

    class _MockWebcamSource:
        def __init__(self, camera_id: str, **_kwargs: object) -> None:
            self.camera_id = camera_id
            self.title = "Webcam"
            self.status = "idle"
            self.started = False
            self.stopped = False
            created_sources.append(self)

        def start(self) -> None:
            if webcam_should_fail:
                self.status = "error"
                raise RuntimeError("No physical webcam")
            self.started = True
            self.status = "running"

        def read(self) -> FramePacket | None:
            time.sleep(0.01)
            return None

        def stop(self) -> None:
            self.stopped = True
            if self.status != "error":
                self.status = "stopped"

    monkeypatch.setattr(server_mod, "YouTubeSource", _MockYouTubeSource)
    monkeypatch.setattr(server_mod, "WebcamSource", _MockWebcamSource)

    with TestClient(app) as client:
        # 503 when hardware pipeline is not initialized
        res_uninit = client.post("/api/source", json={"mode": "webcam"})
        assert res_uninit.status_code == 503

        # Simulate startup with no physical webcam available (capture_worker is None)
        ring_buffer = RingBuffer(max_frames=10)
        pipeline = _FakePipeline()
        app.state.ring_buffer = ring_buffer
        app.state.pipeline = pipeline
        app.state.capture_worker = None
        app.state.source_mode = "webcam"
        app.state.source_title = "Webcam"

        # Validation checks
        assert client.post("/api/source", json={"mode": "rtsp"}).status_code == 422
        assert client.post("/api/source", json={"mode": "youtube", "url": ""}).status_code == 400
        assert (
            client.post("/api/source", json={"mode": "youtube", "url": "https://"}).status_code
            == 400
        )
        assert (
            client.post("/api/source", json={"mode": "youtube", "url": "ftp://x.com/v"}).status_code
            == 400
        )

        # 1) webcam (unavailable at startup) -> youtube
        res_yt1 = client.post(
            "/api/source",
            json={"mode": "youtube", "url": "https://youtube.com/watch?v=first"},
        )
        assert res_yt1.status_code == 200
        assert res_yt1.json() == {
            "status": "ok",
            "mode": "youtube",
            "title": "YT:watch?v=first",
        }
        assert pipeline.reset_calls == 1
        health_yt1 = client.get("/api/health").json()
        assert health_yt1["camera_running"] is True
        assert health_yt1["source_mode"] == "youtube"
        assert health_yt1["source_title"] == "YT:watch?v=first"
        assert health_yt1["source_status"] == "running"

        # Push a frame into ring buffer and verify youtube -> youtube clears it & stops old source
        ring_buffer.push(
            FramePacket(
                camera_id=settings.camera_id,
                frame_id=1,
                timestamp=time.time(),
                frame_bgr=np.zeros((10, 10, 3), dtype=np.uint8),
            )
        )
        res_yt2 = client.post(
            "/api/source",
            json={"mode": "youtube", "url": "https://youtube.com/watch?v=second"},
        )
        assert res_yt2.status_code == 200
        assert res_yt2.json()["title"] == "YT:watch?v=second"
        assert created_sources[0].stopped is True
        assert ring_buffer.get_latest(settings.camera_id) is None
        assert pipeline.reset_calls == 2

        # 2) youtube -> webcam (success)
        res_cam = client.post("/api/source", json={"mode": "webcam"})
        assert res_cam.status_code == 200
        assert res_cam.json() == {"status": "ok", "mode": "webcam", "title": "Webcam"}
        assert created_sources[1].stopped is True
        health_cam = client.get("/api/health").json()
        assert health_cam["camera_running"] is True
        assert health_cam["source_mode"] == "webcam"
        assert health_cam["source_title"] == "Webcam"

        # 3) webcam -> webcam failure when physical camera unavailable
        webcam_should_fail = True
        res_fail = client.post("/api/source", json={"mode": "webcam"})
        assert res_fail.status_code == 400
        assert created_sources[2].stopped is True
        health_fail = client.get("/api/health").json()
        assert health_fail["camera_running"] is False
        assert health_fail["source_status"] == "unavailable"
        assert health_fail["classifier_mode"] == "jev_fallback_local"
        assert health_fail["classifier_warning"] == pipeline.classifier_warning


def test_ring_buffer_get_sequence_since_ts_and_no_duplicates() -> None:
    buf = RingBuffer(max_frames=100)
    # 1) Fresh buffer (< 0.9s span): 6 frames must produce 4 distinct frames (no duplicates)
    for i in range(6):
        frame = np.full((20, 20, 3), i * 30, dtype=np.uint8)
        buf.push(
            FramePacket(camera_id="cam-0", frame_id=i, timestamp=10.0 + i * 0.04, frame_bgr=frame)
        )

    seq_fresh = buf.get_sequence("cam-0")
    assert len(seq_fresh) == 4
    vals_fresh = [int(f[0, 0, 0]) for f in seq_fresh]
    assert len(set(vals_fresh)) == 4
    assert vals_fresh == sorted(vals_fresh)

    # 2) Larger buffer (2.0s span): since_ts eliminates RTT blind gaps and max_window_s caps span
    buf.clear("cam-0")
    for i in range(40):
        frame = np.full((20, 20, 3), i, dtype=np.uint8)
        buf.push(
            FramePacket(camera_id="cam-0", frame_id=i, timestamp=10.0 + i * 0.05, frame_bgr=frame)
        )
    # latest_ts = 11.95; since_ts = 11.0 -> window [11.0 .. 11.95] (frame ids 20 .. 39)
    seq_rtt = buf.get_sequence("cam-0", since_ts=11.0, max_window_s=1.2)
    assert len(seq_rtt) == 4
    vals_rtt = [int(f[0, 0, 0]) for f in seq_rtt]
    assert vals_rtt[0] >= 20
    assert vals_rtt[-1] == 39
    assert len(set(vals_rtt)) == 4

    # Long idle gap (since_ts=5.0) clamps to [11.95 - 1.2 = 10.75 .. 11.95] (frame id >= 15)
    seq_clamped = buf.get_sequence("cam-0", since_ts=5.0, max_window_s=1.2)
    vals_clamped = [int(f[0, 0, 0]) for f in seq_clamped]
    assert vals_clamped[0] >= 15
    assert vals_clamped[-1] == 39
    assert len(set(vals_clamped)) == 4


def test_draw_annotations_letterboxes_vertical_frame_and_transforms_coords() -> None:
    # Vertical 9:16 frame (720w x 1280h) into 1280x720 -> new_w=405, new_h=720, pad_x=437
    vertical = np.full((1280, 720, 3), 240, dtype=np.uint8)
    kps = np.zeros((17, 2), dtype=np.float32)
    confs = np.zeros(17, dtype=np.float32)
    kps[0] = [0.5, 0.5]
    confs[0] = 0.95
    det = PoseDetection(
        bbox_xyxy=np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32),
        confidence=0.95,
        keypoints_xy=kps,
        keypoint_conf=confs,
    )

    out = _draw_annotations(vertical, [(7, det)], active_alert=None, target_size=(1280, 720))
    assert out.shape == (720, 1280, 3)
    # Left & right letterbox bars must stay pure black
    assert np.all(out[360, 10] == 0)
    assert np.all(out[360, 1270] == 0)
    # Center keypoint maps to (437 + round(0.5 * 405), 360) = (639 or 640, 360) in yellow BGR
    assert tuple(int(c) for c in out[360, 639]) == (255, 220, 0) or tuple(
        int(c) for c in out[360, 640]
    ) == (255, 220, 0)
    # Bbox green border sits at letterboxed left edge (~437), not stretched to x=0
    assert tuple(int(c) for c in out[360, 437]) == (0, 220, 120)


@pytest.mark.asyncio
async def test_eof_flush_triggers_single_final_vision_check() -> None:
    buf = RingBuffer(max_frames=10)
    frame = np.zeros((40, 60, 3), dtype=np.uint8)
    pkt = FramePacket(camera_id="cam-0", frame_id=5, timestamp=50.5, frame_bgr=frame)
    buf.push(pkt)

    fake_jev = MagicMock()
    fake_jev.classify = AsyncMock(
        return_value=JevClassification(fall_score=0.0, aggression_score=0.91)
    )
    event_store = MagicMock()
    event_store.create_event = AsyncMock(return_value={"event_type": "AGGRESSION"})
    broadcaster = MagicMock()
    broadcaster.broadcast_json = AsyncMock()
    broadcaster.broadcast = AsyncMock()

    loop = asyncio.get_running_loop()
    pipeline = InferencePipeline(
        ring_buffer=buf,
        pose_engine=MagicMock(),
        temporal_engine=MagicMock(),
        event_store=event_store,
        broadcaster=broadcaster,
        frame_holder=MagicMock(),
        loop=loop,
        camera_id="cam-0",
        jev_classifier=fake_jev,
        source_status_fn=lambda: "eof",
    )
    now = time.time()
    pipeline._last_vision_sample_ts = 50.0
    pipeline._last_person_seen_ts = now
    pipeline._last_multi_person_ts = now
    pipeline._last_person_count = 2

    # First EOF check schedules final visual classification
    pipeline._maybe_flush_eof(pkt, now)
    await asyncio.sleep(0.05)
    assert fake_jev.classify.await_count == 1
    assert event_store.create_event.await_count == 1

    # Second EOF check on same frame is a no-op
    pipeline._maybe_flush_eof(pkt, now + 0.1)
    await asyncio.sleep(0.05)
    assert fake_jev.classify.await_count == 1
