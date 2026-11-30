"""Integration tests for SQLite EventStore, RingBuffer, and FastAPI."""

from __future__ import annotations

import asyncio
import time

import numpy as np
from fastapi.testclient import TestClient

from app.capture import FramePacket, RingBuffer
from app.config import settings
from app.server import create_app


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
        assert res_health.json()["status"] == "ok"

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
