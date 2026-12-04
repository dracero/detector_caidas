"""Unit tests for TypeSafe JevClassifier, storyboard building, and fallback orchestration."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import httpx
import numpy as np
import pytest

from app.config import Settings
from app.jev_classifier import JevClassification, JevClassifier, build_storyboard
from app.server import InferencePipeline


@pytest.mark.asyncio
async def test_jev_classifier_enforces_person_count_and_parses_scores() -> None:
    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["TypeSafe-Danger-Zone-Images"] == "true"
        body = json.loads(request.content.decode())
        seen_payloads.append(body)
        return httpx.Response(
            200,
            json={
                "model": "jev-1.14.0",
                "answers": {
                    "fall": {"type": "noul", "noul": 0.85},
                    "aggression": {"type": "noul", "noul": 0.90},
                },
            },
        )

    classifier = JevClassifier(api_key="test-key")
    classifier._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # 0 people without fallback -> skips API call
    assert await classifier.classify(frame, person_count=0) is None
    assert len(seen_payloads) == 0

    # 0 people with recently-seen fallback -> checks fall only
    res0 = await classifier.classify(frame, person_count=0, allow_fall_without_pose=True)
    assert res0 is not None
    assert res0.fall_score == pytest.approx(0.85)
    assert res0.aggression_score == 0.0
    assert "aggression" not in seen_payloads[-1]["questions"]

    # 1 person -> does not ask aggression question and forces aggression_score = 0.0
    res1 = await classifier.classify(frame, person_count=1)
    assert res1 is not None
    assert res1.fall_score == pytest.approx(0.85)
    assert res1.aggression_score == 0.0
    assert "aggression" not in seen_payloads[-1]["questions"]

    # 2 people -> asks both fall and aggression
    res2 = await classifier.classify(frame, person_count=2)
    assert res2 is not None
    assert res2.fall_score == pytest.approx(0.85)
    assert res2.aggression_score == pytest.approx(0.90)
    assert "aggression" in seen_payloads[-1]["questions"]

    # Brief occlusion to 1 person while 2+ were recently seen -> still checks aggression
    res_occ = await classifier.classify(frame, person_count=1, allow_aggression_occlusion=True)
    assert res_occ is not None
    assert res_occ.aggression_score == pytest.approx(0.90)
    assert "aggression" in seen_payloads[-1]["questions"]
    agg_prompt = seen_payloads[-1]["questions"]["aggression"]["instructions"]
    assert "ACTUAL physical fight" in agg_prompt
    assert "one-sided physical abuse" in agg_prompt
    assert "shoving" in agg_prompt
    assert "standing in a crowd" in agg_prompt
    assert "walking close together" in agg_prompt
    assert "gesturing normally" in agg_prompt
    assert "gentle hug" in agg_prompt
    assert classifier.auth_failed is False
    assert classifier.last_error is None

    await classifier.close()


@pytest.mark.asyncio
async def test_jev_classifier_401_403_short_circuit_and_error_clearing() -> None:
    calls_401 = 0

    def handler_401(_request: httpx.Request) -> httpx.Response:
        nonlocal calls_401
        calls_401 += 1
        return httpx.Response(401, json={"detail": "unauthorized"})

    clf = JevClassifier(api_key="bad-key")
    clf._client = httpx.AsyncClient(transport=httpx.MockTransport(handler_401))
    frame = np.zeros((360, 640, 3), dtype=np.uint8)

    assert await clf.classify(frame, person_count=2) is None
    assert clf.auth_failed is True
    assert clf.last_error is not None and "401" in clf.last_error
    assert calls_401 == 1

    # Subsequent calls short-circuit without hitting HTTP again
    assert await clf.classify(frame, person_count=2) is None
    assert calls_401 == 1
    await clf.close()

    # Transient 500 records last_error without setting auth_failed, and clears on 200
    status_seq = iter([500, 200])

    def handler_transient(_request: httpx.Request) -> httpx.Response:
        code = next(status_seq)
        if code == 500:
            return httpx.Response(500, text="server error")
        return httpx.Response(
            200,
            json={"answers": {"fall": {"noul": 0.1}, "aggression": {"noul": 0.2}}},
        )

    clf_ok = JevClassifier(api_key="good-key")
    clf_ok._client = httpx.AsyncClient(transport=httpx.MockTransport(handler_transient))
    assert await clf_ok.classify(frame, person_count=2) is None
    assert clf_ok.auth_failed is False
    assert clf_ok.last_error is not None

    res = await clf_ok.classify(frame, person_count=2)
    assert res is not None
    assert clf_ok.last_error is None
    await clf_ok.close()


def test_storyboard_letterboxes_vertical_and_crops_small_roi() -> None:
    # 1) Vertical 9:16 frame must be letterboxed (black bars on sides of each 640x360 tile)
    vertical = np.full((1280, 720, 3), 200, dtype=np.uint8)
    grid_v = build_storyboard([vertical])
    assert grid_v.shape == (720, 1280, 3)
    # Left bar of tile T1 (x=10, y=180) and right bar (x=630, y=180) must be black
    assert np.all(grid_v[180, 10] == 0)
    assert np.all(grid_v[180, 630] == 0)
    # Center of tile T1 (x=320, y=180) must retain bright image content
    assert int(grid_v[180, 320, 0]) >= 190

    # 2) Wide frame with small focus_boxes (<40% area) zooms in on ROI
    wide = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Place red square occupying 10% x 20% = 2% of frame at center
    wide[288:432, 576:704] = (0, 0, 255)
    grid_full = build_storyboard([wide], focus_boxes=None)
    grid_roi = build_storyboard([wide], focus_boxes=[(0.45, 0.40, 0.55, 0.60)])
    assert grid_roi.shape == (720, 1280, 3)
    # Count red pixels inside T1 tile (top-left 640x360)
    red_full = int(np.sum(grid_full[:360, :640, 2] > 200))
    red_roi = int(np.sum(grid_roi[:360, :640, 2] > 200))
    assert red_roi > red_full * 2


def test_default_aggression_threshold_is_raised() -> None:
    assert Settings(typesafe_api_key="").jev_aggression_threshold == pytest.approx(0.72)


def _make_pipeline(
    jev_classifier=None,
    local_classifier=None,
    local_classifier_factory=None,
):
    event_store = MagicMock()
    event_store.create_event = AsyncMock(return_value={"event_type": "AGGRESSION"})
    broadcaster = MagicMock()
    broadcaster.broadcast_json = AsyncMock()
    broadcaster.broadcast = AsyncMock()
    temporal_engine = MagicMock()

    pipeline = InferencePipeline(
        ring_buffer=MagicMock(),
        pose_engine=MagicMock(),
        temporal_engine=temporal_engine,
        event_store=event_store,
        broadcaster=broadcaster,
        frame_holder=MagicMock(),
        loop=MagicMock(),
        camera_id="cam-0",
        jev_classifier=jev_classifier,
        local_classifier=local_classifier,
        local_classifier_factory=local_classifier_factory,
    )
    return pipeline, event_store, broadcaster, temporal_engine


@pytest.mark.asyncio
async def test_jev_aggression_requires_consecutive_streak_and_resets() -> None:
    scores = iter(
        [
            JevClassification(fall_score=0.0, aggression_score=0.78),  # streak -> 1 (no event)
            JevClassification(fall_score=0.0, aggression_score=0.50),  # below 0.72 -> reset to 0
            JevClassification(fall_score=0.0, aggression_score=0.80),  # streak -> 1 (no event)
            JevClassification(fall_score=0.0, aggression_score=0.82),  # streak -> 2 (emit!)
        ]
    )

    fake_jev = MagicMock()
    fake_jev.classify = AsyncMock(side_effect=lambda *args, **kwargs: next(scores))

    pipeline, event_store, _broadcaster, temporal_engine = _make_pipeline(jev_classifier=fake_jev)
    frame = np.zeros((10, 10, 3), dtype=np.uint8)

    # 1. Single medium spike -> streak=1, no event
    await pipeline._classify_with_jev([frame], "cam-0", 1, 100.0, person_count=2)
    assert pipeline._jev_aggression_streak == 1
    assert event_store.create_event.await_count == 0

    # 2. Below threshold -> streak resets to 0
    await pipeline._classify_with_jev([frame], "cam-0", 2, 101.0, person_count=2)
    assert pipeline._jev_aggression_streak == 0
    assert event_store.create_event.await_count == 0

    # 3. Single medium spike again -> streak=1, still no event
    await pipeline._classify_with_jev([frame], "cam-0", 3, 102.0, person_count=2)
    assert pipeline._jev_aggression_streak == 1
    assert event_store.create_event.await_count == 0

    # 4. Consecutive medium spike -> streak=2, emits AGGRESSION
    await pipeline._classify_with_jev([frame], "cam-0", 4, 103.0, person_count=2)
    assert pipeline._jev_aggression_streak == 2
    assert event_store.create_event.await_count == 1
    assert event_store.create_event.await_args.kwargs["event_type"] == "AGGRESSION"

    # 5. reset_state() clears the streak, cooldowns, timers, and bumps generation
    gen_before = pipeline._source_generation
    pipeline.reset_state()
    assert pipeline._jev_aggression_streak == 0
    assert pipeline._last_jev_event_ts == {}
    assert pipeline._last_jev_ts == 0.0
    assert pipeline._source_generation == gen_before + 1
    temporal_engine.reset_camera.assert_called_once_with("cam-0")


@pytest.mark.asyncio
async def test_jev_high_conf_aggression_triggers_immediately() -> None:
    fake_jev = MagicMock()
    fake_jev.classify = AsyncMock(
        return_value=JevClassification(fall_score=0.05, aggression_score=0.90)
    )
    pipeline, event_store, _broadcaster, _temporal = _make_pipeline(jev_classifier=fake_jev)
    frame = np.zeros((10, 10, 3), dtype=np.uint8)

    # Solo person without occlusion grace still must not trigger
    await pipeline._classify_with_jev([frame], "cam-0", 1, 100.0, person_count=1)
    assert event_store.create_event.await_count == 0

    # High-confidence single window (>= 0.85) with 2 persons triggers immediately
    await pipeline._classify_with_jev([frame], "cam-0", 2, 101.0, person_count=2)
    assert pipeline._jev_aggression_streak == 1
    assert event_store.create_event.await_count == 1
    assert event_store.create_event.await_args.kwargs["event_type"] == "AGGRESSION"


@pytest.mark.asyncio
async def test_jev_medium_aggression_with_kinematic_corroboration_triggers_immediately() -> None:
    fake_jev = MagicMock()
    fake_jev.classify = AsyncMock(
        return_value=JevClassification(fall_score=0.0, aggression_score=0.76)
    )
    pipeline, event_store, _broadcaster, _temporal = _make_pipeline(jev_classifier=fake_jev)
    frame = np.zeros((10, 10, 3), dtype=np.uint8)

    # Recent TemporalEventEngine aggression corroborates medium visual score
    pipeline._last_kinematic_aggression_ts = 99.2
    await pipeline._classify_with_jev([frame], "cam-0", 1, 100.0, person_count=2)
    assert event_store.create_event.await_count == 1
    assert event_store.create_event.await_args.kwargs["event_type"] == "AGGRESSION"


@pytest.mark.asyncio
async def test_jev_401_falls_back_to_local_gpu_and_emits_warning() -> None:
    jev_calls = 0

    def handler_401(_request: httpx.Request) -> httpx.Response:
        nonlocal jev_calls
        jev_calls += 1
        return httpx.Response(401, json={"detail": "bad api key"})

    real_jev = JevClassifier(api_key="invalid-key")
    real_jev._client = httpx.AsyncClient(transport=httpx.MockTransport(handler_401))

    fake_local = MagicMock()
    fake_local.is_available = True
    fake_local.model_label = "local-gpu:test-vlm"
    fake_local.classify = AsyncMock(
        return_value=JevClassification(fall_score=0.02, aggression_score=0.92)
    )
    factory_calls = 0

    def local_factory():
        nonlocal factory_calls
        factory_calls += 1
        return fake_local

    pipeline, event_store, broadcaster, _temporal = _make_pipeline(
        jev_classifier=real_jev,
        local_classifier_factory=local_factory,
    )
    frame = np.zeros((360, 640, 3), dtype=np.uint8)

    # 1st call: Jev hits 401 -> lazily loads local GPU -> immediately classifies same frames!
    await pipeline._classify_with_jev([frame], "cam-0", 1, 100.0, person_count=2)
    assert jev_calls == 1
    assert factory_calls == 1
    assert real_jev.auth_failed is True
    assert pipeline.classifier_mode == "jev_fallback_local"
    assert pipeline.classifier_warning is not None
    assert "401" in pipeline.classifier_warning
    assert "local-gpu:test-vlm" in pipeline.classifier_warning
    assert fake_local.classify.await_count == 1
    assert event_store.create_event.await_count == 1
    assert event_store.create_event.await_args.kwargs["event_type"] == "AGGRESSION"

    # Telemetry broadcast includes classifier_mode and classifier_warning
    last_telemetry = broadcaster.broadcast_json.await_args.args[0]
    assert last_telemetry["kind"] == "telemetry"
    assert last_telemetry["classifier_mode"] == "jev_fallback_local"
    assert last_telemetry["classifier_warning"] == pipeline.classifier_warning

    # 2nd call goes straight to local GPU without calling Jev again
    await pipeline._classify_with_jev([frame], "cam-0", 2, 105.0, person_count=2)
    assert jev_calls == 1
    assert factory_calls == 1
    assert fake_local.classify.await_count == 2

    await real_jev.close()


@pytest.mark.asyncio
async def test_jev_401_falls_back_to_kinematic_when_local_unavailable() -> None:
    def handler_401(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"detail": "bad api key"})

    real_jev = JevClassifier(api_key="invalid-key")
    real_jev._client = httpx.AsyncClient(transport=httpx.MockTransport(handler_401))

    pipeline, _event_store, broadcaster, _temporal = _make_pipeline(
        jev_classifier=real_jev,
        local_classifier_factory=lambda: None,
    )
    frame = np.zeros((360, 640, 3), dtype=np.uint8)

    assert pipeline._is_kinematic_fallback() is False
    await pipeline._classify_with_jev([frame], "cam-0", 1, 100.0, person_count=2)

    assert pipeline.classifier_mode == "jev_fallback_kinematic"
    assert pipeline.classifier_warning is not None and "401" in pipeline.classifier_warning
    assert pipeline._is_kinematic_fallback() is True
    assert broadcaster.broadcast_json.await_count >= 1
    await real_jev.close()


@pytest.mark.asyncio
async def test_stale_inflight_result_dropped_after_reset_state() -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_classify(*_args, **_kwargs) -> JevClassification:
        started.set()
        await release.wait()
        return JevClassification(fall_score=0.95, aggression_score=0.95)

    fake_jev = MagicMock()
    fake_jev.classify = AsyncMock(side_effect=slow_classify)
    pipeline, event_store, broadcaster, _temporal = _make_pipeline(jev_classifier=fake_jev)
    frame = np.zeros((10, 10, 3), dtype=np.uint8)

    gen = pipeline._source_generation
    task = asyncio.create_task(
        pipeline._classify_with_jev(
            [frame],
            "cam-0",
            1,
            100.0,
            person_count=2,
            source_generation=gen,
        )
    )
    await started.wait()
    pipeline.reset_state()
    release.set()
    await task

    assert event_store.create_event.await_count == 0
    assert broadcaster.broadcast_json.await_count == 0
    assert pipeline._jev_aggression_streak == 0


@pytest.mark.asyncio
async def test_transient_jev_fallback_recovers_on_reset_state() -> None:
    """Transient Jev errors fall back to kinematic but recover to Jev on reset_state()."""
    def handler_500(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="temporary outage")

    real_jev = JevClassifier(api_key="valid-key")
    real_jev._client = httpx.AsyncClient(transport=httpx.MockTransport(handler_500))

    pipeline, _event_store, _broadcaster, _temporal = _make_pipeline(
        jev_classifier=real_jev,
        local_classifier_factory=lambda: None,
    )
    frame = np.zeros((360, 640, 3), dtype=np.uint8)

    for i in range(3):
        await pipeline._classify_with_jev([frame], "cam-0", i + 1, 100.0 + i, person_count=2)

    assert real_jev.auth_failed is False
    assert pipeline.classifier_mode == "jev_fallback_kinematic"
    assert pipeline._is_kinematic_fallback() is True

    pipeline.reset_state()
    assert pipeline.classifier_mode == "jev"
    assert pipeline.classifier_warning is None
    assert pipeline._jev_consecutive_errors == 0
    assert pipeline._is_kinematic_fallback() is False
    await real_jev.close()
