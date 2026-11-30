"""SQLite event persistence (metadata and timestamps only, no image files)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import aiosqlite
from pydantic import BaseModel

EventType = Literal["FALL", "AGGRESSION"]
EventStatus = Literal["pending", "confirmed", "false_positive"]


class EventRecord(BaseModel):
    """Serialized event returned by REST and WebSocket endpoints."""

    id: str
    camera_id: str
    event_type: EventType
    timestamp: float
    confidence: float
    status: EventStatus


class EventStore:
    """Async SQLite repository for detected fall and aggression events."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._conn: aiosqlite.Connection | None = None

    async def init(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(self.db_path)
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS events (
                id TEXT PRIMARY KEY,
                camera_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                timestamp REAL NOT NULL,
                confidence REAL NOT NULL,
                screenshot_path TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'pending'
            )
            """
        )
        await self._conn.commit()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def create_event(
        self,
        event_id: str,
        camera_id: str,
        event_type: EventType,
        timestamp: float,
        confidence: float,
    ) -> EventRecord:
        assert self._conn is not None, "EventStore not initialized"
        await self._conn.execute(
            """
            INSERT INTO events (
                id, camera_id, event_type, timestamp, confidence, screenshot_path, status
            )
            VALUES (?, ?, ?, ?, ?, '', 'pending')
            """,
            (event_id, camera_id, event_type, timestamp, confidence),
        )
        await self._conn.commit()
        return EventRecord(
            id=event_id,
            camera_id=camera_id,
            event_type=event_type,
            timestamp=timestamp,
            confidence=confidence,
            status="pending",
        )

    async def list_events(self, limit: int = 50) -> list[EventRecord]:
        assert self._conn is not None, "EventStore not initialized"
        cursor = await self._conn.execute(
            "SELECT * FROM events ORDER BY timestamp DESC LIMIT ?",
            (limit,),
        )
        rows = await cursor.fetchall()
        return [
            EventRecord(
                id=row["id"],
                camera_id=row["camera_id"],
                event_type=row["event_type"],
                timestamp=row["timestamp"],
                confidence=row["confidence"],
                status=row["status"],
            )
            for row in rows
        ]

    async def update_status(self, event_id: str, status: EventStatus) -> EventRecord | None:
        assert self._conn is not None, "EventStore not initialized"
        await self._conn.execute(
            "UPDATE events SET status = ? WHERE id = ?",
            (status, event_id),
        )
        await self._conn.commit()
        cursor = await self._conn.execute("SELECT * FROM events WHERE id = ?", (event_id,))
        row = await cursor.fetchone()
        if row is None:
            return None
        return EventRecord(
            id=row["id"],
            camera_id=row["camera_id"],
            event_type=row["event_type"],
            timestamp=row["timestamp"],
            confidence=row["confidence"],
            status=row["status"],
        )
