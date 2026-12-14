"""In-process publish/subscribe so worker threads can push to open browser pages (SSE)."""
from __future__ import annotations

import asyncio
import threading
from typing import Any


class EventBus:
    def __init__(self) -> None:
        self._subs: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue, int | None]] = []
        self._lock = threading.Lock()

    def subscribe(self, exam_id: int | None = None) -> asyncio.Queue:
        """Call from async code. exam_id=None receives every exam (administrator page)."""
        q: asyncio.Queue = asyncio.Queue(maxsize=500)
        with self._lock:
            self._subs.append((asyncio.get_running_loop(), q, exam_id))
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        with self._lock:
            self._subs = [s for s in self._subs if s[1] is not q]

    def publish(self, exam_id: int, kind: str, data: Any) -> None:
        """Safe from any thread. A slow or dead page never blocks the agent."""
        msg = {"kind": kind, "exam_id": exam_id, "data": data}
        with self._lock:
            subs = list(self._subs)
        for loop, q, wanted in subs:
            if wanted is not None and wanted != exam_id:
                continue

            def put(q=q, msg=msg):
                try:
                    q.put_nowait(msg)
                except asyncio.QueueFull:
                    pass

            try:
                loop.call_soon_threadsafe(put)
            except RuntimeError:  # loop closed
                pass


bus = EventBus()
