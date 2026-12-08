"""
NetworkAudioSource — receives mic + WASAPI-loopback audio over a WebSocket
from the AetherStack sender running on a different machine.

Wire format (binary WebSocket frames):
  byte 0       : speaker tag — 0x01 = candidate (mic), 0x02 = interviewer (loopback)
  bytes 1..end : 16 kHz mono int16 PCM

This gives helper-laptop mode the same advantages as same-laptop mode:
- Two cleanly-separated streams
- Per-stream speaker is KNOWN (no diarization, no embedding, no swap needed)
- No echo from acoustic capture
"""
from __future__ import annotations

import asyncio
import threading
import time
from typing import Callable, Optional

from audio.source import AudioChunk, AudioSource
from config import Config


_TAG_CANDIDATE = 0x01
_TAG_INTERVIEWER = 0x02
# Screen mode — see sender/sender_streamer.py for the format.
_TAG_SCREEN_MODE = 0x03
_TAG_SCREEN_FRAME = 0x04


class NetworkAudioSource(AudioSource):
    """Connects to `ws://host:port` and pushes received chunks into source.queue.

    Screen-mode messages from the sender are handed to `on_screen_mode(bool)`
    and `on_screen_frame(jpeg, ts)` (called on the network thread)."""

    def __init__(self, cfg: Config, host: str, port: int):
        super().__init__()
        self.cfg = cfg
        self.host = host
        self.port = port
        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._stop_evt = threading.Event()
        self._ws = None
        self.on_screen_mode: Callable[[bool], None] = lambda _on: None
        self.on_screen_frame: Callable[[bytes, float], None] = lambda _jpeg, _ts: None
        # Called when the connection drops: the sender can't be reading the
        # screen for us while we're not connected.
        self.on_disconnect: Callable[[], None] = lambda: None

    def request_screen_mode(self, on: bool) -> bool:
        """Ask the sender to turn screen mode on/off. False if not connected."""
        ws, loop = self._ws, self._loop
        if ws is None or loop is None:
            return False
        try:
            asyncio.run_coroutine_threadsafe(
                ws.send(bytes([_TAG_SCREEN_MODE, 1 if on else 0])), loop)
            return True
        except Exception:
            return False

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        self._stop_evt.set()
        loop = self._loop
        if loop is not None:
            try:
                loop.call_soon_threadsafe(loop.stop)
            except Exception:
                pass

    # ── async machinery ────────────────────────────────────────────────────
    def _run_loop(self) -> None:
        try:
            asyncio.run(self._connect_and_pump())
        except Exception:
            pass

    async def _connect_and_pump(self) -> None:
        self._loop = asyncio.get_event_loop()
        import websockets  # type: ignore
        url = f"ws://{self.host}:{self.port}"
        # Auto-reconnect loop — try forever (or until stop). 2 s backoff.
        while not self._stop_evt.is_set():
            try:
                async with websockets.connect(
                    url, max_size=None, ping_interval=20, ping_timeout=15,
                ) as ws:
                    self._ws = ws
                    try:
                        await self._pump(ws)
                    finally:
                        self._ws = None
                        self.on_disconnect()
            except Exception:
                if self._stop_evt.is_set():
                    return
                await asyncio.sleep(2.0)

    async def _pump(self, ws) -> None:
        while not self._stop_evt.is_set():
            try:
                msg = await asyncio.wait_for(ws.recv(), timeout=1.0)
            except asyncio.TimeoutError:
                continue
            except Exception:
                return
            if not isinstance(msg, (bytes, bytearray)) or len(msg) < 2:
                continue
            tag = msg[0]
            if tag == _TAG_SCREEN_MODE:
                self._safe(self.on_screen_mode, bool(msg[1]))
                continue
            if tag == _TAG_SCREEN_FRAME:
                self._safe(self.on_screen_frame, bytes(msg[1:]), time.time())
                continue
            pcm = bytes(msg[1:])
            if tag == _TAG_CANDIDATE:
                speaker = "candidate"
            elif tag == _TAG_INTERVIEWER:
                speaker = "interviewer"
            else:
                continue
            try:
                self.queue.put_nowait(
                    AudioChunk(pcm=pcm, speaker=speaker, ts=time.time())
                )
            except Exception:
                pass  # queue full — drop

    @staticmethod
    def _safe(fn, *args) -> None:
        try:
            fn(*args)
        except Exception:
            pass
