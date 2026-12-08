"""
Screen mode state on the assistant side, plus the speed trick that keeps
screen-aware answers about as fast as voice-only ones.

Where the time goes with a screenshot: the AI has to read ~1,800 extra image
tokens before it can say its first word. We do that reading AHEAD of time:
once a new screenshot has stopped changing for a moment, a zero-output
"pre-warm" request sends it to the AI, which caches what it read (prompt
caching). When the interviewer's question then comes in, the answer request
starts with the same resume + screenshot prefix, hits that cache, and only the
new transcript text has to be read.

The cache lives ~5 minutes, so a screen that stays unchanged longer than that
is re-warmed shortly before it expires. Every pre-warm costs a little (about
one cent with Claude); they only happen while screen mode is on and only after
the picture settles, not on every keystroke.
"""
from __future__ import annotations

import threading
import time
from typing import Callable, Optional

# Spoken-answer guidance that goes with every screenshot. Kept out of the
# cached prefix (it follows the image), so editing it never breaks the cache.
SCREEN_NOTE = (
    "SCREEN: The candidate is sharing their screen in this interview, and the image "
    "above is what is on it right now (the interviewer sees the same screen). If the "
    "interviewer's latest question refers to something on screen — the code, a line "
    "number, a function, an error message, a test, a diagram — answer from what you "
    "can see. Read the code carefully; use the line numbers shown in the editor's "
    "margin when the question names a line. Speak as the person who wrote it "
    "(\"on line 30 I'm looping over…\"), never mention a screenshot or an image, and "
    "keep the normal spoken style: describe code in words instead of reading it out "
    "symbol by symbol. If something needed is cut off or unreadable, say what you can "
    "see and keep it brief. If the question has nothing to do with the screen, ignore "
    "the image."
)

PREWARM_AFTER_SEC = 1.5      # picture must stay unchanged this long before pre-reading it
REWARM_AFTER_SEC = 240.0     # re-read an unchanged picture before the ~5 min cache expires


class ScreenContext:
    """
    Thread-safe holder for "is screen mode on" and the latest screenshot.

    `prewarm(jpeg)` is called on a worker thread to pre-read a settled picture;
    `on_change()` fires (from any thread) whenever something the UI shows
    changed — state, a new picture, or a finished pre-warm.
    """

    def __init__(self, prewarm: Callable[[bytes], None], on_change: Callable[[], None]):
        self._prewarm_fn = prewarm
        self._on_change = on_change
        self._lock = threading.Lock()
        self.enabled = False
        self._jpeg: Optional[bytes] = None
        self._frame_ts = 0.0
        self._frame_id = 0
        self._warm_id = 0               # frame id of the last finished pre-warm
        self._last_read = 0.0           # last pre-warm or answer that read the picture
        self._timer: Optional[threading.Timer] = None
        self._warming = False
        self._closed = threading.Event()
        threading.Thread(target=self._rewarm_loop, daemon=True, name="screen-rewarm").start()

    # ── state changes (any thread) ───────────────────────────────────────
    def set_enabled(self, on: bool) -> None:
        with self._lock:
            if self.enabled == bool(on):
                return
            self.enabled = bool(on)
            if not on:
                # Forget the picture: answers after "off" must not use it.
                self._jpeg = None
                self._frame_ts = 0.0
                self._cancel_timer()
        self._notify()

    def set_frame(self, jpeg: bytes, ts: float) -> None:
        with self._lock:
            if not self.enabled or not jpeg:
                return
            self._jpeg = jpeg
            self._frame_ts = ts
            self._frame_id += 1
            self._cancel_timer()
            self._timer = threading.Timer(PREWARM_AFTER_SEC, self._on_settled)
            self._timer.daemon = True
            self._timer.start()
        self._notify()

    def note_read(self) -> None:
        """An answer just sent the current picture — that refreshes the cache too."""
        with self._lock:
            self._last_read = time.time()

    def close(self) -> None:
        self._closed.set()
        with self._lock:
            self._cancel_timer()

    # ── reads ────────────────────────────────────────────────────────────
    def current(self) -> Optional[bytes]:
        """The picture to send with an answer, or None (off / nothing yet)."""
        with self._lock:
            return self._jpeg if self.enabled else None

    def status(self) -> tuple[bool, float, bool]:
        """(enabled, time of the latest picture or 0, latest picture pre-read)."""
        with self._lock:
            ready = self._jpeg is not None and self._warm_id == self._frame_id
            return self.enabled, self._frame_ts, ready

    # ── internals ────────────────────────────────────────────────────────
    def _cancel_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _notify(self) -> None:
        try:
            self._on_change()
        except Exception:
            pass

    def _on_settled(self) -> None:
        with self._lock:
            self._timer = None     # fired — no pre-warm pending any more
        self._prewarm_current()

    def _prewarm_current(self) -> None:
        with self._lock:
            if self._warming or not self.enabled or self._jpeg is None:
                return
            jpeg, frame_id = self._jpeg, self._frame_id
            self._warming = True
        try:
            self._prewarm_fn(jpeg)
            ok = True
        except Exception:
            ok = False       # not fatal: the answer just pays the reading time itself
        finally:
            with self._lock:
                self._warming = False
        with self._lock:
            if ok:
                self._warm_id = frame_id
                self._last_read = time.time()
            newer = self.enabled and self._frame_id != frame_id and self._timer is None
        self._notify()
        if newer:
            # A newer picture settled while we were busy — read that one too.
            self._prewarm_current()

    def _rewarm_loop(self) -> None:
        while not self._closed.wait(20.0):
            with self._lock:
                due = (self.enabled and self._jpeg is not None
                       and self._warm_id == self._frame_id
                       and time.time() - self._last_read > REWARM_AFTER_SEC)
            if due:
                self._prewarm_current()
