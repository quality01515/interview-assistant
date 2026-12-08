"""
Periodic screenshots for screen mode.

While screen mode is on, the screen is grabbed about once a second, but a new
JPEG is produced only when the picture actually changed. So when the
interviewer finishes a question, the current screen is already in hand — no
capture delay at answer time.

Uses Qt's own screen grab (no extra dependency, works the same on Windows and
macOS). Must live on the Qt main thread (QScreen.grabWindow requirement).

Change detection hashes the full-resolution pixels and ignores a frame whose
hash matches one of the last two frames already sent: a blinking text cursor
flips the screen between two states every half second, which would otherwise
count as a change every tick and never let the picture "settle".
"""
from __future__ import annotations

import hashlib
import time
from collections import deque
from typing import Optional

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QObject, Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication, QImage

# Longest image edge sent to the AI. Claude reads images up to about this size
# without shrinking them again, and code text at 1920 px wide stays legible at
# 1568 px. Bigger images cost more tokens and time for no gain.
MAX_EDGE = 1568
JPEG_QUALITY = 80


def list_screens() -> list[str]:
    """Human-readable names for the screen picker ("1: DELL U2720Q 2560x1440")."""
    out = []
    for i, s in enumerate(QGuiApplication.screens()):
        g = s.geometry()
        ratio = s.devicePixelRatio() or 1.0
        out.append(f"{i + 1}: {s.name()} ({int(g.width() * ratio)}x{int(g.height() * ratio)})")
    return out


def encode_jpeg(img: QImage, max_edge: int = MAX_EDGE, quality: int = JPEG_QUALITY) -> bytes:
    if max(img.width(), img.height()) > max_edge:
        img = img.scaled(max_edge, max_edge, Qt.AspectRatioMode.KeepAspectRatio,
                         Qt.TransformationMode.SmoothTransformation)
    ba = QByteArray()
    buf = QBuffer(ba)
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    img.save(buf, "JPEG", quality)
    buf.close()
    return bytes(ba.data())


class ScreenGrabber(QObject):
    """Emits `frame(jpeg_bytes, wall_clock_ts)` whenever the chosen screen changes."""

    frame = Signal(bytes, float)
    error = Signal(str)

    def __init__(self, screen_index: int = 0, interval_ms: int = 1000, parent=None):
        super().__init__(parent)
        self.screen_index = int(screen_index or 0)
        self._base_interval = int(interval_ms)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._tick)
        # Two entries = the two states of a blinking caret. Keeping more would
        # also swallow genuine reverts (type a character, delete it again).
        self._recent: deque[bytes] = deque(maxlen=2)
        self._running = False
        self._error_reported = False

    @property
    def running(self) -> bool:
        return self._running

    def start(self) -> None:
        self._running = True
        self._recent.clear()
        self._error_reported = False
        self._timer.start(0)          # first picture right away

    def stop(self) -> None:
        self._running = False
        self._timer.stop()

    def _screen(self):
        screens = QGuiApplication.screens()
        if 0 <= self.screen_index < len(screens):
            return screens[self.screen_index]
        return QGuiApplication.primaryScreen()

    def _tick(self) -> None:
        if not self._running:
            return
        t0 = time.perf_counter()
        try:
            self._grab_once()
        except Exception as e:
            if not self._error_reported:
                self._error_reported = True
                self.error.emit(f"Screen capture failed: {e}")
        # On a slow machine (an emulated VM), grabbing + hashing + encoding can
        # take a few hundred ms. Back off so capture never takes more than
        # about a third of the time — the tray / UI must stay responsive.
        spent_ms = int((time.perf_counter() - t0) * 1000)
        if self._running:
            self._timer.start(max(self._base_interval, 3 * spent_ms))

    def _grab_once(self) -> None:
        screen = self._screen()
        if screen is None:
            raise RuntimeError("no screen found")
        pix = screen.grabWindow(0)
        if pix.isNull():
            raise RuntimeError("the screen grab returned nothing")
        img = pix.toImage().convertToFormat(QImage.Format.Format_RGB32)
        digest = hashlib.blake2b(bytes(img.constBits()), digest_size=16).digest()
        if digest in self._recent:
            return
        self._recent.append(digest)
        self.frame.emit(encode_jpeg(img), time.time())
