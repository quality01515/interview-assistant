"""
System-wide hotkeys (Windows only).

Used for screen mode: Ctrl+Shift+Q / Ctrl+Shift+A must work while the user is
typing in their editor or the meeting app, i.e. while OUR window does not have
focus, so Qt's in-window QShortcut is not enough.

RegisterHotKey claims the key combination for the whole desktop: while we hold
it, the focused app never receives it. That matters because some combinations
mean something elsewhere (Ctrl+Shift+W closes the whole Chrome / VS Code
window). If another program already owns a combination, registration fails and
we report it instead of silently not working.

Callbacks run on the hotkey thread — marshal onto the Qt main thread (emit a
Signal) before touching any UI.
"""
from __future__ import annotations

import sys
import threading
from typing import Callable, Optional

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000      # holding the keys down fires once, not repeatedly
WM_HOTKEY = 0x0312
WM_QUIT = 0x0012

SUPPORTED = sys.platform == "win32"


def parse_hotkey(text: str) -> Optional[tuple[int, int]]:
    """
    "Ctrl+Shift+Q" -> (modifiers, virtual-key code), or None if it can't be
    used. Supports Ctrl / Shift / Alt / Win plus one letter, digit or F1-F24,
    and requires at least one modifier (a bare letter would swallow typing).
    """
    parts = [p.strip().lower() for p in (text or "").split("+") if p.strip()]
    mods = 0
    key: Optional[int] = None
    for p in parts:
        if p in ("ctrl", "control"):
            mods |= MOD_CONTROL
        elif p == "shift":
            mods |= MOD_SHIFT
        elif p == "alt":
            mods |= MOD_ALT
        elif p in ("win", "meta", "super"):
            mods |= MOD_WIN
        elif key is None and len(p) == 1 and p.isascii() and p.isalnum():
            key = ord(p.upper())
        elif key is None and p.startswith("f") and p[1:].isdigit() and 1 <= int(p[1:]) <= 24:
            key = 0x70 + int(p[1:]) - 1
        else:
            return None
    if key is None or mods == 0:
        return None
    return mods, key


def normalize_hotkey(text: str) -> Optional[str]:
    """Canonical display form ("ctrl+shift+q" -> "Ctrl+Shift+Q"), or None."""
    parsed = parse_hotkey(text)
    if parsed is None:
        return None
    mods, key = parsed
    names = []
    if mods & MOD_CONTROL:
        names.append("Ctrl")
    if mods & MOD_SHIFT:
        names.append("Shift")
    if mods & MOD_ALT:
        names.append("Alt")
    if mods & MOD_WIN:
        names.append("Win")
    names.append(f"F{key - 0x70 + 1}" if key >= 0x70 else chr(key))
    return "+".join(names)


class GlobalHotkeys:
    """
    Registers a set of hotkeys on a private thread with its own Windows
    message loop. `start()` returns {name: error} for any that could not be
    registered (empty dict = all good). On other platforms every binding is
    reported as unsupported and nothing is registered.
    """

    def __init__(self):
        self._thread: Optional[threading.Thread] = None
        self._thread_id: Optional[int] = None

    def start(self, bindings: dict[str, tuple[str, Callable[[], None]]]) -> dict[str, str]:
        """bindings: {name: ("Ctrl+Shift+Q", callback)}"""
        self.stop()
        errors: dict[str, str] = {}
        if not SUPPORTED:
            return {name: "system-wide hotkeys are only available on Windows" for name in bindings}

        specs: dict[str, tuple[int, int, Callable[[], None], str]] = {}
        for name, (text, cb) in bindings.items():
            parsed = parse_hotkey(text)
            if parsed is None:
                errors[name] = f"'{text}' is not a valid key combination"
                continue
            specs[name] = (parsed[0], parsed[1], cb, text)

        ready = threading.Event()
        self._thread = threading.Thread(
            target=self._run, args=(specs, errors, ready), daemon=True,
            name="global-hotkeys",
        )
        self._thread.start()
        ready.wait(timeout=3.0)
        return errors

    def stop(self) -> None:
        t, tid = self._thread, self._thread_id
        self._thread = None
        self._thread_id = None
        if t is None or tid is None:
            return
        try:
            import ctypes
            ctypes.windll.user32.PostThreadMessageW(tid, WM_QUIT, 0, 0)
        except Exception:
            pass
        t.join(timeout=2.0)

    def _run(self, specs, errors: dict[str, str], ready: threading.Event) -> None:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        user32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
        user32.RegisterHotKey.restype = wintypes.BOOL
        user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
        user32.GetMessageW.restype = ctypes.c_int

        self._thread_id = kernel32.GetCurrentThreadId()
        # Make sure this thread has a message queue before anyone posts WM_QUIT.
        msg = wintypes.MSG()
        user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)

        callbacks: dict[int, Callable[[], None]] = {}
        for i, (name, (mods, vk, cb, text)) in enumerate(specs.items(), start=1):
            if user32.RegisterHotKey(None, i, mods | MOD_NOREPEAT, vk):
                callbacks[i] = cb
            else:
                errors[name] = f"{text} is already used by another program"
        ready.set()

        try:
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == WM_HOTKEY:
                    cb = callbacks.get(int(msg.wParam))
                    if cb is not None:
                        try:
                            cb()
                        except Exception:
                            pass
        finally:
            for i in callbacks:
                user32.UnregisterHotKey(None, i)
