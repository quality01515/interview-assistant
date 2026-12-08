"""
AetherStack Sender — tiny tray-icon-only Windows app.

Runs on the interview computer. NO main window — sits in the system tray
so it can't accidentally leak onto a screen-shared display. Captures the
mic + the system-audio loopback and streams both to the helper laptop
(running AetherStack Interview Assistant in helper-network mode) over a
single WebSocket.

Streaming starts AUTOMATICALLY on launch (with the saved devices/port) — the
tray menu is only needed to pause, change settings, or quit.

Tray menu:
    ▸ Status line (port + client count)
    ▸ Screen mode on / off     (also Ctrl+Shift+Q / Ctrl+Shift+A, system-wide)
    ▸ Stop / Start streaming   (pause without quitting)
    ▸ Settings...              (only dialog; opens on demand, streaming resumes on Save)
    ▸ Show local IP addresses
    ▸ Quit

Screen mode: while it's on, the screen is captured about once a second and
each changed picture is sent to the assistant, which then answers using the
interviewer's question AND what's on screen ("what does line 30 do?"). The
tray icon turns orange while it's on. It is always OFF when the Sender starts,
and nothing is captured while it's off.

No transcription, no LLM, no resume. The receiver does the heavy lifting.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

# Same windowed-mode stdout/stderr fix as the main app.
if sys.stdout is None:
    sys.stdout = io.StringIO()
if sys.stderr is None:
    sys.stderr = io.StringIO()

from PySide6.QtCore import Qt, QTimer, Signal, QObject, QSharedMemory
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDialog, QFormLayout, QHBoxLayout, QLabel,
    QLineEdit, QMenu, QMessageBox, QPushButton, QSystemTrayIcon, QVBoxLayout,
)

# When running from source, `sender_app.py` is invoked as a script; relative
# imports break. Add the repo root to sys.path so `audio._pcm`, `paths`, and
# `ui.style` resolve identically in source and PyInstaller bundle.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from audio.pyaudio_compat import tray_not_available_message
from paths import icon_path
from pipeline import hotkeys
from pipeline.screen_capture import ScreenGrabber, list_screens
from sender.sender_streamer import SenderStreamer
from ui.style import STYLE


CONFIG_DIR = Path.home() / ".interview_assistant"
SENDER_CONFIG_PATH = CONFIG_DIR / "sender_config.json"
DEFAULT_PORT = 8765
DEFAULT_HOTKEY_ON = "Ctrl+Shift+Q"
DEFAULT_HOTKEY_OFF = "Ctrl+Shift+A"
SCREEN_ON_COLOR = QColor(255, 140, 26)      # orange: "your screen is being read"


def _tinted_icon(icon: QIcon, color: QColor) -> QIcon:
    """Same icon, washed in `color` — clearly different at 16 px tray size."""
    out = QIcon()
    for size in (16, 20, 24, 32, 40, 48, 64):
        pm = icon.pixmap(size, size)
        if pm.isNull():
            continue
        tinted = QPixmap(pm.size())
        tinted.setDevicePixelRatio(pm.devicePixelRatio())
        tinted.fill(Qt.GlobalColor.transparent)
        p = QPainter(tinted)
        p.drawPixmap(0, 0, pm)
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceAtop)
        wash = QColor(color)
        wash.setAlpha(200)
        p.fillRect(tinted.rect(), wash)
        p.end()
        out.addPixmap(tinted)
    return out if not out.isNull() else icon


def _load_sender_cfg() -> dict:
    try:
        if SENDER_CONFIG_PATH.exists():
            return json.loads(SENDER_CONFIG_PATH.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}


def _save_sender_cfg(data: dict) -> None:
    try:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        SENDER_CONFIG_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception:
        pass


class _StreamerBridge(QObject):
    """Marshals streamer callbacks (worker threads) onto the Qt main thread."""
    status = Signal(str)
    client_count = Signal(int)
    screen_mode = Signal(bool)     # from a hotkey or an assistant's request


class SettingsDialog(QDialog):
    """The only window this app ever opens — and only on user demand."""

    def __init__(self, current: dict):
        super().__init__()
        self.setWindowTitle("AetherStack Sender — Settings")
        self.setStyleSheet(STYLE)
        self.setMinimumWidth(520)
        try:
            self.setWindowIcon(QIcon(icon_path("png")))
        except Exception:
            pass
        self.result_cfg: dict | None = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 18, 18, 18)
        outer.setSpacing(12)

        title = QLabel("Audio devices and network port")
        title.setStyleSheet("font-size: 14px; font-weight: bold;")
        outer.addWidget(title)

        hint = QLabel(
            "Pick the devices to stream and the port to listen on. The window\n"
            "will close after you click Save and streaming resumes automatically\n"
            "with the new settings."
        )
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        outer.addWidget(hint)

        form = QFormLayout()
        form.setSpacing(8)

        self.cmb_mic = QComboBox()
        self.cmb_loop = QComboBox()
        self.txt_port = QLineEdit(str(current.get("port", DEFAULT_PORT)))
        self.txt_port.setMaximumWidth(120)

        # Populate devices
        inputs, loopbacks = SenderStreamer.list_devices()
        self.cmb_mic.addItem("Default microphone", None)
        for d in inputs:
            self.cmb_mic.addItem(f"{d['name']} ({d['channels']}ch, {d['rate']} Hz)", d["index"])
        self.cmb_loop.addItem("Default system audio (loopback)", None)
        for d in loopbacks:
            self.cmb_loop.addItem(f"{d['name']} ({d['channels']}ch, {d['rate']} Hz)", d["index"])

        # Restore selections
        for i in range(self.cmb_mic.count()):
            if self.cmb_mic.itemData(i) == current.get("mic_index"):
                self.cmb_mic.setCurrentIndex(i); break
        for i in range(self.cmb_loop.count()):
            if self.cmb_loop.itemData(i) == current.get("loopback_index"):
                self.cmb_loop.setCurrentIndex(i); break

        form.addRow(QLabel("Mic (→ candidate):"), self.cmb_mic)
        form.addRow(QLabel("System audio (→ interviewer):"), self.cmb_loop)
        form.addRow(QLabel("Port:"), self.txt_port)

        # Screen mode: which monitor to read, and the two system-wide keys.
        self.cmb_screen = QComboBox()
        for i, name in enumerate(list_screens()):
            self.cmb_screen.addItem(name, i)
        idx = self.cmb_screen.findData(current.get("screen_index", 0))
        self.cmb_screen.setCurrentIndex(idx if idx >= 0 else 0)
        self.txt_hotkey_on = QLineEdit(current.get("hotkey_on", DEFAULT_HOTKEY_ON))
        self.txt_hotkey_off = QLineEdit(current.get("hotkey_off", DEFAULT_HOTKEY_OFF))
        for w in (self.txt_hotkey_on, self.txt_hotkey_off):
            w.setMaximumWidth(160)
            w.setPlaceholderText("e.g. Ctrl+Shift+Q")
        form.addRow(QLabel("Screen to read:"), self.cmb_screen)
        form.addRow(QLabel("Screen mode ON key:"), self.txt_hotkey_on)
        form.addRow(QLabel("Screen mode OFF key:"), self.txt_hotkey_off)
        outer.addLayout(form)
        if not hotkeys.SUPPORTED:
            note = QLabel("System-wide keys work on Windows only — on this computer, "
                          "use the tray menu or the assistant's Screen button.")
            note.setObjectName("hint")
            note.setWordWrap(True)
            outer.addWidget(note)

        # IP list — copy/paste handy
        ips = SenderStreamer.local_ips()
        ip_label = QLabel("  ".join(ips) if ips else "(no LAN address found)")
        import sys as _sys
        _mono = "'Consolas'" if _sys.platform == "win32" else "'Menlo', 'SF Mono'" if _sys.platform == "darwin" else "'monospace'"
        ip_label.setStyleSheet(f"font-family: {_mono}; color: #a6e3a1;")
        ip_label.setWordWrap(True)
        ip_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form2 = QFormLayout()
        form2.addRow(QLabel("This computer's IP:"), ip_label)
        outer.addLayout(form2)

        outer.addStretch(1)

        row = QHBoxLayout()
        row.addStretch(1)
        btn_cancel = QPushButton("Cancel")
        btn_cancel.clicked.connect(self.reject)
        row.addWidget(btn_cancel)
        btn_save = QPushButton("Save")
        btn_save.setObjectName("primary")
        btn_save.clicked.connect(self._accept)
        row.addWidget(btn_save)
        outer.addLayout(row)

    def _accept(self) -> None:
        try:
            port = int(self.txt_port.text().strip())
            if port < 1 or port > 65535:
                raise ValueError()
        except Exception:
            QMessageBox.warning(self, "Invalid port",
                                "Port must be a number between 1 and 65535.")
            return
        key_on = hotkeys.normalize_hotkey(self.txt_hotkey_on.text())
        key_off = hotkeys.normalize_hotkey(self.txt_hotkey_off.text())
        if key_on is None or key_off is None:
            QMessageBox.warning(
                self, "Invalid key",
                "Each screen-mode key needs Ctrl, Shift, Alt or Win plus one letter, "
                "digit or F-key — for example Ctrl+Shift+Q.")
            return
        if key_on == key_off:
            QMessageBox.warning(self, "Invalid key",
                                "The ON and OFF keys must be different.")
            return
        self.result_cfg = {
            "port": port,
            "mic_index": self.cmb_mic.currentData(),
            "loopback_index": self.cmb_loop.currentData(),
            "screen_index": self.cmb_screen.currentData() or 0,
            "hotkey_on": key_on,
            "hotkey_off": key_off,
        }
        self.accept()


class SenderTrayApp(QObject):
    """Whole sender = one tray icon + a transient settings dialog."""

    def __init__(self, qt_app: QApplication):
        super().__init__()
        self.qt_app = qt_app
        # Critical: without this, the app would quit the moment the
        # settings dialog closes (Qt considers "last window closed").
        qt_app.setQuitOnLastWindowClosed(False)

        self.cfg = _load_sender_cfg()
        self.cfg.setdefault("port", DEFAULT_PORT)
        self.cfg.setdefault("mic_index", None)
        self.cfg.setdefault("loopback_index", None)
        self.cfg.setdefault("screen_index", 0)
        self.cfg.setdefault("hotkey_on", DEFAULT_HOTKEY_ON)
        self.cfg.setdefault("hotkey_off", DEFAULT_HOTKEY_OFF)

        self._running = False
        self._client_count = 0
        # Screen mode always starts OFF — nothing is captured until the user
        # asks for it. Deliberately not persisted.
        self._screen_on = False
        self._hotkey_errors: dict[str, str] = {}

        # Streamer + thread bridge
        self.bridge = _StreamerBridge()
        self.bridge.status.connect(self._on_status, Qt.ConnectionType.QueuedConnection)
        self.bridge.client_count.connect(self._on_client_count, Qt.ConnectionType.QueuedConnection)
        self.bridge.screen_mode.connect(self._set_screen_mode, Qt.ConnectionType.QueuedConnection)
        self.streamer = SenderStreamer(
            on_status=lambda m: self.bridge.status.emit(m),
            on_client_count=lambda n: self.bridge.client_count.emit(n),
            on_level=lambda _side, _lvl: None,  # tray app has no meters
            on_screen_request=lambda on: self.bridge.screen_mode.emit(on),
        )

        # Screen capture (main thread; only runs while screen mode is on AND
        # we're streaming) + the system-wide on/off keys.
        self.grabber = ScreenGrabber(screen_index=int(self.cfg.get("screen_index") or 0))
        self.grabber.frame.connect(lambda jpeg, _ts: self.streamer.push_screen(jpeg))
        self.grabber.error.connect(self._on_status)
        self.hotkeys = hotkeys.GlobalHotkeys()

        # ── Tray icon ────────────────────────────────────────────────────
        self.tray = QSystemTrayIcon()
        # A null QIcon (bad path) yields an INVISIBLE tray icon with no error —
        # so check isNull() explicitly rather than trusting a try/except.
        icon = QIcon(icon_path("png"))
        if icon.isNull():
            icon = self.qt_app.style().standardIcon(
                self.qt_app.style().StandardPixmap.SP_MediaPlay)
        self._icon_normal = icon
        self._icon_screen = _tinted_icon(icon, SCREEN_ON_COLOR)
        self.tray.setIcon(icon)
        self.tray.setToolTip("AetherStack Sender — idle")
        self.tray.activated.connect(self._on_tray_activated)

        # Menu
        self.menu = QMenu()
        self.menu.setStyleSheet(STYLE)
        self.action_status = QAction("Idle.", self.menu)
        self.action_status.setEnabled(False)
        self.menu.addAction(self.action_status)

        self.action_clients = QAction("0 clients connected", self.menu)
        self.action_clients.setEnabled(False)
        self.menu.addAction(self.action_clients)

        # Permanent row. action_status is a single rolling line that client
        # connect/disconnect events overwrite within seconds, so "mic only"
        # has to live somewhere it can still be read later — it's the first
        # thing to check when the helper laptop gets audio but no transcript.
        self.action_audio_mode = QAction("Audio: idle", self.menu)
        self.action_audio_mode.setEnabled(False)
        self.menu.addAction(self.action_audio_mode)

        self.menu.addSeparator()

        self.action_screen = QAction("", self.menu)
        self.action_screen.triggered.connect(lambda: self._set_screen_mode(not self._screen_on))
        self.menu.addAction(self.action_screen)
        # Shown only when a hotkey couldn't be registered (another program
        # owns it) — otherwise the key would silently do nothing.
        self.action_hotkey_warning = QAction("", self.menu)
        self.action_hotkey_warning.setEnabled(False)
        self.action_hotkey_warning.setVisible(False)
        self.menu.addAction(self.action_hotkey_warning)

        self.menu.addSeparator()

        self.action_toggle = QAction("Start streaming", self.menu)
        self.action_toggle.triggered.connect(self._toggle)
        self.menu.addAction(self.action_toggle)

        self.action_settings = QAction("Settings…", self.menu)
        self.action_settings.triggered.connect(self._open_settings)
        self.menu.addAction(self.action_settings)

        self.action_show_ip = QAction("Show this computer's IP…", self.menu)
        self.action_show_ip.triggered.connect(self._show_ip)
        self.menu.addAction(self.action_show_ip)

        self.menu.addSeparator()
        action_quit = QAction("Quit", self.menu)
        action_quit.triggered.connect(self._quit)
        self.menu.addAction(action_quit)

        self.tray.setContextMenu(self.menu)
        self.tray.show()

        self._register_hotkeys()
        self._refresh_screen_ui()

        # Hello bubble so the user can see where the icon lives. On Windows 11
        # new tray icons are hidden in the overflow flyout by default, so point
        # the user at the "show hidden icons" arrow — otherwise the app looks
        # like it never started.
        hello = (
            "Streaming starts automatically. The icon lives in the system "
            "tray — on Windows 11 click the ^ \"show hidden icons\" arrow "
            "near the clock, then right-click for Stop / Settings / Quit."
        )
        if self._hotkey_errors:
            hello += "\n\nScreen-mode keys: " + "; ".join(self._hotkey_errors.values()) + \
                     " — change them in Settings."
        self.tray.showMessage(
            "AetherStack Sender is running", hello,
            QSystemTrayIcon.MessageIcon.Information,
            6000,
        )

        # Auto-start streaming: launching this app has exactly one purpose, so
        # don't make the user hunt down a hidden tray icon to click Start.
        # Deferred one tick so the tray icon and hello bubble render before
        # start() briefly blocks on the WebSocket server coming up.
        QTimer.singleShot(200, self._autostart)

    def _autostart(self) -> None:
        if not self._running:
            self._start()

    # ── Screen mode ──────────────────────────────────────────────────────
    def _register_hotkeys(self) -> None:
        if not hotkeys.SUPPORTED:
            self._hotkey_errors = {}
            self.action_hotkey_warning.setText("Keys work on Windows only — use the item above")
            self.action_hotkey_warning.setVisible(True)
            return
        # The hotkey thread calls back on its own thread → hop to Qt via the bridge.
        self._hotkey_errors = self.hotkeys.start({
            "on": (self.cfg["hotkey_on"], lambda: self.bridge.screen_mode.emit(True)),
            "off": (self.cfg["hotkey_off"], lambda: self.bridge.screen_mode.emit(False)),
        })
        if self._hotkey_errors:
            self.action_hotkey_warning.setText(
                "⚠ " + "; ".join(self._hotkey_errors.values()) + " — change it in Settings")
        self.action_hotkey_warning.setVisible(bool(self._hotkey_errors))

    def _set_screen_mode(self, on: bool) -> None:
        on = bool(on)
        if on == self._screen_on:
            return
        self._screen_on = on
        # No tray balloon here on purpose: balloons show up in a shared
        # screen. The icon colour and the assistant's indicator are the signal.
        self.streamer.set_screen_mode(on)
        if on and self._running:
            self.grabber.start()
        else:
            self.grabber.stop()
        self._refresh_screen_ui()

    def _refresh_screen_ui(self) -> None:
        on = self._screen_on
        key_on, key_off = self.cfg["hotkey_on"], self.cfg["hotkey_off"]
        if on:
            self.action_screen.setText(f"Screen mode: ON — click or {key_off} to turn off")
        else:
            self.action_screen.setText(f"Screen mode: off — click or {key_on} to turn on")
        self.tray.setIcon(self._icon_screen if on else self._icon_normal)
        self._refresh_tooltip()

    def _refresh_tooltip(self) -> None:
        if self._running:
            tip = f"AetherStack Sender — streaming on port {self.cfg['port']}"
        else:
            tip = "AetherStack Sender — idle"
        if self._screen_on:
            tip += " · SCREEN MODE ON"
        self.tray.setToolTip(tip)

    # ── Tray interactions ────────────────────────────────────────────────
    def _on_tray_activated(self, reason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.Trigger:
            self._toggle()

    def _toggle(self) -> None:
        if self._running:
            self._stop()
        else:
            self._start()

    def _start(self) -> None:
        try:
            self.streamer.start(
                port=int(self.cfg["port"]),
                mic_idx=self.cfg["mic_index"],
                loopback_idx=self.cfg["loopback_index"],
            )
        except Exception as e:
            self.tray.showMessage(
                "AetherStack Sender — failed to start",
                str(e),
                QSystemTrayIcon.MessageIcon.Critical,
                6000,
            )
            return
        self._running = True
        self.action_toggle.setText("Stop streaming")
        self.action_settings.setEnabled(False)
        self._refresh_audio_mode()
        # Screen mode may have been switched on while streaming was paused.
        self.streamer.set_screen_mode(self._screen_on)
        if self._screen_on:
            self.grabber.start()
        self._refresh_tooltip()
        self.tray.showMessage(
            "AetherStack Sender",
            f"Streaming on port {self.cfg['port']}. "
            f"Connect from the helper laptop using one of the IPs in Settings.",
            QSystemTrayIcon.MessageIcon.Information,
            4000,
        )

    def _stop(self) -> None:
        self.grabber.stop()
        self.streamer.stop()
        self._running = False
        self.action_toggle.setText("Start streaming")
        self.action_settings.setEnabled(True)
        self._refresh_audio_mode()
        self._refresh_tooltip()

    def _refresh_audio_mode(self) -> None:
        mode = getattr(self.streamer, "audio_mode", "idle")
        if mode == "mic+system":
            self.action_audio_mode.setText("Audio: mic + system audio ✓")
        elif mode == "mic-only":
            self.action_audio_mode.setText(
                "Audio: MIC ONLY — interviewer NOT captured"
            )
        else:
            self.action_audio_mode.setText("Audio: idle")

    def _open_settings(self) -> None:
        if self._running:
            QMessageBox.information(
                None, "AetherStack Sender",
                "Stop streaming first to change devices or port.",
            )
            return
        dlg = SettingsDialog(self.cfg)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.result_cfg:
            self.cfg = dlg.result_cfg
            _save_sender_cfg(self.cfg)
            self.grabber.screen_index = int(self.cfg.get("screen_index") or 0)
            self._register_hotkeys()
            self._refresh_screen_ui()
            if self._hotkey_errors:
                QMessageBox.warning(
                    None, "AetherStack Sender",
                    "Screen-mode keys: " + "; ".join(self._hotkey_errors.values()) +
                    ".\n\nPick a different combination in Settings, or use the tray menu.",
                )
            # Auto-stream philosophy: resume immediately with the new
            # devices/port instead of waiting for a manual Start.
            self._start()

    def _show_ip(self) -> None:
        ips = SenderStreamer.local_ips()
        body = ("\n".join(ips) if ips
                else "(no LAN address found — check your network)")
        QMessageBox.information(
            None, "Your IP addresses",
            f"Type one of these into the helper laptop:\n\n{body}\n\n"
            f"Port: {self.cfg['port']}",
        )

    def _quit(self) -> None:
        try:
            self.grabber.stop()
            self.hotkeys.stop()
        except Exception:
            pass
        try:
            if self._running:
                self.streamer.stop()
        except Exception:
            pass
        self.tray.hide()
        self.qt_app.quit()

    # ── Streamer callbacks (main thread via QueuedConnection) ────────────
    def _on_status(self, msg: str) -> None:
        # Truncate so the menu doesn't grow comically wide.
        short = msg if len(msg) < 80 else msg[:77] + "…"
        self.action_status.setText(short)

    def _on_client_count(self, n: int) -> None:
        self._client_count = n
        self.action_clients.setText(f"{n} client{'s' if n != 1 else ''} connected")


# ── Crash diagnostics ────────────────────────────────────────────────────
_CRASH_LOG = CONFIG_DIR / "sender_crash.log"


def _log_crash(exc: BaseException) -> None:
    import traceback, datetime
    try:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        with open(_CRASH_LOG, "a", encoding="utf-8") as f:
            f.write(f"\n--- {datetime.datetime.now().isoformat()} ---\n")
            traceback.print_exception(type(exc), exc, exc.__traceback__, file=f)
    except Exception:
        pass


def main() -> int:
    try:
        qt_app = QApplication(sys.argv)
        try:
            qt_app.setWindowIcon(QIcon(icon_path("png")))
        except Exception:
            pass

        # Tray support sanity check — some Windows installs disable it.
        if not QSystemTrayIcon.isSystemTrayAvailable():
            QMessageBox.critical(
                None, "AetherStack Sender",
                tray_not_available_message(),
            )
            return 1

        # Single-instance guard. The tray icon hides in Windows 11's overflow
        # flyout, so a user who can't see it tends to relaunch — piling up
        # invisible, unkillable processes. Detect an existing instance and tell
        # them where to look instead of starting another one. (Held for the
        # process lifetime via a module global so it isn't garbage-collected.)
        global _instance_lock
        _instance_lock = QSharedMemory("AetherStackSender-singleton")
        if not _instance_lock.create(1):
            QMessageBox.information(
                None, "AetherStack Sender",
                "AetherStack Sender is already running.\n\n"
                "Its icon is in the system tray — on Windows 11 click the ^ "
                "\"show hidden icons\" arrow near the clock to see it, then "
                "right-click for Start / Settings / Quit.",
            )
            return 0

        app = SenderTrayApp(qt_app)  # noqa: F841 — kept alive by Qt
        return qt_app.exec()
    except BaseException as e:
        _log_crash(e)
        try:
            QMessageBox.critical(
                None, "AetherStack Sender — startup failed",
                f"{type(e).__name__}: {e}\n\n"
                f"Full traceback saved to:\n{_CRASH_LOG}",
            )
        except Exception:
            pass
        return 1


if __name__ == "__main__":
    sys.exit(main())
