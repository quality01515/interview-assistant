"""Shared stylesheet — Catppuccin-inspired dark theme, easy on the eyes."""
import sys

_FONT_FAMILY = (
    '"Segoe UI"' if sys.platform == "win32"
    else '".AppleSystemUIFont", "Helvetica Neue"' if sys.platform == "darwin"
    else '"Ubuntu", "Noto Sans", sans-serif'
)

STYLE = (
    "* { font-family: " + _FONT_FAMILY + "; font-size: 13px; }\n"
    """
QMainWindow, QDialog, QWidget { background: #1e1e2e; color: #cdd6f4; }

QGroupBox {
    border: 1px solid #45475a; border-radius: 6px;
    margin-top: 14px; padding-top: 6px;
    color: #89b4fa; font-weight: bold;
}
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }

QLineEdit, QTextEdit, QPlainTextEdit {
    background: #313244; border: 1px solid #45475a; border-radius: 4px;
    padding: 5px 8px; color: #cdd6f4;
}
QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus { border-color: #89b4fa; }

QPushButton {
    background: #45475a; color: #cdd6f4; border: 1px solid #585b70;
    border-radius: 4px; padding: 6px 14px;
}
QPushButton:hover { background: #585b70; }
QPushButton:pressed { background: #313244; }
QPushButton:disabled { color: #6c7086; }

QPushButton#primary {
    background: #89b4fa; color: #1e1e2e; font-weight: bold; border: 0;
}
QPushButton#primary:hover { background: #b4befe; }
QPushButton#primary:disabled { background: #45475a; color: #6c7086; }

QPushButton#danger {
    background: #f38ba8; color: #1e1e2e; font-weight: bold; border: 0;
}
QPushButton#danger:hover { background: #fab387; }

QRadioButton, QCheckBox { color: #cdd6f4; padding: 6px; spacing: 10px; }
/* The platform default draws these dark-on-dark in this theme — draw them
   explicitly: a light ring / box, filled blue when selected. */
QRadioButton::indicator, QCheckBox::indicator {
    width: 14px; height: 14px; border: 2px solid #a6adc8; background: #313244;
}
QRadioButton::indicator { border-radius: 9px; }
QCheckBox::indicator { border-radius: 4px; }
QRadioButton::indicator:hover, QCheckBox::indicator:hover { border-color: #89b4fa; }
QRadioButton::indicator:checked {
    border-color: #89b4fa;
    background: qradialgradient(cx:0.5, cy:0.5, radius:0.5, fx:0.5, fy:0.5,
        stop:0 #89b4fa, stop:0.55 #89b4fa, stop:0.6 #313244, stop:1 #313244);
}
QCheckBox::indicator:checked { border-color: #89b4fa; background: #89b4fa; }
QRadioButton::indicator:disabled, QCheckBox::indicator:disabled { border-color: #585b70; }
QRadioButton:disabled, QCheckBox:disabled { color: #6c7086; }
QLabel { color: #cdd6f4; }
QLabel#hint { color: #a6adc8; font-size: 11px; }
QLabel#answer { font-size: 16px; }

QScrollBar:vertical { background: #1e1e2e; width: 10px; }
QScrollBar::handle:vertical { background: #45475a; border-radius: 5px; min-height: 20px; }
"""
)
