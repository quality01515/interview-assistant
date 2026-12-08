"""Past interviews: reopen the summaries saved at the end of each interview."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QDialog, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPushButton,
    QSplitter, QTextBrowser, QVBoxLayout,
)

from pipeline.interview_summary import SUMMARIES_DIR, list_summaries
from ui.evaluation_dialog import MARKDOWN_STYLE, open_in_os
from ui.style import STYLE


class PastInterviewsDialog(QDialog):
    def __init__(self, folder: Path = SUMMARIES_DIR, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Past interviews")
        self.setStyleSheet(STYLE)
        self.resize(1000, 680)
        self._folder = folder
        self._markdown = ""

        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 16, 16, 16)
        outer.setSpacing(10)

        split = QSplitter(Qt.Orientation.Horizontal)
        self.list = QListWidget()
        self.list.setMinimumWidth(240)
        self.list.currentItemChanged.connect(self._show)
        split.addWidget(self.list)
        self.view = QTextBrowser()
        self.view.setOpenExternalLinks(True)
        self.view.setStyleSheet(MARKDOWN_STYLE)
        split.addWidget(self.view)
        split.setStretchFactor(1, 1)
        split.setSizes([280, 720])
        outer.addWidget(split, stretch=1)

        self.info = QLabel("")
        self.info.setObjectName("hint")
        outer.addWidget(self.info)

        row = QHBoxLayout()
        self.btn_open = QPushButton("Open file")
        self.btn_open.clicked.connect(self._open_file)
        self.btn_copy = QPushButton("Copy summary")
        self.btn_copy.clicked.connect(self._copy)
        btn_folder = QPushButton("Open summaries folder")
        btn_folder.clicked.connect(self._open_folder)
        btn_refresh = QPushButton("Refresh")
        btn_refresh.clicked.connect(self.reload)
        for b in (self.btn_open, self.btn_copy, btn_folder, btn_refresh):
            row.addWidget(b)
        row.addStretch(1)
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.accept)
        row.addWidget(btn_close)
        outer.addLayout(row)

        self.reload()

    def reload(self) -> None:
        self.list.clear()
        files = list_summaries(self._folder)
        for p in files:
            item = QListWidgetItem(p.stem)
            item.setData(Qt.ItemDataRole.UserRole, str(p))
            item.setToolTip(str(p))
            self.list.addItem(item)
        has = bool(files)
        self.btn_open.setEnabled(has)
        self.btn_copy.setEnabled(has)
        if has:
            self.list.setCurrentRow(0)
            self.info.setText(f"{len(files)} saved interview{'s' if len(files) != 1 else ''} in {self._folder}")
        else:
            self._markdown = ""
            self.view.setMarkdown(
                "_No saved interviews yet. A summary is saved automatically when you "
                "click **End interview**._"
            )
            self.info.setText(f"Summaries are saved in {self._folder}")

    def _current_path(self) -> Path | None:
        item = self.list.currentItem()
        return Path(item.data(Qt.ItemDataRole.UserRole)) if item else None

    def _show(self, *_):
        path = self._current_path()
        if path is None:
            return
        try:
            self._markdown = path.read_text(encoding="utf-8")
        except OSError as e:
            self._markdown = ""
            self.view.setMarkdown(f"_Could not read {path.name}: {e}_")
            return
        self.view.setMarkdown(self._markdown)

    def _open_file(self) -> None:
        path = self._current_path()
        if path is not None:
            open_in_os(path)

    def _open_folder(self) -> None:
        self._folder.mkdir(parents=True, exist_ok=True)
        open_in_os(self._folder)

    def _copy(self) -> None:
        if self._markdown:
            QGuiApplication.clipboard().setText(self._markdown)
            self.info.setText("Copied to the clipboard.")
