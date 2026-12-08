"""
End-of-interview window: verdict + detailed summary.

Phase 1 — spinner + "Analyzing..." while the LLM scores the transcript.
Phase 2 — the verdict (0-100 score bar, one-line assessment) on top, and two
         tabs: "Summary" (question-by-question summary, filled in when that
         slower call finishes) and "Verdict details" (strengths, concerns,
         quoted moments).

The verdict and the summary are two LLM calls run in parallel, so the verdict
shows as quickly as before. When both are done, `saver` writes the Markdown
file — on the worker thread, so the file is saved even if the window was
already closed.
"""
from __future__ import annotations

import threading
from html import escape
from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (
    QDialog, QHBoxLayout, QLabel, QProgressBar, QPushButton,
    QStackedWidget, QTabWidget, QTextBrowser, QTextEdit, QVBoxLayout, QWidget,
)

from pipeline.evaluation import InterviewEvaluation
from pipeline.interview_summary import SUMMARIES_DIR, InterviewSummary
from ui.style import STYLE

MARKDOWN_STYLE = (
    "QTextBrowser { font-size: 13px; background: #313244; "
    "border: 1px solid #45475a; border-radius: 6px; padding: 6px; }"
)


def open_in_os(path: Path) -> None:
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


class EvaluationDialog(QDialog):
    """
    Open with `exec()` after the user clicks End interview.
      evaluator()               -> InterviewEvaluation
      summarizer()              -> InterviewSummary            (optional)
      saver(evaluation, summary) -> (markdown, saved_path|None) (optional)
    All three run on worker threads so the UI never freezes.
    """

    _done = Signal(object)            # InterviewEvaluation
    _summary_done = Signal(object)    # (InterviewSummary, markdown, path | None, error str)

    def __init__(self, evaluator: Callable, summarizer: Optional[Callable] = None,
                 saver: Optional[Callable] = None):
        super().__init__()
        self.setWindowTitle("Interview verdict and summary")
        self.setStyleSheet(STYLE)
        self.setMinimumSize(780, 640)
        self._evaluator = evaluator
        self._summarizer = summarizer
        self._saver = saver
        self._evaluation: InterviewEvaluation | None = None
        self._ev_ready = threading.Event()
        self._markdown = ""
        self._saved_path: Optional[Path] = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 20, 20, 20)
        outer.setSpacing(12)

        self.stack = QStackedWidget()
        outer.addWidget(self.stack)

        # ── Phase 1: loading ─────────────────────────────────────────────
        loading_w = QWidget()
        loading_l = QVBoxLayout(loading_w)
        loading_l.setSpacing(12)
        title1 = QLabel("Analyzing the interview…")
        title1.setStyleSheet("font-size: 16px; font-weight: bold;")
        loading_l.addWidget(title1)
        hint = QLabel(
            "Sending the full transcript to the LLM for a verdict and a detailed "
            "summary. The verdict usually takes 5-15 seconds; the summary follows."
        )
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        loading_l.addWidget(hint)
        spinner = QProgressBar()
        spinner.setRange(0, 0)
        spinner.setFixedHeight(14)
        spinner.setTextVisible(False)
        loading_l.addWidget(spinner)
        loading_l.addStretch(1)
        self.stack.addWidget(loading_w)

        # ── Phase 2: verdict + summary ───────────────────────────────────
        verdict_w = QWidget()
        verdict_l = QVBoxLayout(verdict_w)
        verdict_l.setSpacing(10)

        score_row = QHBoxLayout()
        score_row.addWidget(QLabel("Hireability:"))
        self.score_bar = QProgressBar()
        self.score_bar.setRange(0, 100)
        self.score_bar.setTextVisible(False)
        self.score_bar.setFixedHeight(16)
        score_row.addWidget(self.score_bar, stretch=1)
        self.score_lbl = QLabel("")
        self.score_lbl.setMinimumWidth(180)
        self.score_lbl.setStyleSheet("font-weight: bold;")
        score_row.addWidget(self.score_lbl)
        verdict_l.addLayout(score_row)

        self.summary_lbl = QLabel("")
        self.summary_lbl.setWordWrap(True)
        self.summary_lbl.setStyleSheet("font-size: 14px;")
        verdict_l.addWidget(self.summary_lbl)

        self.tabs = QTabWidget()
        self.summary_view = QTextBrowser()
        self.summary_view.setOpenExternalLinks(True)
        self.summary_view.setStyleSheet(MARKDOWN_STYLE)
        self.summary_view.setMarkdown(
            "_Writing the detailed summary — every question, what you answered, "
            "follow-ups and what to improve. This takes about 10-40 seconds._"
            if summarizer else "_No summary for this session._"
        )
        self.tabs.addTab(self.summary_view, "Summary")

        details = QTextEdit()
        details.setReadOnly(True)
        details.setObjectName("eval_details")
        details.setStyleSheet(
            "QTextEdit#eval_details { font-size: 13px; line-height: 1.5; "
            "background: #313244; border: 1px solid #45475a; border-radius: 6px; }"
        )
        self.details = details
        self.tabs.addTab(details, "Verdict details")
        verdict_l.addWidget(self.tabs, stretch=1)

        self.saved_lbl = QLabel("")
        self.saved_lbl.setObjectName("hint")
        self.saved_lbl.setWordWrap(True)
        verdict_l.addWidget(self.saved_lbl)

        btn_row = QHBoxLayout()
        self.btn_open = QPushButton("Open file")
        self.btn_open.setEnabled(False)
        self.btn_open.clicked.connect(lambda: self._saved_path and open_in_os(self._saved_path))
        self.btn_folder = QPushButton("Open summaries folder")
        self.btn_folder.clicked.connect(self._open_folder)
        self.btn_copy = QPushButton("Copy summary")
        self.btn_copy.setEnabled(False)
        self.btn_copy.clicked.connect(self._copy)
        for b in (self.btn_open, self.btn_folder, self.btn_copy):
            btn_row.addWidget(b)
        btn_row.addStretch(1)
        self.btn_close = QPushButton("Close — end session")
        self.btn_close.setObjectName("primary")
        self.btn_close.clicked.connect(self.accept)
        btn_row.addWidget(self.btn_close)
        verdict_l.addLayout(btn_row)

        self.stack.addWidget(verdict_w)
        self.stack.setCurrentIndex(0)

        self._done.connect(self._on_done)
        self._summary_done.connect(self._on_summary_done)
        threading.Thread(target=self._run, daemon=True).start()
        if summarizer is not None or saver is not None:
            threading.Thread(target=self._run_summary, daemon=True).start()

    # ── workers ──────────────────────────────────────────────────────────
    @staticmethod
    def _emit(signal, value) -> None:
        # The window may already be closed (and deleted) when a worker finishes.
        try:
            signal.emit(value)
        except RuntimeError:
            pass

    def _run(self):
        try:
            ev = self._evaluator()
        except Exception as e:
            ev = InterviewEvaluation(
                score=0, verdict="fail", summary="",
                error=f"Evaluation failed: {e}",
            )
        self._evaluation = ev
        self._ev_ready.set()
        self._emit(self._done, ev)

    def _run_summary(self):
        summary: Optional[InterviewSummary] = None
        if self._summarizer is not None:
            try:
                summary = self._summarizer()
            except Exception as e:
                summary = InterviewSummary(error=f"{type(e).__name__}: {e}")
        # The file includes the verdict too, so wait for it (it's the faster call).
        self._ev_ready.wait(timeout=300)
        markdown, path, err = "", None, ""
        if self._saver is not None:
            try:
                markdown, path = self._saver(self._evaluation, summary)
            except Exception as e:
                err = f"Could not save the summary file: {e}"
        self._emit(self._summary_done, (summary, markdown, path, err))

    # ── results (main thread) ────────────────────────────────────────────
    @Slot(object)
    def _on_done(self, ev: InterviewEvaluation):
        self._evaluation = ev
        if ev.error:
            self._render_error(ev.error)
        else:
            self._render(ev)
        self.stack.setCurrentIndex(1)

    @Slot(object)
    def _on_summary_done(self, result):
        summary, markdown, path, err = result
        self._markdown = markdown or ""
        self._saved_path = path
        if markdown:
            self.summary_view.setMarkdown(markdown)
            self.btn_copy.setEnabled(True)
        elif summary is not None and summary.error:
            self.summary_view.setMarkdown(f"_The summary could not be written: {summary.error}_")
        if path is not None:
            self.btn_open.setEnabled(True)
            self.saved_lbl.setText(f"Saved to {path}")
        elif err:
            self.saved_lbl.setText(err)
            self.saved_lbl.setStyleSheet("color:#f38ba8;")
        else:
            self.saved_lbl.setText("Nothing was transcribed, so no summary file was saved.")

    def _open_folder(self) -> None:
        SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)
        open_in_os(SUMMARIES_DIR)

    def _copy(self) -> None:
        if self._markdown:
            QGuiApplication.clipboard().setText(self._markdown)
            self.saved_lbl.setText((f"Saved to {self._saved_path}  ·  " if self._saved_path else "")
                                   + "Copied to the clipboard.")

    # ── rendering ────────────────────────────────────────────────────────
    def _render(self, ev: InterviewEvaluation):
        self.score_bar.setValue(int(ev.score))
        self._apply_score_color(ev.score)
        label = InterviewEvaluation.label_for_verdict(ev.verdict)
        self.score_lbl.setText(f"{label}  ·  {ev.score}/100")
        self.summary_lbl.setText(ev.summary or "")

        parts: list[str] = []
        if ev.strengths:
            parts.append('<h3 style="color:#a6e3a1; margin:4px 0;">Strengths</h3>')
            parts.append("<ul>")
            for s in ev.strengths:
                parts.append(f"<li>{escape(s)}</li>")
            parts.append("</ul>")
        if ev.concerns:
            parts.append('<h3 style="color:#f9e2af; margin:14px 0 4px 0;">Concerns</h3>')
            parts.append("<ul>")
            for s in ev.concerns:
                parts.append(f"<li>{escape(s)}</li>")
            parts.append("</ul>")
        if ev.specific_moments:
            parts.append('<h3 style="color:#89b4fa; margin:14px 0 4px 0;">Specific moments</h3>')
            for m in ev.specific_moments:
                quote = escape(str(m.get("quote", "")))
                comment = escape(str(m.get("comment", "")))
                parts.append(
                    f'<div style="margin:6px 0; padding:8px 12px; '
                    f'border-left: 3px solid #45475a; background: #1e1e2e;">'
                    f'<div style="color:#cdd6f4; font-style: italic;">"{quote}"</div>'
                    f'<div style="color:#a6adc8; font-size: 12px; margin-top: 4px;">{comment}</div>'
                    f"</div>"
                )
        self.details.setHtml("".join(parts) or '<p style="color:#a6adc8;">No detail available.</p>')

    def _render_error(self, msg: str):
        self.score_bar.setValue(0)
        self.score_lbl.setText("Error")
        self.score_lbl.setStyleSheet("color:#f38ba8; font-weight:bold;")
        self.summary_lbl.setText("Could not evaluate the interview.")
        self.details.setHtml(
            f'<p style="color:#f38ba8;">{escape(msg)}</p>'
            '<p style="color:#a6adc8;">The session will still end normally.</p>'
        )

    def _apply_score_color(self, score: int):
        if score >= 75:
            chunk = "#a6e3a1"
        elif score >= 55:
            chunk = "#94e2d5"
        elif score >= 35:
            chunk = "#f9e2af"
        else:
            chunk = "#f38ba8"
        self.score_bar.setStyleSheet(
            "QProgressBar { border: 1px solid #45475a; border-radius: 6px; background: #313244; } "
            f"QProgressBar::chunk {{ background: {chunk}; border-radius: 5px; }}"
        )
        self.score_lbl.setStyleSheet(f"color: {chunk}; font-weight: bold;")
