"""
Claude client. Streams interview answers using the candidate's resume as cached context.

The resume + role description live in the system prompt with cache_control set,
so we pay the ~1.25x write cost only on the first request of the session and
~0.1x on every subsequent answer.
"""
from __future__ import annotations

import base64
import json
from typing import Iterator, Optional, Sequence

import anthropic

from config import Config
from pipeline.context_summary import build_update_prompt
from pipeline.evaluation import (
    EVALUATION_SCHEMA, EVALUATION_USER_PROMPT, InterviewEvaluation,
    format_transcript,
)
from pipeline.interview_summary import SUMMARY_SCHEMA, InterviewSummary, build_summary_prompt
from pipeline.answer_style import SYSTEM_RULES, notes_block
from pipeline.screen_context import SCREEN_NOTE
from pipeline.types import Turn


class ClaudeClient:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        if not cfg.anthropic_api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Export it as an environment variable "
                "or save it via the settings dialog."
            )
        self._client = anthropic.Anthropic(api_key=cfg.anthropic_api_key)
        self._resume_text: str = ""
        # max_tokens=0 is the official "just fill the cache" request; fall back
        # to a 1-token reply if this account/model ever rejects it.
        self._prewarm_max_tokens = 0

    # ── one-time per interview ───────────────────────────────────────────────
    def set_context(
        self,
        resume_text: str,
        job_title: str = "",
        job_description: str = "",
        personal_context: str = "",
    ) -> None:
        self._resume_text = resume_text.strip()
        self.cfg.job_title = job_title
        self.cfg.job_description = job_description
        self.cfg.personal_context = personal_context

    # ── one-time warmup (populate prompt cache + establish HTTPS) ──────────
    def warmup(self) -> None:
        """
        Make a tiny single-token call so:
          - The HTTPS connection to api.anthropic.com is established
          - The cached system block (resume + role + personal_context) is
            written to Anthropic's 5-minute prompt cache
        Subsequent live-interview answers then start streaming ~50 % faster.
        Failures are swallowed — the first real answer will just pay the
        cache-write cost itself instead.
        """
        if not self._resume_text:
            return
        try:
            self._client.messages.create(
                model=self.cfg.model,
                max_tokens=8,
                system=self._build_system_blocks(),
                messages=[{"role": "user", "content": "Ready?"}],
                output_config={"effort": "low"},
            )
        except Exception:
            pass

    # ── post-interview evaluation (called when user clicks "End interview") ──
    def evaluate_interview(self, turns: Sequence[Turn]) -> InterviewEvaluation:
        """
        Send the full transcript to Claude and ask for a structured hireability
        verdict. Uses the deep model (Opus 4.7) for a more careful assessment.
        Returns an InterviewEvaluation with .error set if the call fails.
        """
        if not self._resume_text:
            return InterviewEvaluation(
                score=0, verdict="fail", summary="",
                error="No resume context — cannot evaluate.",
            )
        transcript = format_transcript(turns)
        if not transcript.strip():
            return InterviewEvaluation(
                score=0, verdict="fail", summary="",
                error="No transcript to evaluate.",
            )
        try:
            response = self._client.messages.create(
                model=self.cfg.deep_model,
                max_tokens=2048,
                system=self._build_system_blocks(),
                messages=[{
                    "role": "user",
                    "content": EVALUATION_USER_PROMPT.format(transcript=transcript),
                }],
                output_config={
                    "format": {"type": "json_schema", "schema": EVALUATION_SCHEMA},
                    "effort": "high",
                },
            )
            text = next(
                (b.text for b in response.content if getattr(b, "type", None) == "text"),
                "",
            )
            data = json.loads(text)
            return InterviewEvaluation(
                score=int(data.get("score", 0)),
                verdict=str(data.get("verdict", "fail")),
                summary=str(data.get("summary", "")),
                strengths=list(data.get("strengths", []) or []),
                concerns=list(data.get("concerns", []) or []),
                specific_moments=list(data.get("specific_moments", []) or []),
            )
        except Exception as e:
            return InterviewEvaluation(
                score=0, verdict="fail", summary="",
                error=f"Evaluation failed: {e}",
            )

    # ── end-of-interview summary (see pipeline/interview_summary.py) ─────────
    def summarize_interview(self, turns: Sequence[Turn]) -> InterviewSummary:
        """Question-by-question summary for the candidate to reread. Same
        resume/role system blocks as live answers (cached), deep model."""
        prompt = build_summary_prompt(turns)
        if prompt is None:
            return InterviewSummary(error="nothing was transcribed")
        if not self._resume_text:
            return InterviewSummary(error="no resume context")
        try:
            response = self._client.messages.create(
                model=self.cfg.deep_model,
                max_tokens=8000,
                system=self._build_system_blocks(),
                messages=[{"role": "user", "content": prompt}],
                output_config={
                    "format": {"type": "json_schema", "schema": SUMMARY_SCHEMA},
                    "effort": "medium",
                },
            )
            text = next(
                (b.text for b in response.content if getattr(b, "type", None) == "text"),
                "",
            )
            return InterviewSummary.from_json(json.loads(text))
        except Exception as e:
            return InterviewSummary(error=f"{type(e).__name__}: {e}")

    # ── running context summary (see pipeline/context_summary.py) ─────────────
    def summarize(self, prior_summary: str, new_turns: Sequence[Turn]) -> str:
        """
        Fold `new_turns` (aged out of the rolling transcript window) into a
        compact running summary, so later answers stay consistent with the
        whole interview without resending it verbatim every time. Cheap
        model, low effort, small max_tokens — called off the live-answer
        path, never blocks a `stream_answer()` call.
        """
        response = self._client.messages.create(
            model=self.cfg.model,
            max_tokens=300,
            messages=[{"role": "user", "content": build_update_prompt(prior_summary, new_turns)}],
            output_config={"effort": "low"},
        )
        text = next(
            (b.text for b in response.content if getattr(b, "type", None) == "text"),
            "",
        )
        return text.strip()

    # ── per-question ─────────────────────────────────────────────────────────
    def stream_answer(
        self,
        turns: Sequence[Turn],
        *,
        deep: bool = False,
        style_hint: str = "",
        summary: str = "",
        screen_jpeg: Optional[bytes] = None,
    ) -> Iterator[str]:
        """
        Yield text chunks of the answer as Claude streams it.

        `turns` is the rolling speaker-labelled transcript. The latest interviewer
        turn is the one being answered.

        `deep=True` swaps to the deep-mode model (Opus 4.7 by default).
        `style_hint` is appended to nudge length/tone, e.g. "shorter" or "more technical".
        `summary` is the running summary of everything older than `turns` — see
        pipeline/context_summary.py. Empty string if there's nothing to summarize yet.
        `screen_jpeg` is the candidate's current screen (screen mode), or None.
        """
        if not self._resume_text:
            raise RuntimeError("Call set_context() with the resume before requesting an answer.")

        system = self._build_system_blocks()
        user_message = self._build_user_message(turns, style_hint=style_hint, summary=summary)
        model = self.cfg.deep_model if deep else self.cfg.model

        if screen_jpeg:
            # Image FIRST with a cache breakpoint on it: system + image is the
            # exact prefix prewarm_screen() already sent, so it's read from
            # the cache and only the text after it is new.
            content = [
                self._screen_block(screen_jpeg),
                {"type": "text", "text": f"{SCREEN_NOTE}\n\n{user_message}"},
            ]
        else:
            content = user_message

        with self._client.messages.stream(
            model=model,
            max_tokens=self.cfg.max_tokens,
            system=system,
            messages=[{"role": "user", "content": content}],
            output_config={"effort": self.cfg.effort},
        ) as stream:
            for text in stream.text_stream:
                yield text

    def prewarm_screen(self, jpeg: bytes) -> None:
        """
        Read a screenshot into the prompt cache ahead of the question (see
        pipeline/screen_context.py). Same model, system blocks, image block and
        effort as stream_answer, so the answer's prefix matches exactly.
        """
        if not self._resume_text:
            return
        kwargs = dict(
            model=self.cfg.model,
            system=self._build_system_blocks(),
            messages=[{"role": "user", "content": [
                self._screen_block(jpeg),
                {"type": "text", "text": "Screen update — no reply needed."},
            ]}],
            output_config={"effort": self.cfg.effort},
        )
        try:
            self._client.messages.create(max_tokens=self._prewarm_max_tokens, **kwargs)
        except anthropic.BadRequestError:
            if self._prewarm_max_tokens != 0:
                raise
            self._prewarm_max_tokens = 1
            self._client.messages.create(max_tokens=1, **kwargs)

    @staticmethod
    def _screen_block(jpeg: bytes) -> dict:
        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": base64.standard_b64encode(jpeg).decode("ascii"),
            },
            "cache_control": {"type": "ephemeral"},
        }

    # ── internals ────────────────────────────────────────────────────────────
    def _build_system_blocks(self) -> list[dict]:
        # Render order is tools → system → messages. Stable content first, then
        # the cached resume+role block, then nothing volatile in system.
        role_block = (
            f"<target_role>\n{self.cfg.job_title or '(not specified)'}\n\n"
            f"Job description:\n{self.cfg.job_description or '(not specified)'}\n"
            f"</target_role>"
        )
        resume_block = f"<candidate_resume>\n{self._resume_text}\n</candidate_resume>"
        personal_block = notes_block(self.cfg.personal_context)

        return [
            {"type": "text", "text": SYSTEM_RULES},
            {
                "type": "text",
                "text": f"{role_block}\n\n{resume_block}{personal_block}",
                "cache_control": {"type": "ephemeral"},
            },
        ]

    def _build_user_message(self, turns: Sequence[Turn], *, style_hint: str = "", summary: str = "") -> str:
        if not turns:
            return "Provide a brief self-introduction in the candidate's voice based on the resume."

        # Full conversation, oldest first (the controller already trims only
        # what's been folded into `summary`; everything else is sent verbatim).
        lines = []
        for t in turns:
            label = "INTERVIEWER" if t.speaker == "interviewer" else "CANDIDATE"
            lines.append(f"[{label}] {t.text.strip()}")

        transcript = "\n".join(lines)
        hint = f"\n\nStyle override for this answer: {style_hint}." if style_hint else ""
        summary_block = (
            f"Summary of the interview before the excerpt below:\n{summary}\n\n" if summary else ""
        )

        return (
            f"{summary_block}"
            f"Conversation so far:\n\n{transcript}\n\n"
            "Answer the LAST interviewer turn above. If the candidate has already started "
            "speaking in response, continue from where they left off; otherwise produce "
            f"the full answer.{hint}"
        )
