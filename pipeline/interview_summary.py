"""
End-of-interview summary: what was asked, what the candidate answered, how
each answer went, follow-ups and next steps, and what to work on — saved as a
Markdown file (with the verdict and the full transcript) so it can be reread
after the interview.

Files live in ~/.interview_assistant/summaries/, one per interview, named
"<date> <time> <role>.md".
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

from config import CONFIG_DIR
from pipeline.evaluation import InterviewEvaluation, format_transcript
from pipeline.types import Turn

SUMMARIES_DIR = CONFIG_DIR / "summaries"

ASSESSMENTS = ("strong", "ok", "weak", "unanswered")
_ASSESSMENT_LABEL = {"strong": "Strong", "ok": "OK", "weak": "Weak", "unanswered": "Not answered"}

# Structured output — same JSON-schema subset both providers accept in strict
# mode (every property required, no extra properties).
SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {
        "overview": {
            "type": "string",
            "description": "3-5 sentences: what kind of interview it was, what it focused on, and how it went overall.",
        },
        "company": {
            "type": "string",
            "description": "The hiring company if anyone named it, else an empty string.",
        },
        "interviewers": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Interviewer names and/or roles mentioned in the conversation. Empty if none.",
        },
        "questions": {
            "type": "array",
            "description": "Every substantive question the interviewer asked, in order. Merge a question that was split across several lines; skip small talk.",
            "items": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "The question, cleaned up into one clear sentence."},
                    "answer_summary": {"type": "string", "description": "1-3 sentences: what the candidate ACTUALLY said (from the CANDIDATE lines), not what they should have said."},
                    "assessment": {"type": "string", "enum": list(ASSESSMENTS)},
                    "note": {"type": "string", "description": "One short sentence: what made it strong, or what was missing / how to answer it better."},
                },
                "required": ["question", "answer_summary", "assessment", "note"],
                "additionalProperties": False,
            },
        },
        "topics": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Technical and non-technical topics covered (e.g. 'Django ORM query optimisation', 'conflict with a teammate').",
        },
        "candidate_follow_ups": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Things the candidate promised to do or send (e.g. 'send GitHub link'). Empty if none.",
        },
        "interviewer_next_steps": {
            "type": "array",
            "items": {"type": "string"},
            "description": "What the interviewer said about next steps, timeline or the process. Empty if nothing was said.",
        },
        "candidate_questions": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Questions the candidate asked the interviewer, each with the gist of the reply. Empty if none.",
        },
        "improve": {
            "type": "array",
            "items": {"type": "string"},
            "description": "3-6 concrete things to do better or study before the next round, most important first.",
        },
    },
    "required": [
        "overview", "company", "interviewers", "questions", "topics",
        "candidate_follow_ups", "interviewer_next_steps", "candidate_questions", "improve",
    ],
    "additionalProperties": False,
}

SUMMARY_USER_PROMPT = """Write a detailed summary of the job interview transcript below, for the CANDIDATE to reread afterwards and prepare for the next round. The candidate's resume and the target role are in the system prompt.

Rules:
- Work only from the transcript. Never invent names, companies, numbers or next steps that weren't said; use an empty string / empty list when something wasn't mentioned.
- The transcript comes from live speech recognition: expect misheard words, split sentences and occasional lines attributed to the wrong speaker. Read through that sensibly.
- For each question, summarise what the candidate actually said, then judge it honestly against what a strong answer for this role would include.
- Write plainly, in the second person where it reads naturally ("you explained…").

Output ONLY valid JSON matching the schema.

INTERVIEW TRANSCRIPT:
─────────────────────────────────────────────────────
{transcript}
─────────────────────────────────────────────────────"""


@dataclass
class InterviewSummary:
    overview: str = ""
    company: str = ""
    interviewers: list[str] = field(default_factory=list)
    questions: list[dict] = field(default_factory=list)
    topics: list[str] = field(default_factory=list)
    candidate_follow_ups: list[str] = field(default_factory=list)
    interviewer_next_steps: list[str] = field(default_factory=list)
    candidate_questions: list[str] = field(default_factory=list)
    improve: list[str] = field(default_factory=list)
    error: str = ""

    @classmethod
    def from_json(cls, data: dict) -> "InterviewSummary":
        def strs(key):
            return [str(x).strip() for x in (data.get(key) or []) if str(x).strip()]

        questions = []
        for q in data.get("questions") or []:
            if not isinstance(q, dict):
                continue
            a = str(q.get("assessment", "")).lower()
            questions.append({
                "question": str(q.get("question", "")).strip(),
                "answer_summary": str(q.get("answer_summary", "")).strip(),
                "assessment": a if a in ASSESSMENTS else "ok",
                "note": str(q.get("note", "")).strip(),
            })
        return cls(
            overview=str(data.get("overview", "")).strip(),
            company=str(data.get("company", "")).strip(),
            interviewers=strs("interviewers"),
            questions=questions,
            topics=strs("topics"),
            candidate_follow_ups=strs("candidate_follow_ups"),
            interviewer_next_steps=strs("interviewer_next_steps"),
            candidate_questions=strs("candidate_questions"),
            improve=strs("improve"),
        )


def build_summary_prompt(turns: Sequence[Turn]) -> Optional[str]:
    """The user message for the summary call, or None if there's nothing to summarise."""
    transcript = format_transcript(turns)
    if not transcript.strip():
        return None
    return SUMMARY_USER_PROMPT.format(transcript=transcript)


# ── Markdown file ────────────────────────────────────────────────────────
def _fmt_duration(seconds: float) -> str:
    m = int(max(0, seconds) // 60)
    return f"{m // 60} h {m % 60} min" if m >= 60 else f"{m} min"


def _bullets(items: Sequence[str]) -> str:
    return "\n".join(f"- {s}" for s in items)


def render_markdown(
    *,
    started_at: float,
    ended_at: float,
    role: str,
    turns: Sequence[Turn],
    summary: Optional[InterviewSummary],
    evaluation: Optional[InterviewEvaluation],
) -> str:
    title_role = role.strip() or "Interview"
    when = time.strftime("%A %d %B %Y, %H:%M", time.localtime(started_at))
    out: list[str] = [f"# {title_role}", ""]
    facts = [f"**When:** {when}", f"**Length:** {_fmt_duration(ended_at - started_at)}"]
    if summary and summary.company:
        facts.append(f"**Company:** {summary.company}")
    if summary and summary.interviewers:
        facts.append(f"**Interviewer:** {', '.join(summary.interviewers)}")
    if evaluation and not evaluation.error:
        facts.append(f"**Verdict:** {InterviewEvaluation.label_for_verdict(evaluation.verdict)} "
                     f"({evaluation.score}/100)")
    out += ["  \n".join(facts), ""]

    if summary is None or summary.error:
        out += ["## Summary", "",
                f"_The summary could not be written: {summary.error if summary else 'not available'}. "
                f"The full transcript is below._", ""]
    else:
        if summary.overview:
            out += ["## Overview", "", summary.overview, ""]
        if summary.questions:
            out += ["## Questions and your answers", ""]
            for i, q in enumerate(summary.questions, 1):
                label = _ASSESSMENT_LABEL.get(q["assessment"], q["assessment"])
                out.append(f"**{i}. {q['question']}** — _{label}_  ")
                if q["answer_summary"]:
                    out.append(f"You said: {q['answer_summary']}  ")
                if q["note"]:
                    out.append(f"Note: {q['note']}")
                out.append("")
        for heading, items in (
            ("Topics covered", summary.topics),
            ("What you promised to follow up on", summary.candidate_follow_ups),
            ("Next steps they mentioned", summary.interviewer_next_steps),
            ("Questions you asked them", summary.candidate_questions),
            ("To improve before the next round", summary.improve),
        ):
            if items:
                out += [f"## {heading}", "", _bullets(items), ""]

    if evaluation and not evaluation.error:
        out += ["## Verdict", "", f"**{InterviewEvaluation.label_for_verdict(evaluation.verdict)} — "
                f"{evaluation.score}/100.** {evaluation.summary}", ""]
        if evaluation.strengths:
            out += ["**Strengths**", "", _bullets(evaluation.strengths), ""]
        if evaluation.concerns:
            out += ["**Concerns**", "", _bullets(evaluation.concerns), ""]
        for m in evaluation.specific_moments:
            quote, comment = str(m.get("quote", "")).strip(), str(m.get("comment", "")).strip()
            if quote:
                out += [f"> \"{quote}\"", ">", f"> {comment}", ""]

    out += ["## Full transcript", ""]
    if not turns:
        out.append("_Nothing was transcribed._")
    for t in turns:
        # Wall-clock seconds; anything else (an engine's stream-relative time)
        # would print as 1970, so leave the time off instead.
        stamp = f"`{time.strftime('%H:%M:%S', time.localtime(t.ts))}` " if t.ts > 1e9 else ""
        who = "Interviewer" if t.speaker == "interviewer" else "You"
        out.append(f"{stamp}**{who}:** {t.text.strip()}  ")
    out.append("")
    return "\n".join(out)


def save_summary(markdown: str, *, started_at: float, role: str,
                 folder: Path = SUMMARIES_DIR) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    safe_role = re.sub(r'[\\/:*?"<>|\s]+', " ", role).strip(" .")[:60].strip() or "Interview"
    base = f"{time.strftime('%Y-%m-%d %H-%M', time.localtime(started_at))} {safe_role}"
    path = folder / f"{base}.md"
    n = 2
    while path.exists():
        path = folder / f"{base} ({n}).md"
        n += 1
    path.write_text(markdown, encoding="utf-8")
    return path


def list_summaries(folder: Path = SUMMARIES_DIR) -> list[Path]:
    """Saved summaries, newest first."""
    try:
        return sorted(folder.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return []
