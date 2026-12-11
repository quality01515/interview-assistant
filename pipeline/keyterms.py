"""
Names and technical terms to bias live transcription toward.

Speech-to-text mishears product names, company names and tech jargon
("LiveKey" for LiveKit, "SIEM" for SIM, "Versa" for Vercel). Those misheard
words then land in the transcript the AI reads, in the end-of-interview
summary, and in any recording an interviewer reviews. Deepgram Nova-3 accepts
"keyterms" — a list of words to listen for — so we pull them from the text
the candidate already gave us: the interview notes, the job title and
description, and the resume.

Pure text heuristics, no model: words with internal capitals or digits
(TypeScript, ElevenLabs, eSIM, Next.js, GPT-4), acronyms (AWS, MCP), and runs
of capitalised words that aren't sentence starters (Senior Sidekick, Fluke).
"""
from __future__ import annotations

import re

# Nova-3 accepts up to 100 keyterms per request (and ~500 tokens in total);
# stay well under both so the connection URL stays short.
MAX_KEYTERMS = 80

# Capitalised words that are everywhere in resumes and job ads and would only
# dilute the list.
_COMMON = {
    "a", "an", "and", "as", "at", "by", "for", "from", "in", "of", "on", "or", "the", "to",
    "with", "i", "my", "we", "our", "you", "your", "it", "is", "are", "was", "were", "be",
    "this", "that", "these", "those", "who", "what", "when", "where", "why", "how",
    "senior", "junior", "lead", "principal", "staff", "engineer", "engineering", "developer",
    "software", "full", "stack", "frontend", "backend", "manager", "team", "teams", "role",
    "experience", "skills", "education", "summary", "profile", "projects", "project",
    "responsibilities", "requirements", "about", "work", "worked", "working", "built",
    "led", "developed", "designed", "implemented", "company", "present", "current",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "jan", "feb", "mar", "apr", "jun",
    "jul", "aug", "sep", "sept", "oct", "nov", "dec", "university", "bachelor", "master",
    "degree", "remote", "hybrid", "salary", "start", "notice", "company", "interviewer",
    "recruiter", "said", "emphasise", "emphasize", "native", "language", "hobbies",
    "key", "nice", "have", "must", "strong", "excellent", "ability", "knowledge",
    "years", "year", "e.g", "etc", "inc", "ltd", "llc", "corp",
    "tools", "product", "products", "skills", "technologies", "tech", "stack", "platform",
}

_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9.+#\-]*[A-Za-z0-9+#]|[A-Za-z]")


def _is_distinctive(word: str) -> bool:
    """TypeScript, eSIM, Next.js, GPT-4, AWS, C# — but not 'Developed'."""
    if word.lower() in _COMMON:
        return False
    if len(word) < 2:
        return False
    inner = word[1:]
    return (
        any(c.isupper() for c in inner)            # TypeScript, eSIM, AWS
        or any(c.isdigit() for c in word)          # GPT-4, S3, nova-3
        or any(c in ".+#" for c in inner)          # Next.js, C++, C#
    )


def _capitalised_runs(text: str) -> list[str]:
    """Names: runs of Capitalised words ('Senior Sidekick', 'React Native',
    'Claude Code') and single capitalised words that aren't just a sentence
    starter ('using Python and Deepgram', 'Fluke - Telecom', 'Mozart: ...').
    Commas and other punctuation end a run, so 'Flutter, React' stays two."""
    out: list[str] = []
    for line in text.splitlines():
        line = re.sub(r"^\s*[-*•·]\s*", "", line)
        tokens = list(_TOKEN.finditer(line))
        run: list[tuple[str, bool]] = []    # (word, was at sentence start)

        def flush(next_char: str) -> None:
            if not run:
                return
            words = [w for w, _ in run]
            meaningful = [w for w in words if w.lower() not in _COMMON]
            if len(words) >= 2 and meaningful:
                out.append(" ".join(words[:3]))
            elif len(words) == 1 and meaningful:
                at_start = run[0][1]
                # A sentence-initial word counts only when it labels something
                # ("Fluke - Telecom", "Mozart: ...") — otherwise it's a verb
                # like "Built" or "Developed".
                if not at_start or next_char in (":", "-", "–", "—", "(", "|"):
                    out.append(words[0])
            run.clear()

        prev_end = 0
        for i, m in enumerate(tokens):
            w = m.group(0)
            gap = line[prev_end:m.start()]
            before = line[:m.start()].rstrip()
            at_start = not before or before[-1] in ".!?;"
            if run and gap.strip():               # punctuation between words
                flush(gap.strip()[:1])
            if w[0].isupper() and not _is_distinctive(w):
                run.append((w, at_start))
            else:
                flush(gap.strip()[:1] if gap.strip() else "")
            prev_end = m.end()
        flush(line[prev_end:].strip()[:1])
    return out


def extract_keyterms(*texts: str, limit: int = MAX_KEYTERMS) -> list[str]:
    """Keyterms from the given texts, most important text first (pass the
    notes before the resume). Order-preserving, de-duplicated
    case-insensitively, at most `limit` terms."""
    seen: set[str] = set()
    terms: list[str] = []

    def add(term: str) -> None:
        term = term.strip(" .,-")
        key = term.lower()
        if len(term) < 2 or key in seen or key in _COMMON:
            return
        seen.add(key)
        terms.append(term)

    for text in texts:
        if not text:
            continue
        for w in _TOKEN.findall(text):
            if _is_distinctive(w):
                add(w)
        for run in _capitalised_runs(text):
            add(run)
        if len(terms) >= limit:
            break
    return terms[:limit]
