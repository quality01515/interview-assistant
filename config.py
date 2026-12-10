"""
Configuration for AetherStack Interview Assistant.

Reads from environment variables first, then ~/.interview_assistant/config.json.
(Config directory name stays as `.interview_assistant` to preserve continuity
for existing installs — only the human-visible brand changed.)
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path


CONFIG_DIR = Path.home() / ".interview_assistant"
CONFIG_PATH = CONFIG_DIR / "config.json"

# save() writes EVERY field, so an existing config.json pins whatever defaults
# were current when it was first saved. When a saved value is exactly a
# previous release's default, upgrade it to the current default on load; a
# value the user picked themselves is left alone.
_SUPERSEDED_DEFAULTS: dict[str, set] = {
    "model": {"claude-opus-4-7"},
    "deep_model": {"claude-opus-4-7"},
    "openai_model": {"gpt-4o-mini"},
    "openai_deep_model": {"gpt-4o"},
    "max_tokens": {768},
    "context_token_budget": {6000},
}


@dataclass
class Config:
    # ── Licensing / trial ─────────────────────────────────────────────────────
    # Timestamp of the first time the app launched (seconds since epoch).
    # Drives the 30-day trial counter. 0 means "this is the first run".
    first_run_at: float = 0.0
    # If non-empty AND valid, the trial gate is skipped permanently.
    license_key: str = ""

    # ── Provider ──────────────────────────────────────────────────────────────
    provider: str = "anthropic"              # "anthropic" or "openai"
    # Backstop cap on a single live answer. The SYSTEM_RULES prompt
    # (pipeline/answer_style.py) is what actually shapes answer length; this
    # just prevents a runaway. The default models are reasoning models whose
    # thinking tokens count toward this cap, so it needs room for the thinking
    # AND the answer — too small a cap cuts answers off mid-sentence.
    max_tokens: int = 4096

    # ── Anthropic ─────────────────────────────────────────────────────────────
    # Claude Opus 5.5 always thinks; `effort` controls how much (and therefore
    # time-to-first-token). "low" keeps live answers fast; the Deeper button
    # and the end-of-interview assessment think harder.
    anthropic_api_key: str = ""
    model: str = "claude-opus-5-5"          # live answers
    deep_model: str = "claude-opus-5-5"     # "Deeper" button, verdict, summary
    effort: str = "low"                      # live answers: low | medium | high | xhigh | max
    deep_effort: str = "medium"              # "Deeper" button

    # ── OpenAI ────────────────────────────────────────────────────────────────
    # GPT-6.1 Terra is OpenAI's fast model; "none" skips reasoning for the
    # lowest latency. GPT-6.1 Sol is the stronger model used for Deeper.
    # Set an effort to "" if you switch to a non-reasoning model.
    openai_api_key: str = ""
    openai_model: str = "gpt-6.1-terra"      # live answers
    openai_deep_model: str = "gpt-6.1-sol"   # "Deeper" button, verdict, summary
    openai_effort: str = "none"              # terra: none | low | medium | high | xhigh | max
    openai_deep_effort: str = "medium"       # sol:   low | medium | high | xhigh | max

    # ── STT ───────────────────────────────────────────────────────────────────
    # "deepgram"   = cloud streaming (lowest latency + server-side diarization,
    #                which is what makes helper-laptop-acoustic speaker
    #                attribution work well; requires an API key + internet).
    # "whispercpp" = pywhispercpp on-device streaming (CPU-friendly, no key, but
    #                NO speaker tags — helper mode then leans on the weaker local
    #                voice clustering).
    # Default is "deepgram"; with no API key it transparently falls back to
    # whisper.cpp at runtime (see pipeline.stt_engines.effective_stt_engine),
    # so a keyless install still works. Legacy "batch"/faster-whisper was removed
    # in the slim-down — any saved "batch" config is migrated to whispercpp.
    stt_engine: str = "deepgram"
    deepgram_api_key: str = ""
    deepgram_model: str = "nova-3"           # nova-3 is current best for english
    # base.en is ~3x faster than small.en on CPU with only a small accuracy
    # drop for native-English speech — good live-interview tradeoff. Drop to
    # tiny.en if you need maximum speed (5x faster than small.en) or bump to
    # small.en/medium.en if you have a fast CPU or a GPU.
    whisper_model: str = "base.en"           # tiny.en, base.en, small.en, medium.en, large-v3
    whisper_device: str = "cpu"              # "cpu" or "cuda" — auto-detect requires CUDA DLLs even on no-GPU machines
    whisper_compute: str = "int8"            # int8 (CPU), float16 (GPU), float32

    # ── Audio ─────────────────────────────────────────────────────────────────
    sample_rate: int = 16000
    chunk_ms: int = 30
    mic_device_index: int | None = None       # PyAudio input device index; None = default mic
    loopback_device_index: int | None = None  # Loopback device index (WASAPI on Windows, virtual audio on macOS)

    # ── Network audio (helper-network mode) ───────────────────────────────────
    # When mode == MODE_HELPER_NETWORK, the receiver connects to the sender
    # app running on the interview computer over a plain WebSocket. Filled in
    # by the NetworkConnectDialog at startup and persisted for next launch.
    network_host: str = ""
    network_port: int = 8765

    # ── Screen mode (same-laptop mode; in helper-network mode the Sender has
    # its own copy of these in sender_config.json) ────────────────────────────
    screen_index: int = 0                     # which monitor to read (0 = first)
    screen_hotkey_on: str = "Ctrl+Shift+Q"    # system-wide, Windows only
    screen_hotkey_off: str = "Ctrl+Shift+A"

    # ── VAD ───────────────────────────────────────────────────────────────────
    vad_silence_ms: int = 800                # silence to close a speech segment
    vad_min_speech_ms: int = 500             # discard back-channel "yeah", "mhm"
    # Silero-vad output probability threshold for "this window is speech".
    # 0.5 is the model default and works well for direct-mic audio. Lower it
    # to ~0.35 if you're capturing acoustically (helper-laptop mode, talking
    # across a desk) and quiet speech gets missed.
    vad_threshold: float = 0.35

    # ── Mic noise gate (same-laptop / helper-network) ─────────────────────────
    # The mic should carry only the candidate, who speaks directly into it.
    # The interviewer's audio leaks in acoustically at much lower volume; a
    # finalized "candidate" utterance whose PEAK level (loudest ~100 ms window)
    # is below this floor is treated as that bleed and dropped. Peak — not mean
    # — because Deepgram's buffer can accumulate long silences that dilute a
    # mean, wrongly dropping real speech. Faint bleed peaks stay low (a few
    # hundred); real speech peaks reach the thousands. Lower it if your own
    # speech gets dropped; raise it if faint interviewer bleed still slips in.
    mic_gate_rms: int = 600

    # ── Diarization (single-mic mode) ─────────────────────────────────────────
    auto_label_min_utterances: int = 3       # turns to observe per cluster before locking labels

    # Optional pre-enrolled voice embedding. When present, helper-laptop mode
    # uses anchor-based speaker recognition (instant, no warmup) instead of
    # behavioural auto-labeling. List of 256 floats produced by VoiceEnroll.
    candidate_voice_embedding: list[float] = field(default_factory=list)

    # ── Question detection ────────────────────────────────────────────────────
    question_silence_ms: int = 1200          # interviewer-finished-talking heuristic (silence-net trigger)

    # ── Conversation context ──────────────────────────────────────────────────
    # The WHOLE conversation is sent verbatim on every answer — a full interview
    # fits comfortably in the model's context, and the resume/role prefix is
    # prompt-cached. Compression is only a safety valve for marathon sessions:
    # once the verbatim transcript exceeds `context_token_budget` tokens, the
    # OLDEST turns are folded into a running summary (pipeline/context_summary.py),
    # always leaving at least `min_verbatim_turns` recent turns verbatim.
    # (Token count is a cheap len//4 estimate — no tokenizer dependency.)
    # 20000 ≈ 1.5-2 hours of talk: a normal interview stays fully verbatim, so
    # every earlier claim is in front of the model word for word.
    context_token_budget: int = 20000
    min_verbatim_turns: int = 12

    # ── UI ────────────────────────────────────────────────────────────────────
    answer_font_size: int = 16               # pixels; the A− / A+ buttons persist here
    transcript_collapsed: bool = False
    # Last resume file loaded via Setup. Auto-loaded on next launch if the file
    # still exists — saves the user from repicking the same PDF every session.
    resume_path: str = ""
    # Persisted main-window size. Restored (clamped to the screen) on launch and
    # saved on close, so the height you set sticks between sessions. Kept as a
    # fallback for first launch / when window_geometry is missing or invalid.
    window_width: int = 1280
    window_height: int = 760
    # Full Qt geometry blob (QWidget.saveGeometry, base64). Unlike width/height
    # it also preserves the window POSITION, the maximized state, and the
    # pre-maximize "normal" geometry — so closing while maximized restores a
    # maximized window whose un-maximize returns to the original size/place.
    window_geometry: str = ""

    # ── Interview metadata (filled in by the UI before "Start") ───────────────
    # Persisted so the setup screen restores the last session's resume/role
    # instead of starting blank every launch.
    resume_text: str = ""
    resume_filename: str = ""        # display-only, for the "Restored: ..." label
    job_title: str = ""
    job_description: str = ""
    # Personal context the resume doesn't cover — salary expectations, start date,
    # hobbies, work-style preferences, anything else the LLM should know about
    # the candidate. Fed into the system prompt alongside the resume.
    personal_context: str = ""

    def __post_init__(self) -> None:
        self._apply_env()

    def _apply_env(self) -> None:
        a_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if a_key:
            self.anthropic_api_key = a_key
        o_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if o_key:
            self.openai_api_key = o_key
        d_key = os.environ.get("DEEPGRAM_API_KEY", "").strip()
        if d_key:
            self.deepgram_api_key = d_key

    # ── persistence ───────────────────────────────────────────────────────────
    @classmethod
    def load(cls) -> "Config":
        cfg = cls()
        if CONFIG_PATH.exists():
            try:
                data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
                for k, v in data.items():
                    if not hasattr(cfg, k):
                        continue
                    if v in _SUPERSEDED_DEFAULTS.get(k, ()):
                        continue  # keep the current default
                    setattr(cfg, k, v)
            except (json.JSONDecodeError, OSError):
                pass
        # Env vars always win over the config file
        cfg._apply_env()
        return cfg

    def save(self) -> None:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        # Don't persist a key to disk if it came from the environment
        data = asdict(self)
        if os.environ.get("ANTHROPIC_API_KEY", "").strip():
            data["anthropic_api_key"] = ""
        if os.environ.get("OPENAI_API_KEY", "").strip():
            data["openai_api_key"] = ""
        if os.environ.get("DEEPGRAM_API_KEY", "").strip():
            data["deepgram_api_key"] = ""
        CONFIG_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")

    # ── helpers ───────────────────────────────────────────────────────────────
    def active_api_key(self) -> str:
        return self.openai_api_key if self.provider == "openai" else self.anthropic_api_key
