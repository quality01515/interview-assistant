# AetherStack Interview Assistant

Live interview helper. Load your resume, click **Start interview**, the app listens to the conversation and Claude streams suggested answers in your voice on screen.

## Two modes

| Mode | What it captures | When to use |
|---|---|---|
| **Same laptop** | Mic + WASAPI loopback (system audio) — both digitally clean | You run the interview AND the assistant on one machine. Hide the assistant window from any screen share. |
| **Helper laptop** (recommended) | Single microphone — hears the candidate directly and the interviewer through the interview-computer's speakers | A second laptop sits next to the interview computer. Nothing is installed on the interview computer. |

The mode picker appears on launch. Speaker detection is automatic in both modes — no enrollment, no calibration.

## LLM provider

Pick **Anthropic Claude** or **OpenAI GPT** in the first-launch dialog. Both SDKs are bundled in the .exe; you only need the API key for whichever you choose. The provider preference and key are persisted to `%USERPROFILE%\.interview_assistant\config.json` so you only do this once.

Defaults:
- **Anthropic**: `claude-opus-5-5`, effort `low` for live answers; `medium` for the Deeper button, `high` for the verdict
- **OpenAI**: `gpt-6.1-terra` (reasoning `none`, fastest) for live answers; `gpt-6.1-sol` for Deeper, the verdict and the summary

Saved settings that still name an older default model (`claude-opus-4-7`, `gpt-4o-mini`, `gpt-4o`) are upgraded automatically on launch; a model you chose yourself is kept.

Change models any time by editing the config file.

## Install (Windows)

```powershell
cd "C:\repositories\interview assistant"
python -m venv .venv
.venv\Scripts\Activate.ps1
.\install.ps1
```

(`install.ps1` runs `pip install -r requirements.txt` and then installs `resemblyzer` with `--no-deps` to avoid pulling in `webrtcvad`, which has no Windows wheel and requires MSVC build tools. The webrtcvad code path inside resemblyzer is never reached by this app.)

Set your API key — **either** Anthropic Claude **or** OpenAI GPT. You pick the provider in the app's first-launch dialog, so just paste it there. (Optionally you can also export it as an env var, which the app will pick up automatically.)

```powershell
$env:ANTHROPIC_API_KEY = "sk-ant-..."   # for Claude
# or
$env:OPENAI_API_KEY = "sk-..."          # for GPT
```

## Run (from source — no build needed while developing)

```powershell
.\run.bat
```

(equivalent to `python app.py`). The companion Sender app (helper-network mode) has its own `.\run_sender.bat`. Both run straight from source — no PyInstaller step required to test a change.

## Build a distributable `.exe`

```powershell
.\build.bat
```

(equivalent to `pyinstaller --noconfirm app.spec`). `.\build_sender.bat` builds the Sender app from `sender.spec`.

Output: `dist\aetherstack-interview-assistant\` (onedir build, no Python install needed to run).

First launch of the .exe takes ~10–20 s while it extracts to a temp dir; subsequent launches are faster. Model weights (Whisper, silero-vad, Resemblyzer) are still downloaded to the user's home dir on first use — they are not bundled.

1. Pick a mode.
2. Load your resume (PDF / DOCX / TXT) and optionally paste the job description.
3. In same-laptop mode, click **Audio devices…** if the interviewer is coming through a non-default speaker/headset.
4. Click **Start interview**.
5. Watch the live transcript on the left and the suggested answer on the right.

Answers are written for human interviewers (recruiters, HR and hiring managers): warm and conversational, with short real stories for behavioral questions, and aimed at what the interviewer is screening for — the job description's key requirements, ownership, results, teamwork, motivation for this role. **Paste the job description** — the answers lean on it — and use **Interview notes and personal context** for the basics of this interview (company, product, interviewer, which round, what the recruiter said) plus salary, notice period, location and similar — the answers and the summary use all of it. Facts always come from your resume; nothing is invented. The rules live in `pipeline/answer_style.py`.

### During the interview

| Button / Key | Effect |
|---|---|
| **Ctrl + Space** | Force an answer for the latest interviewer turn |
| **Regenerate** | Same as Ctrl+Space |
| **Shorter** | Re-answer in 2 sentences max |
| **More technical** | Re-answer with concrete technical detail |
| **Deeper (Opus)** | Re-answer with the deep model at higher effort (slower, richer) |
| **Stop** | Stop listening and tear down audio |
| **Ctrl + Shift + Q** | Screen mode ON — answers use the question **and** what's on your screen |
| **Ctrl + Shift + A** | Screen mode off — voice-only answers, as before |

### Screen mode

For interviews where you share your screen and the interviewer asks about it ("what does line 30 do?", "how would you fix this bug?").

- **Helper laptop — network:** press the keys on the **interview computer** (the Sender owns them, system-wide, Windows). The Sender's tray icon turns **orange** while screen mode is on; the tray menu has the same on/off switch. The assistant shows **Screen: ON** with when the screen last changed, and its **Turn on / Turn off** button switches the Sender remotely.
- **Same laptop:** the assistant reads its own computer's screen; the keys work system-wide on Windows (on macOS, in the assistant window).
- **Helper laptop (one mic):** not available — there is no connection to the interview computer.

Speed: while it's on, the screen is checked about once a second and a picture (≤1568 px JPEG, ~100 KB) is sent only when it changed. Once it has been still for 1.5 s, the assistant has the AI **pre-read** it into the prompt cache (shown as "read ✓"), so the answer only has to read the new question — about as fast as a voice-only answer. Each pre-read costs roughly a cent with Claude. The assistant shows how long each answer took to start ("first words after 1.3 s"), and `qa_log.txt` records it per answer.

Screen mode always starts **off**, nothing is captured while it's off, and while it's on everything visible on the chosen screen goes to your AI provider — close anything private first. The Sender's **Settings…** pick which monitor to read and let you change the two keys (if another program already uses one, the tray menu says so).

### After the interview: verdict and summary

Click **End interview**. The verdict (hireability score, strengths, concerns) shows first, as before; the **Summary** tab fills in 10-40 s later with:

- overview — date, length, role, company and interviewer if they were mentioned
- every question in order, what you answered, and a Strong / OK / Weak / Not answered note
- topics covered, what you promised to follow up on, next steps they mentioned, questions you asked
- what to improve before the next round, the verdict, and the **full transcript**

It is saved automatically as a Markdown file in `~/.interview_assistant/summaries/` (`2026-12-08 14-30 Senior Backend Engineer.md`), even if you close the window before it finishes. Use **Open file**, **Copy summary** or **Open summaries folder**, and **Past interviews…** on the setup screen to reread earlier ones. The summary is one extra call to the deep model (a few cents); it runs alongside the verdict, so the verdict doesn't arrive any later.

## How it works

```
audio source → silero VAD → faster-whisper STT
                                    │
                          ┌─────────┴─────────┐
                          │ same-laptop:      │ helper-laptop:
                          │   speaker known   │   Resemblyzer diarize
                          │   from stream     │   + AutoLabeler scores
                          │                   │     question-rate, length,
                          │                   │     first-to-speak → labels
                          └─────────┬─────────┘
                                    ▼
                          rolling transcript
                                    │
                          question detector ──► Claude (cached resume
                                                       + rolling Q&A,
                                                       streaming)
                                    │
                                    ▼
                                  UI
```

Resume + job role are sent in a single cached system block — first answer pays the cache-write premium, every subsequent answer reads from cache at ~10% input cost and ~50% lower TTFT.

## Config

Edit `~/.interview_assistant/config.json` after first run (or just change defaults in [config.py](config.py)):

```jsonc
{
  "model": "claude-opus-4-7",          // switch to "claude-sonnet-4-6" for lower latency
  "deep_model": "claude-opus-4-7",
  "effort": "low",                      // low | medium | high | max — keeps live answers fast
  "whisper_model": "small.en",          // tiny.en / base.en / small.en / medium.en / large-v3
  "whisper_compute": "int8",            // int8 (CPU) / float16 (GPU) / float32
  "mic_device_index": null,              // null = default microphone
  "loopback_device_index": null,         // null = default Windows output loopback
  "vad_silence_ms": 1200,
  "question_silence_ms": 2500
}
```

## Helper-laptop setup tips

- Place the helper-laptop mic where it can clearly pick up both the candidate (across the desk) and the interview computer's speakers.
- The interview computer must use **speakers, not headphones** — otherwise the helper can't hear the interviewer.
- Quality upgrade: run a 3.5 mm cable from the interview computer's headphone-out into the helper's line-in. Then switch to **same-laptop mode** (it'll use that as the loopback equivalent), which gives you clean dual streams without diarization.

## Repo layout

```
audio/
  source.py        # AudioSource abstract base
  dual_stream.py   # same-laptop: mic + WASAPI loopback
  single_mic.py    # helper-laptop: single mic
  diarizer.py      # Resemblyzer-based online speaker embedding + clustering
  auto_labeler.py  # cluster ID → "candidate" / "interviewer"
  _pcm.py          # mono / 16k / int16 conversion
pipeline/
  vad.py           # silero-vad segmenter (per-speaker)
  stt.py           # faster-whisper wrapper
  transcript.py    # thread-safe rolling history
  question_detector.py
  types.py         # Turn
ui/
  main_window.py
  mode_picker.py
  setup_view.py
  interview_view.py
  style.py
app.py             # main entry point — wires everything together
claude_client.py   # streaming, prompt-cached resume + role
resume_loader.py   # PDF / DOCX / TXT
config.py
smoke_test.py      # offline tests (transcript / question detector / auto labeler)
```

The old OCR-based files (`server.py`, `client.py`, `rendezvous_server.py`) are unrelated to this app — leave or remove them as you prefer.

## What's not built (yet)

- TTS (read the answer into an earbud).
- The "type the answer into a chat field" path from the old `client.py` — could be added back as an optional sink.
- Tunnel/rendezvous for a true two-machine helper setup (the current helper-laptop mode is single-process and doesn't need it).
