"""
Deepgram cloud streaming STT backend.

Lowest-latency option in the app: words appear during speech (~200-300 ms
partial latency). Requires a Deepgram API key and an internet connection.

Per-speaker WebSocket connections: in same-laptop mode (DualStreamSource)
we open two — one for the mic and one for the loopback — so each stream
stays cleanly separated. In helper-laptop mode (SingleMicSource) there's
one connection and the diarizer assigns labels post-final.

Built against `deepgram-sdk` v7 (very different from v3):
  - DeepgramClient(api_key="...")            # keyword-only
  - client.listen.v1.connect(...) -> ctx-mgr yielding V1SocketClient
  - socket.send_media(bytes)
  - socket.send_finalize()                   # force partial -> final
  - socket.send_close_stream()
  - socket.on(EventType.MESSAGE, callback)
  - socket.start_listening()                  # blocks; runs in its own thread

Each speaker stream therefore needs its own worker thread holding the `with`
block open.
"""
from __future__ import annotations

import threading
import time
from typing import Callable, Optional

import numpy as np

from config import Config
from pipeline.stt_backend import STTBackend, STTEvent


# Stall watchdog. A WebSocket can stay "open" while Deepgram has stopped
# answering (network blip, server-side hiccup) — audio keeps being sent and
# nothing comes back, so that speaker silently vanishes from the transcript.
# If we've sent this much clearly audible audio and heard nothing back for this
# long, the stream is treated as dead and reopened.
STALL_LOUD_AUDIO_SEC = 6.0      # seconds of audible audio sent since the last reply
STALL_SILENCE_SEC = 12.0        # …with no message from Deepgram for this long
_LOUD_RMS = 500                 # int16 RMS; speech is ~1000-8000, room noise < 300


class _SpeakerStream:
    """One Deepgram WebSocket dedicated to one speaker (mic OR loopback OR None)."""

    def __init__(
        self,
        client,
        speaker: Optional[str],
        model: str,
        endpointing_ms: int,
        on_event: Callable[[STTEvent], None],
        get_pcm_buffer: Callable[[Optional[str]], bytes],
        clear_pcm_buffer: Callable[[Optional[str]], None],
        keyterms: Optional[list[str]] = None,
    ):
        self._client = client
        self._keyterms = list(keyterms or [])
        # Stall watchdog state (see STALL_* above).
        self._last_msg_at: float = time.time()
        self._loud_since_msg: float = 0.0
        self._speaker = speaker
        self._model = model
        self._endpointing_ms = endpointing_ms
        self._on_event = on_event
        self._get_pcm = get_pcm_buffer
        self._clear_pcm = clear_pcm_buffer
        self._socket = None
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._open_error: Optional[Exception] = None
        self._ts_start: float = time.time()
        # Deepgram emits per-segment text, not cumulative. When `is_final=True,
        # speech_final=False` fires mid-utterance (e.g. after a phrase break),
        # the segment is locked in. We accumulate those locked segments so the
        # transcript line keeps growing across the utterance, and only emit
        # OUR final when `speech_final=True` arrives.
        self._committed_segments: str = ""
        # Most-recent diarize speaker ID — Deepgram tags each word; we track
        # the dominant speaker for forwarding to the controller.
        self._last_diarize_speaker: Optional[str] = None
        # Per-phrase word groups, accumulated across is_final segments in
        # one utterance: [(speaker_tag, text_chunk), ...].
        self._final_word_groups: list[tuple[str, str]] = []
        # One-shot diarize health diagnostic — fires on the FIRST final.
        self._diarize_diag_emitted: bool = False

    def open(self, timeout: float = 8.0) -> bool:
        t = threading.Thread(target=self._run, daemon=True)
        t.start()
        self._ready.wait(timeout=timeout)
        return self._socket is not None

    def is_stalled(self) -> bool:
        """Lots of audible audio sent, nothing heard back for a while."""
        return (
            self._loud_since_msg >= STALL_LOUD_AUDIO_SEC
            and time.time() - self._last_msg_at >= STALL_SILENCE_SEC
        )

    def _on_message(self, msg) -> None:
        # Any reply at all proves the connection is alive.
        self._last_msg_at = time.time()
        self._loud_since_msg = 0.0
        # msg type can be ListenV1Results / Metadata / UtteranceEnd / SpeechStarted
        try:
            from deepgram.listen.v1.types.listen_v1results import ListenV1Results
            from deepgram.listen.v1.types.listen_v1utterance_end import ListenV1UtteranceEnd
        except Exception:
            return

        # UtteranceEnd: explicit "speaker is done" signal. More reliable than
        # speech_final flag — fires `utterance_end_ms` after the last word.
        if isinstance(msg, ListenV1UtteranceEnd):
            self._flush_as_final()
            return

        if not isinstance(msg, ListenV1Results):
            return
        try:
            alt = msg.channel.alternatives[0]
            text = (alt.transcript or "").strip()
            # Two different "final" flags in Deepgram:
            #   is_final     = this transcript SEGMENT won't change (phrase boundary)
            #   speech_final = the speaker has actually stopped talking
            speech_final = bool(getattr(msg, "speech_final", False))
            phrase_final = bool(getattr(msg, "is_final", False))
            # With diarize=True, each word carries a `speaker` field. Find
            # the dominant speaker in this segment so the controller can map
            # it to a candidate/interviewer label downstream. Also group
            # consecutive words by speaker so we can split mixed utterances.
            dominant_speaker: Optional[str] = None
            words = getattr(alt, "words", None) or []
            words_with_speaker = 0
            unique_speakers: set[str] = set()
            word_groups: list[tuple[str, list[str]]] = []
            if words:
                from collections import Counter
                speaker_counts: Counter = Counter()
                current_tag: Optional[str] = None
                current_words: list[str] = []
                for w in words:
                    spk = getattr(w, "speaker", None)
                    tag = str(spk) if spk is not None else None
                    word_text = (
                        getattr(w, "punctuated_word", None) or getattr(w, "word", "") or ""
                    )
                    if tag is not None:
                        words_with_speaker += 1
                        unique_speakers.add(tag)
                        speaker_counts[tag] += 1
                    if tag != current_tag:
                        if current_tag is not None and current_words:
                            word_groups.append((current_tag, list(current_words)))
                        current_tag = tag
                        current_words = [word_text] if word_text else []
                    else:
                        if word_text:
                            current_words.append(word_text)
                if current_tag is not None and current_words:
                    word_groups.append((current_tag, current_words))

                if speaker_counts:
                    dominant_speaker = speaker_counts.most_common(1)[0][0]

            if dominant_speaker is not None:
                self._last_diarize_speaker = dominant_speaker

            # One-shot diagnostic on the FIRST is_final to report whether
            # Deepgram is actually returning per-word speaker IDs.
            if (getattr(msg, "is_final", False) and not self._diarize_diag_emitted
                    and self._on_event):
                self._diarize_diag_emitted = True
                self._on_event(STTEvent(
                    text=(
                        f"[diarize debug] words={len(words)} "
                        f"with_speaker={words_with_speaker} "
                        f"unique_speakers={sorted(unique_speakers) or 'none'}"
                    ),
                    speaker="_status",
                    ts_start=time.time(), ts_end=time.time(),
                    is_final=True, pcm=None,
                ))

            # If this segment locked in (is_final), append its word_groups
            # to the per-utterance group buffer. Speech_final will use it.
            if getattr(msg, "is_final", False) and word_groups:
                for tag, ws in word_groups:
                    self._final_word_groups.append((tag, " ".join(ws)))
        except Exception:
            return

        # Build the cumulative text for the current utterance:
        # already-committed segments + current segment's text.
        cumulative = (self._committed_segments + " " + text).strip()
        if not cumulative:
            return

        if speech_final:
            # Speaker stopped — append and flush the cumulative text as a final.
            if text:
                self._committed_segments = (
                    self._committed_segments + " " + text
                ).strip()
            self._flush_as_final()
        elif phrase_final:
            # Segment locked in but speaker continues. Accumulate, then emit
            # the cumulative text as a partial so the UI shows growing text.
            if text:
                self._committed_segments = (
                    self._committed_segments + " " + text
                ).strip()
            self._on_event(STTEvent(
                text=self._committed_segments, speaker=self._speaker,
                ts_start=self._ts_start, ts_end=time.time(),
                is_final=False, pcm=None,
                diarize_speaker=self._last_diarize_speaker,
            ))
        else:
            # Pure interim partial — show committed + current in-progress text.
            self._on_event(STTEvent(
                text=cumulative, speaker=self._speaker,
                ts_start=self._ts_start, ts_end=time.time(),
                is_final=False, pcm=None,
                diarize_speaker=self._last_diarize_speaker,
            ))

    def _flush_as_final(self) -> None:
        """
        Emit the accumulated committed segments as a single final and reset.
        Called from either speech_final=True or UtteranceEnd, whichever
        arrives first.
        """
        text = self._committed_segments.strip()
        if not text:
            return
        pcm = self._get_pcm(self._speaker) or None
        self._clear_pcm(self._speaker)

        # If we captured per-word speaker IDs across the utterance, split into
        # per-speaker sub-utterances. Otherwise emit one final with the dominant.
        groups = self._final_word_groups
        self._final_word_groups = []

        if groups and len({g[0] for g in groups}) > 1:
            # Multiple speakers in this utterance — split into chunks.
            # We don't have per-word PCM slicing (the buffer is contiguous),
            # so attach the full pcm only to the LARGEST chunk (best chance
            # for anchor matching). Smaller chunks emit text-only.
            largest_idx = max(range(len(groups)), key=lambda i: len(groups[i][1]))
            for i, (tag, chunk_text) in enumerate(groups):
                if not chunk_text.strip():
                    continue
                self._on_event(STTEvent(
                    text=chunk_text.strip(), speaker=self._speaker,
                    ts_start=self._ts_start, ts_end=time.time(),
                    is_final=True,
                    pcm=(pcm if i == largest_idx else None),
                    diarize_speaker=tag,
                ))
        else:
            self._on_event(STTEvent(
                text=text, speaker=self._speaker,
                ts_start=self._ts_start, ts_end=time.time(),
                is_final=True, pcm=pcm,
                diarize_speaker=self._last_diarize_speaker,
            ))
        self._committed_segments = ""
        self._ts_start = time.time()

    def _on_error(self, err) -> None:
        # Best-effort: just notify the controller via a fake "_status" event
        try:
            self._on_event(STTEvent(
                text=f"[deepgram error] {err}", speaker="_status",
                ts_start=time.time(), ts_end=time.time(),
                is_final=True, pcm=None,
            ))
        except Exception:
            pass

    def _run(self) -> None:
        from deepgram.core.events import EventType
        try:
            # `endpointing` triggers `is_final=True` after this many ms of
            # silence (phrase boundary). Default 10 ms is way too eager — set
            # to ~300 ms so phrase-finals fire on real pauses, not breaths.
            # `utterance_end_ms` MUST be set (default off) for Deepgram to
            # ever fire `speech_final=True` or `UtteranceEnd` — that's the
            # signal we use to trigger Claude. Match it to our local
            # `vad_silence_ms` so the perceived "speaker is done" boundary
            # matches the other engines.
            # Deepgram-SDK v7 quirk: the flag params (interim_results,
            # diarize, smart_format, punctuate, vad_events) are typed as
            # Literal["true", "false"] | Any. The SDK serializes them straight
            # into the query string, and Python's `True` becomes "True" with
            # a capital T — which the Deepgram server treats as invalid and
            # silently DISABLES the flag. Pass lowercase strings to actually
            # turn these on.
            ctx = self._client.listen.v1.connect(
                model=self._model,
                encoding="linear16",
                sample_rate=16000,
                channels=1,
                interim_results="true",
                smart_format="true",
                language="en-US",
                punctuate="true",
                vad_events="false",
                endpointing=300,
                utterance_end_ms=max(self._endpointing_ms, 1000),
                # Server-side speaker diarization. Tags each word with a
                # speaker ID — the controller maps those IDs to candidate /
                # interviewer once (via the voice anchor) and reuses the
                # mapping for the rest of the session.
                diarize="true",
                # Names and tech terms from the resume / notes / job ad, so
                # "LiveKit" isn't transcribed as "LiveKey". Nova-3 only.
                **({"keyterm": self._keyterms}
                   if self._keyterms and str(self._model).startswith("nova-3") else {}),
            )
            with ctx as socket:
                self._last_msg_at = time.time()
                self._loud_since_msg = 0.0
                self._socket = socket
                socket.on(EventType.MESSAGE, self._on_message)
                socket.on(EventType.ERROR, self._on_error)
                self._ready.set()
                # Blocks until the socket closes / our stop drains it.
                socket.start_listening()
        except Exception as e:
            self._open_error = e
        finally:
            self._socket = None
            self._ready.set()

    def send(self, pcm: bytes) -> None:
        sock = self._socket
        if sock is None:
            return
        try:
            sock.send_media(pcm)
            if len(pcm) >= 2:
                samples = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype=np.int16)
                if samples.size and np.sqrt(np.mean(samples.astype(np.float32) ** 2)) > _LOUD_RMS:
                    self._loud_since_msg += samples.size / 16000.0
        except Exception:
            # connection dropped — clear and let next feed reopen
            self._socket = None

    def finalize(self) -> None:
        sock = self._socket
        if sock is None:
            return
        try:
            sock.send_finalize()
        except Exception:
            pass

    def close(self) -> None:
        self._stop.set()
        sock = self._socket
        self._socket = None
        if sock is not None:
            try:
                sock.send_close_stream()
            except Exception:
                pass


class DeepgramBackend(STTBackend):
    def __init__(self, cfg: Config):
        self.cfg = cfg
        if not cfg.deepgram_api_key:
            raise RuntimeError(
                "Deepgram API key not set. Paste it in STT settings or set "
                "DEEPGRAM_API_KEY in your environment."
            )
        self._client = None
        self._streams: dict[Optional[str], _SpeakerStream] = {}
        self._pending_pcm: dict[Optional[str], bytearray] = {}
        self._lock = threading.Lock()
        self._on_event: Optional[Callable[[STTEvent], None]] = None
        self._stopped = False
        # A failed connect used to be silent and was retried on every audio
        # chunk. Back off per speaker, and tell the user (throttled) why.
        self._retry_after: dict[Optional[str], float] = {}
        self._last_error_note: float = 0.0
        self._keyterms: list[str] = []

    def set_keyterms(self, terms: list[str]) -> None:
        """Words to listen for (names, tech terms). Used by streams opened
        after this call — set it before audio starts."""
        self._keyterms = list(terms or [])

    def start(self, on_event):
        self._on_event = on_event
        from deepgram import DeepgramClient  # type: ignore
        # v7: api_key is keyword-only.
        self._client = DeepgramClient(api_key=self.cfg.deepgram_api_key)

    # ── per-stream helpers ──────────────────────────────────────────────────
    def _get_pcm(self, speaker: Optional[str]) -> bytes:
        return bytes(self._pending_pcm.get(speaker, bytearray()))

    def _clear_pcm(self, speaker: Optional[str]) -> None:
        self._pending_pcm.pop(speaker, None)

    def _get_stream(self, speaker: Optional[str]) -> Optional[_SpeakerStream]:
        if speaker in self._streams:
            s = self._streams[speaker]
            if s._socket is not None and s.is_stalled():
                # Open but not answering — close it off the audio thread and
                # reconnect, so that speaker doesn't silently drop out.
                self._streams.pop(speaker, None)
                threading.Thread(target=s.close, daemon=True).start()
                self._note_reconnect(speaker)
            elif s._socket is not None:
                return s
            else:
                # dead — recreate
                self._streams.pop(speaker, None)
        if self._stopped:
            return None
        if time.time() < self._retry_after.get(speaker, 0.0):
            return None
        with self._lock:
            if speaker in self._streams:
                return self._streams[speaker]
            assert self._client is not None and self._on_event is not None
            s = _SpeakerStream(
                self._client,
                speaker=speaker,
                model=self.cfg.deepgram_model,
                endpointing_ms=self.cfg.vad_silence_ms,
                on_event=self._on_event,
                get_pcm_buffer=self._get_pcm,
                clear_pcm_buffer=self._clear_pcm,
                keyterms=self._keyterms,
            )
            opened = s.open()
            if not opened and self._keyterms:
                # Never lose transcription over the keyterm list: if the
                # connection with it fails, try once without.
                s = _SpeakerStream(
                    self._client, speaker=speaker, model=self.cfg.deepgram_model,
                    endpointing_ms=self.cfg.vad_silence_ms, on_event=self._on_event,
                    get_pcm_buffer=self._get_pcm, clear_pcm_buffer=self._clear_pcm,
                )
                opened = s.open()
            if not opened:
                self._retry_after[speaker] = time.time() + 3.0
                self._note_connect_failure(s._open_error)
                return None
            self._retry_after.pop(speaker, None)
            self._streams[speaker] = s
            return s

    def _note_connect_failure(self, err: Optional[Exception]) -> None:
        now = time.time()
        if now - self._last_error_note < 30.0 or self._on_event is None:
            return
        self._last_error_note = now
        detail = f"{type(err).__name__}: {err}" if err is not None else "timed out"
        if len(detail) > 300:
            detail = detail[:297] + "…"
        try:
            self._on_event(STTEvent(
                text=f"[deepgram error] can't connect for live transcription — {detail}",
                speaker="_status", ts_start=now, ts_end=now,
                is_final=True, pcm=None,
            ))
        except Exception:
            pass

    def _note_reconnect(self, speaker: Optional[str]) -> None:
        if self._on_event is None:
            return
        who = {"interviewer": "the interviewer's", "candidate": "your"}.get(str(speaker), "the")
        now = time.time()
        try:
            self._on_event(STTEvent(
                text=f"[deepgram] Live transcription of {who} audio stalled — reconnected.",
                speaker="_status", ts_start=now, ts_end=now, is_final=True, pcm=None,
            ))
        except Exception:
            pass

    # ── STTBackend interface ───────────────────────────────────────────────
    def feed(self, pcm: bytes, speaker, ts: float) -> None:
        if self._stopped:
            return
        # Retain audio (used as the final's `pcm` for downstream speaker ID).
        buf = self._pending_pcm.setdefault(speaker, bytearray())
        buf.extend(pcm)
        # Keep only the last 30 s (16 kHz int16). A channel that stays quiet
        # for a long time (the candidate while the interviewer talks) never
        # gets a final to clear it, so this grew without bound.
        excess = len(buf) - 30 * 16000 * 2
        if excess > 0:
            del buf[:excess]
        stream = self._get_stream(speaker)
        if stream is None:
            return
        stream.send(pcm)

    def close_segment(self, speaker, ts: float) -> None:
        stream = self._streams.get(speaker)
        if stream is None:
            return
        stream.finalize()

    def stop(self) -> None:
        self._stopped = True
        for stream in list(self._streams.values()):
            try:
                stream.close()
            except Exception:
                pass
        self._streams.clear()
        self._pending_pcm.clear()
