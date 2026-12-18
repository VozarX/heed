"""Row 2.6: speech to text.

A short WAV clip (the person held a key and spoke) goes in; a sentence comes out. faster-whisper runs on the laptop CPU (int8). Before the
model runs, clips that are too short or silent are rejected, because Whisper writes "Thank you." for silence. The names of the things on the
table are given to the model as a hint (`vocabulary`), which helps with words like "bin" and "banana" in a noisy room.

Install on the laptop (WSL):  pip install faster-whisper
The model weights (about 460 MB for small.en) are downloaded from Hugging Face on first use.
"""
from __future__ import annotations

import re
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
MIN_SECONDS = 0.4
MIN_RMS = 0.004                   # full scale is 1.0; a quiet room is about 0.001, speech at arm's length 0.02-0.1

# Whisper's well-known inventions on silence or noise
HALLUCINATIONS = {"thank you", "thanks", "thank you for watching", "thanks for watching", "you", "bye", "okay", "the end", "so"}


class SpeechError(RuntimeError):
    pass


@dataclass
class Transcript:
    text: str                    # cleaned sentence ("" when rejected)
    ok: bool
    reason: str = ""             # why it was rejected: too_short, silent, hallucination, empty
    language: str = ""
    duration: float = 0.0        # length of the clip in seconds
    seconds: float = 0.0         # time the transcription took
    raw: str = ""


def read_wav(path) -> tuple[np.ndarray, int]:
    """(mono float32 in -1..1, sample rate) from a 16-bit PCM WAV (what hold_to_talk.py writes). Other widths are refused, not guessed."""
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise SpeechError(f"{path}: only 16-bit PCM WAV is supported (got {8 * w.getsampwidth()}-bit)")
        ch, rate, n = w.getnchannels(), w.getframerate(), w.getnframes()
        data = np.frombuffer(w.readframes(n), dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    return data, rate


def to_16k(audio: np.ndarray, rate: int) -> np.ndarray:
    if rate == SAMPLE_RATE or len(audio) == 0:
        return audio.astype(np.float32)
    n = int(round(len(audio) * SAMPLE_RATE / rate))
    return np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)


def write_wav(path, audio: np.ndarray, rate: int = SAMPLE_RATE) -> None:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


def clean(text: str) -> str:
    t = re.sub(r"\s+", " ", text).strip()
    return t


# Phrases that sound like the commands but are NOT the ones used to score the recogniser (scripts/stt_eval.py), so the score stays honest.
HINT_EXAMPLES = ("Put the apple in the bin.", "Clear the table.", "Line up the green and purple blocks.", "Push the card to the left.")


def vocabulary_hint(names, examples=HINT_EXAMPLES) -> str:
    """Whisper continues the style of its prompt: a few command-shaped sentences and the object names make it prefer 'tidy' to 'tie' and 'stack' to 'stag'."""
    words = sorted({n.replace("_", " ") for n in names})
    if not words:
        return ""
    return " ".join(examples) + " Things on the table: " + ", ".join(words) + "."


class Transcriber:
    def __init__(self, model_size: str = "small.en", device: str = "cpu", compute_type: str = "int8", language: str | None = "en", model=None,
                 beam_size: int = 5):
        """`model`: anything with faster-whisper's `transcribe(audio, **kw) -> (segments, info)` (tests pass a fake one). Otherwise the real model is
        loaded the first time it is needed."""
        self.model_size, self.device, self.compute_type, self.language, self.beam_size = model_size, device, compute_type, language, beam_size
        self._model = model

    @classmethod
    def from_config(cls, cfg: dict | None = None, **kw) -> "Transcriber":
        from ..config import load_config
        s = dict((cfg or load_config()).get("speech", {}))
        s.update(kw)
        return cls(**{k: s[k] for k in ("model_size", "device", "compute_type", "language", "beam_size") if k in s}, **({"model": s["model"]} if "model" in s else {}))

    def _load(self):
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as e:
                raise SpeechError("faster-whisper is not installed: pip install faster-whisper") from e
            self._model = WhisperModel(self.model_size, device=self.device, compute_type=self.compute_type)
        return self._model

    def transcribe(self, clip, vocabulary=()) -> Transcript:
        """`clip`: a WAV path, or (audio array, sample rate)."""
        audio, rate = read_wav(clip) if isinstance(clip, (str, Path)) else clip
        audio = to_16k(np.asarray(audio, np.float32), rate)
        dur = len(audio) / SAMPLE_RATE
        if dur < MIN_SECONDS:
            return Transcript("", False, "too_short", duration=dur)
        if float(np.sqrt(np.mean(audio ** 2))) < MIN_RMS:
            return Transcript("", False, "silent", duration=dur)
        model = self._load()            # the first call downloads and loads the weights: not counted in the time reported
        t0 = time.time()
        segments, info = model.transcribe(audio, language=self.language, beam_size=self.beam_size, vad_filter=True,
                                                  initial_prompt=vocabulary_hint(vocabulary) or None, condition_on_previous_text=False)
        raw = clean(" ".join(s.text for s in segments))
        took = time.time() - t0
        lang = getattr(info, "language", "") or ""
        if not raw:
            return Transcript("", False, "empty", lang, dur, took, raw)
        if raw.lower().strip(" .!?,") in HALLUCINATIONS:
            return Transcript("", False, "hallucination", lang, dur, took, raw)
        return Transcript(raw, True, "", lang, dur, took, raw)
