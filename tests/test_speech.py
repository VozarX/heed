"""Row 2.6: speech to text without a microphone or a model: synthetic clips and a fake Whisper."""
import numpy as np
import pytest

from smartarm.speech.stt import (HALLUCINATIONS, MIN_SECONDS, SAMPLE_RATE, SpeechError, Transcriber, read_wav, to_16k, vocabulary_hint,
                                 write_wav)
from smartarm.speech.watch import ClipWatcher


class Seg:
    def __init__(self, text):
        self.text = text


class Info:
    language = "en"


class FakeWhisper:
    def __init__(self, text="  tidy   the table. "):
        self.text, self.calls = text, []

    def transcribe(self, audio, **kw):
        self.calls.append((audio, kw))
        return iter([Seg(self.text)] if self.text else []), Info()


def tone(seconds, amp=0.1, rate=SAMPLE_RATE):
    t = np.arange(int(seconds * rate)) / rate
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def test_wav_roundtrip_and_resample(tmp_path):
    a = tone(1.0)
    write_wav(tmp_path / "a.wav", a)
    b, rate = read_wav(tmp_path / "a.wav")
    assert rate == SAMPLE_RATE and len(b) == len(a) and np.abs(a - b).max() < 1e-3
    write_wav(tmp_path / "c.wav", tone(1.0, rate=48000), 48000)
    c, r = read_wav(tmp_path / "c.wav")
    assert r == 48000 and len(to_16k(c, r)) == SAMPLE_RATE


def test_only_16_bit_wav(tmp_path):
    import wave
    with wave.open(str(tmp_path / "x.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
        w.writeframes(b"\x80" * 8000)
    with pytest.raises(SpeechError):
        read_wav(tmp_path / "x.wav")


def test_stereo_is_averaged(tmp_path):
    import wave
    a = (tone(0.5) * 32767).astype("<i2")
    with wave.open(str(tmp_path / "s.wav"), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(np.stack([a, a], axis=1).tobytes())
    b, _ = read_wav(tmp_path / "s.wav")
    assert len(b) == len(a)


def test_clean_sentence_and_hint():
    m = FakeWhisper()
    t = Transcriber(model=m).transcribe((tone(1.5), SAMPLE_RATE), vocabulary=["blue_block", "bowl"])
    assert t.ok and t.text == "tidy the table." and t.language == "en" and abs(t.duration - 1.5) < 0.01
    kw = m.calls[0][1]
    assert kw["language"] == "en" and kw["vad_filter"] is True and "blue block" in kw["initial_prompt"] and "bowl" in kw["initial_prompt"]


def test_too_short_and_silent_clips_never_reach_the_model():
    m = FakeWhisper()
    tr = Transcriber(model=m)
    short = tr.transcribe((tone(MIN_SECONDS / 2), SAMPLE_RATE))
    silent = tr.transcribe((np.zeros(SAMPLE_RATE * 2, np.float32) + 1e-4, SAMPLE_RATE))
    assert (short.ok, short.reason) == (False, "too_short") and (silent.ok, silent.reason) == (False, "silent")
    assert m.calls == []


@pytest.mark.parametrize("said", sorted(HALLUCINATIONS) + ["Thank you."])
def test_known_hallucinations_are_rejected(said):
    t = Transcriber(model=FakeWhisper(said)).transcribe((tone(1.0), SAMPLE_RATE))
    assert not t.ok and t.reason == "hallucination" and t.text == "" and t.raw


def test_a_real_command_containing_okay_is_kept():
    assert Transcriber(model=FakeWhisper("Okay, tidy the table")).transcribe((tone(1.0), SAMPLE_RATE)).ok


def test_empty_result():
    t = Transcriber(model=FakeWhisper("")).transcribe((tone(1.0), SAMPLE_RATE))
    assert not t.ok and t.reason == "empty"


def test_missing_package_message(monkeypatch):
    import builtins
    real = builtins.__import__

    def deny(name, *a, **k):
        if name == "faster_whisper":
            raise ImportError("no")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", deny)
    with pytest.raises(SpeechError, match="pip install faster-whisper"):
        Transcriber().transcribe((tone(1.0), SAMPLE_RATE))


def test_vocabulary_hint():
    assert vocabulary_hint([]) == ""
    h = vocabulary_hint(["banana", "blue_block"])
    assert "banana" in h and "blue block" in h and "Clear the table." in h


def test_hint_examples_are_not_the_scored_sentences():
    from smartarm.speech.stt import HINT_EXAMPLES
    scored = {"tidy the table", "put the banana in the bowl", "stack the blocks"}
    assert not scored & {e.lower().strip(".") for e in HINT_EXAMPLES}


def test_watcher_waits_until_a_clip_is_finished_then_moves_it(tmp_path):
    w = ClipWatcher(tmp_path)
    assert w.ready() == []
    write_wav(tmp_path / "clip_1.wav", tone(0.6))
    assert w.ready() == []                          # first look: size not yet confirmed
    assert w.ready() == [tmp_path / "clip_1.wav"]   # same size twice: finished
    (tmp_path / "half.part").write_bytes(b"x" * 100)
    assert w.ready() == [tmp_path / "clip_1.wav"]   # .part files are never read
    dest = w.finish(tmp_path / "clip_1.wav")
    assert dest == tmp_path / "done" / "clip_1.wav" and w.ready() == []


def test_watcher_loop_handles_each_clip_once_and_survives_a_crash(tmp_path):
    write_wav(tmp_path / "a.wav", tone(0.6))
    write_wav(tmp_path / "b.wav", tone(0.6))
    w, seen = ClipWatcher(tmp_path), []

    def handle(p):
        seen.append(p.name)
        if p.name == "a.wav":
            raise RuntimeError("boom")

    ticks = iter(range(5))
    with pytest.raises(RuntimeError):
        w.loop(handle, poll=0, stop=lambda: next(ticks) > 3)
    assert (tmp_path / "done" / "a.wav").exists()          # the clip that crashed the handler is moved away, so it is never retried forever
    assert "a.wav" in seen and seen.count("a.wav") == 1


def test_finish_never_raises_when_the_clip_is_already_gone(tmp_path):
    w = ClipWatcher(tmp_path)
    assert w.finish(tmp_path / "gone.wav") is None
    write_wav(tmp_path / "x.wav", tone(0.6))
    assert w.finish(tmp_path / "x.wav") == tmp_path / "done" / "x.wav"
    write_wav(tmp_path / "x.wav", tone(0.6))               # same name again: gets a new name instead of overwriting
    assert w.finish(tmp_path / "x.wav") == tmp_path / "done" / "x_1.wav"
