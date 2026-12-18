"""Score the speech recogniser on clips you recorded: five takes of each of several sentences, in order.

    python3 -m scripts.stt_eval                          # the last 15 clips in audio_in/done/ against the 3 default sentences, 5 each
    python3 -m scripts.stt_eval --model base.en          # try another model on the same clips
    python3 -m scripts.stt_eval --skip-start 0.45        # cut the start-of-clip click off
    python3 -m scripts.stt_eval --no-hint                # without the vocabulary hint
    python3 -m scripts.stt_eval --sentences "Tidy the table.|Stack the blocks." --per 4

Clips are matched to sentences in the order they were recorded. A hit is the same words, ignoring capitals and punctuation.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from smartarm.config import REPO_ROOT, load_config
from smartarm.speech.stt import Transcriber, read_wav
from scripts.listen import vocabulary

DEFAULT = "Tidy the table.|Put the banana in the bowl.|Stack the blocks."


def norm(s: str) -> str:
    return " ".join(re.sub(r"[^a-z ]", "", s.lower()).split())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(REPO_ROOT / "audio_in" / "done"))
    ap.add_argument("--sentences", default=DEFAULT)
    ap.add_argument("--per", type=int, default=5)
    ap.add_argument("--model")
    ap.add_argument("--no-hint", action="store_true")
    ap.add_argument("--skip-start", type=float, default=0.0, help="cut this many seconds off the start of every clip (the key click and start beep)")
    a = ap.parse_args(argv)
    sentences = a.sentences.split("|")
    clips = sorted(Path(a.dir).glob("clip_*.wav"))
    need = len(sentences) * a.per
    if len(clips) < need:
        print(f"need {need} clips in {a.dir}, found {len(clips)}")
        return 1
    clips = clips[-need:]
    cfg = load_config()
    tr = Transcriber.from_config(cfg, **({"model_size": a.model} if a.model else {}))
    vocab = [] if a.no_hint else vocabulary(cfg)
    hits = 0
    for i, c in enumerate(clips):
        want = sentences[i // a.per]
        audio, rate = read_wav(c)
        got = tr.transcribe((audio[int(a.skip_start * rate):], rate), vocab)
        ok = got.ok and norm(got.text) == norm(want)
        hits += ok
        print(f"{'ok  ' if ok else 'MISS'} {c.name}  wanted {want!r}  heard {got.text or got.reason!r}")
    print(f"\n{hits}/{need} right with model {tr.model_size}{', no hint' if a.no_hint else ''}{f', first {a.skip_start} s cut' if a.skip_start else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
