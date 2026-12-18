"""Hear the clips hold_to_talk.py saves (Windows), turn them into sentences, optionally run each one as a command.

    python3 -m scripts.listen                       # print what was heard, and log it to results/voice_log.jsonl
    python3 -m scripts.listen --file clip.wav       # one clip, then stop
    python3 -m scripts.listen --run                 # every sentence goes to scripts.ask (plan -> arm in the simulator -> replan)
    python3 -m scripts.listen --run -- --objects apple,banana,blue_block     # everything after -- goes to scripts.ask

Needs: pip install faster-whisper (first run downloads the model, about 460 MB for small.en; `speech.model_size` in the config: base.en is faster).
On Windows, in another terminal: py tools\\hold_to_talk.py
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from smartarm.config import REPO_ROOT, load_config
from smartarm.speech.stt import SpeechError, Transcriber
from smartarm.speech.watch import ClipWatcher


def vocabulary(cfg: dict) -> list:
    names = [o["name"] for o in cfg["sim"]["objects"]]
    return names + ["bowl", "bin", "left", "right", "stack", "line up", "push", "tidy"]


def main(argv=None):
    argv = list(argv if argv is not None else __import__("sys").argv[1:])
    rest = []
    if "--" in argv:
        i = argv.index("--")
        argv, rest = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--file")
    ap.add_argument("--dir", default=str(REPO_ROOT / "audio_in"))
    ap.add_argument("--run", action="store_true", help="run each heard sentence with scripts.ask")
    ap.add_argument("--model", help="override speech.model_size (e.g. base.en)")
    ap.add_argument("--log", default=str(REPO_ROOT / "results" / "voice_log.jsonl"))
    a = ap.parse_args(argv)

    cfg = load_config()
    tr = Transcriber.from_config(cfg, **({"model_size": a.model} if a.model else {}))
    vocab = vocabulary(cfg)
    Path(a.log).parent.mkdir(parents=True, exist_ok=True)

    def handle(clip: Path):
        try:
            t = tr.transcribe(clip, vocab)
        except SpeechError as e:
            print(f"{clip.name}: {e}")
            return
        with open(a.log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"clip": clip.name, "text": t.text, "ok": t.ok, "reason": t.reason, "clip_seconds": round(t.duration, 2),
                                "stt_seconds": round(t.seconds, 2), "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
        if not t.ok:
            print(f"{clip.name}: nothing usable ({t.reason}; {t.duration:.1f} s clip)" + (f", heard {t.raw!r}" if t.raw else ""))
            return
        print(f'{clip.name}: "{t.text}"  ({t.duration:.1f} s clip, {t.seconds:.1f} s to transcribe)')
        if a.run:
            from scripts import ask
            ask.main([t.text, *rest])

    if a.file:
        handle(Path(a.file))
        return 0
    w = ClipWatcher(a.dir)

    def safe(clip):              # one bad command must not end the session
        try:
            handle(clip)
        except Exception as e:
            print(f"{clip.name}: {type(e).__name__}: {e}")

    print(f"Listening for clips in {a.dir} (Ctrl+C to stop)...")
    try:
        w.loop(safe)
    except KeyboardInterrupt:
        print("stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
