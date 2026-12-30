"""Row 2.9: HEED app, version 1. A local web page for talking to the arm, in WSL, opened in the Windows browser.

    xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw python3 -m scripts.app
    then open http://localhost:8000 in the Windows browser.

    python3 -m scripts.app --objects unseen:6 --seed 3       # six scanned things HEED has never seen (practice set)
    python3 -m scripts.app --objects apple,banana,blue_block
    python3 -m scripts.app --stub                            # without DeepSeek's eyes and SAM 2: the simulator plays them (planning still needs DeepSeek)
    python3 -m scripts.app --old                             # the app of Dec 19: SO-101, positions from the simulator (or --perception)

HEED as of Dec 29: UR5e, camera only. DeepSeek finds and names the things, SAM 2 traces them, every plan waits for your yes. Each look costs about 0.0005 USD and 7 s.
    python3 -m scripts.app --no-speech                       # skip loading the speech model

Install once: pip install fastapi uvicorn   (and faster-whisper for speech). Typing works without speech; the microphone button and hold-to-talk
clips (tools/hold_to_talk.py on Windows, saved to audio_in/) both land in the same box, editable, before anything runs.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # works from any folder and with any Python, installed or not
from smartarm.config import REPO_ROOT, load_config


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1", help="127.0.0.1 keeps it on this computer (WSL2 forwards localhost to Windows)")
    ap.add_argument("--objects", help="comma-separated names on the table (default: all six)")
    ap.add_argument("--seed", type=int, default=9600)
    ap.add_argument("--stub", action="store_true", help="the simulator plays DeepSeek's eyes and SAM 2 (quick, free, nothing is really recognised)")
    ap.add_argument("--perfect-depth", action="store_true", help="without a RealSense's errors in the depth picture")
    ap.add_argument("--old", action="store_true", help="the app of Dec 19 (SO-101); the options below belong to it")
    ap.add_argument("--perception", action="store_true")
    ap.add_argument("--namer", default="oracle")
    ap.add_argument("--provider")
    ap.add_argument("--order", default="strategy", choices=["naive", "strategy"])
    ap.add_argument("--replans", type=int, default=2)
    ap.add_argument("--containers", default="default", choices=["default", "roomy", "wide", "wide_flat", "wide_straight"], help="roomy: a bowl and bin a lone object can be picked out of; wide: also after a full tidy (docs/container_pick.md)")
    ap.add_argument("--no-speech", action="store_true")
    a = ap.parse_args(argv)
    try:
        import uvicorn
        from fastapi import FastAPI  # noqa: F401
    except ImportError:
        print("Missing packages. Install with: pip install fastapi uvicorn")
        return 1
    from smartarm.app.runtime import AppRuntime, sim_stack
    from smartarm.app.server import create_app
    from scripts.listen import vocabulary

    cfg = load_config()
    stt = None
    if not a.no_speech:
        from smartarm.speech.stt import Transcriber
        stt = Transcriber.from_config(cfg)
    if a.old or a.perception:
        build = lambda: sim_stack(a.objects, a.seed, a.perception, a.namer, a.provider, a.replans, a.order, a.containers)  # noqa: E731
    else:
        from smartarm.app.seeing import seeing_stack
        build = lambda: seeing_stack(a.objects, a.seed, a.provider, a.replans, a.order, stub=a.stub, real=not a.perfect_depth)  # noqa: E731
    rt = AppRuntime(build, audio_dir=REPO_ROOT / "audio_in", stt=stt, vocabulary=vocabulary(cfg)).start()
    print(f"HEED is starting. Open http://localhost:{a.port} in your browser (the simulator takes a few seconds, the speech model about a minute the first time).")
    uvicorn.run(create_app(rt, page="static" if a.old or a.perception else "web"), host=a.host, port=a.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
