"""Row 2.9: HEED app, version 1. A local web page for talking to the arm, in WSL, opened in the Windows browser.

    xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw python3 -m scripts.app
    then open http://localhost:8000 in the Windows browser.

    python3 -m scripts.app --port 8001 --objects apple,banana,blue_block --provider ollama
    python3 -m scripts.app --perception --namer siglip       # the arm sees only through the camera
    python3 -m scripts.app --no-speech                       # skip loading the speech model

Install once: pip install fastapi uvicorn   (and faster-whisper for speech). Typing works without speech; the microphone button and hold-to-talk
clips (tools/hold_to_talk.py on Windows, saved to audio_in/) both land in the same box, editable, before anything runs.
"""
from __future__ import annotations

import argparse

from smartarm.config import REPO_ROOT, load_config


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1", help="127.0.0.1 keeps it on this computer (WSL2 forwards localhost to Windows)")
    ap.add_argument("--objects", help="comma-separated names on the table (default: all six)")
    ap.add_argument("--seed", type=int, default=9600)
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
    rt = AppRuntime(lambda: sim_stack(a.objects, a.seed, a.perception, a.namer, a.provider, a.replans, a.order, a.containers),
                    audio_dir=REPO_ROOT / "audio_in", stt=stt, vocabulary=vocabulary(cfg)).start()
    print(f"HEED is starting. Open http://localhost:{a.port} in your browser (the simulator takes a few seconds, the speech model about a minute the first time).")
    uvicorn.run(create_app(rt), host=a.host, port=a.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
