"""Hold a key, speak, let go: the clip is saved for the robot to hear. Runs on WINDOWS (it needs your microphone), not in WSL.

One-time install in a Windows terminal (PowerShell):
    py -m pip install sounddevice numpy pynput
Run it (leave the window open):
    py tools\\hold_to_talk.py                 (hold F9 to talk)
    py tools\\hold_to_talk.py --key f8
    py tools\\hold_to_talk.py --list-devices   (shows the microphones; pick one with --device NUMBER)
Clips go to audio_in\\ in the project folder as 16 kHz mono WAV files; `python3 -m scripts.listen` (in WSL) picks them up.
Wait for the short beep, then speak (recording starts right after it); a lower beep means it stopped. The beeps are not recorded. Clips shorter than 0.3 s (an accidental tap) are dropped.
"""
from __future__ import annotations

import argparse
import datetime
import sys
import threading
import time
import wave
from pathlib import Path

RATE = 16000


def beep(freq: int, ms: int) -> None:
    try:
        import winsound
        winsound.Beep(freq, ms)
    except Exception:       # not Windows, or no sound device: the printed line is enough
        pass


def save(path: Path, chunks) -> float:
    import numpy as np
    audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype="int16")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(audio.astype("<i2").tobytes())
    return len(audio) / RATE


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default="f9", help="the key to hold (f1..f12, or one character)")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "audio_in"))
    ap.add_argument("--device", type=int, default=None)
    ap.add_argument("--list-devices", action="store_true")
    a = ap.parse_args(argv)
    try:
        import sounddevice as sd
        from pynput import keyboard
    except ImportError as e:
        print(f"Missing package ({e}). Install with: py -m pip install sounddevice numpy pynput")
        return 1
    if a.list_devices:
        print(sd.query_devices())
        return 0
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    key = getattr(keyboard.Key, a.key.lower(), None) or keyboard.KeyCode.from_char(a.key.lower())
    lock, chunks, state, held = threading.Lock(), [], {"on": False, "busy": False}, {"down": False}

    def callback(indata, frames, time_info, status):
        if state["on"]:
            with lock:
                chunks.append(indata[:, 0].copy())

    stream = sd.InputStream(samplerate=RATE, channels=1, dtype="int16", device=a.device, callback=callback)

    def on_press(k):
        if k == key and not state["on"] and not state["busy"]:
            state["busy"] = True

            def start():
                beep(1200, 80)                  # the beep is played BEFORE recording starts, so it is not in the clip
                time.sleep(0.12)                # let the speaker and the key click die away
                with lock:
                    chunks.clear()
                state["on"] = held["down"]      # the key may already have been let go
                if state["on"]:
                    print("recording...", end="", flush=True)
                state["busy"] = False
            held["down"] = True
            threading.Thread(target=start, daemon=True).start()

    def on_release(k):
        if k == key:
            held["down"] = False
        if k == key and state["on"]:
            state["on"] = False
            with lock:
                got = list(chunks)
            name = out / f"clip_{datetime.datetime.now():%Y%m%d_%H%M%S}.wav"
            tmp = name.with_suffix(".part")
            seconds = save(tmp, got)
            threading.Thread(target=beep, args=(700, 80), daemon=True).start()   # after the recording is closed: never in the clip
            if seconds < 0.3:
                tmp.unlink()
                print(" too short, dropped")
            else:
                tmp.rename(name)           # the watcher only looks at *.wav, so it never sees a half-written clip
                print(f" saved {name.name} ({seconds:.1f} s)")

    print(f"Hold {a.key.upper()} to talk. Clips go to {out}. Ctrl+C to quit.")
    with stream, keyboard.Listener(on_press=on_press, on_release=on_release) as listener:
        try:
            listener.join()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
