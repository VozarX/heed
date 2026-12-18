"""Row 2.6: pick up the clips that hold_to_talk.py (Windows) drops into a folder, from WSL.

The two sides only share a folder (`audio_in/` in the project), so no audio device is needed inside WSL. A clip is used only once its size has
stopped changing (the writer may still be saving), then moved to `done/` so it is never read twice.
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path


class ClipWatcher:
    def __init__(self, folder, settle: float = 0.4):
        self.folder, self.settle = Path(folder), settle
        self.done = self.folder / "done"
        self._sizes: dict = {}

    def ready(self) -> list[Path]:
        """New, finished clips, oldest first."""
        self.folder.mkdir(parents=True, exist_ok=True)
        out = []
        for p in sorted(self.folder.glob("*.wav"), key=lambda q: q.stat().st_mtime):
            size = p.stat().st_size
            if size > 44 and self._sizes.get(p) == size:       # same size on two looks = finished (a WAV header alone is 44 bytes)
                out.append(p)
            self._sizes[p] = size
        return out

    def finish(self, clip: Path) -> Path | None:
        """Move a handled clip to done/. Never raises: if the clip is already gone (another listener took it, or a sync tool moved it) there is nothing to do."""
        self._sizes.pop(clip, None)
        try:
            self.done.mkdir(parents=True, exist_ok=True)
            dest = self.done / clip.name
            n = 1
            while dest.exists():
                dest = self.done / f"{clip.stem}_{n}{clip.suffix}"
                n += 1
            shutil.move(str(clip), str(dest))     # copy + delete when a plain rename is refused (Windows drives seen from WSL)
            return dest
        except FileNotFoundError:
            return None
        except OSError as e:
            print(f"could not move {clip.name} to done/: {e}")
            return None

    def loop(self, handle, poll: float = 0.3, stop=lambda: False):
        """Call handle(path) for every finished clip until `stop()` is true (Ctrl+C in the script)."""
        while not stop():
            for clip in self.ready():
                try:
                    handle(clip)
                finally:
                    self.finish(clip)
            time.sleep(poll)
