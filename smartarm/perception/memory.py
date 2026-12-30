"""The diary (Dec 30): what was moved, from where to where, and by whom. From the camera only.

`Diary.look(state)` is given the table before and after every command: {name: (place, xy)}, place "table" or a container. What differs between the end of one
command and the start of the next was moved by the person; what differs between the start and the end was moved by HEED. A thing that is not seen keeps its
last entry, so that covering it up is not a move. The planner gets the last few lines and the places things stood before HEED took them ("put it back").
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SHIFT = 0.04          # on the table, a thing that is this far from where it was has been moved (m); less is the camera's own wobble and small knocks


@dataclass
class Move:
    command: int
    name: str
    was: tuple          # (place, (x, y) or None)
    now: tuple
    by: str             # "HEED" or "you"


class Diary:
    def __init__(self):
        self.clear()

    def clear(self) -> None:
        self.moves: list[Move] = []
        self.last: dict[str, tuple] = {}
        self.command, self.said = 0, {}

    def _changes(self, state: dict, by: str) -> list[Move]:
        out = []
        for name, now in state.items():
            was = self.last.get(name)
            if was is None:
                continue
            if was[0] != now[0] or now[0] == "table" and np.linalg.norm(np.subtract(now[1], was[1])) > SHIFT:
                out.append(Move(self.command, name, was, now, by))
        self.moves += out
        return out

    def began(self, state: dict) -> list[Move]:
        """Before a command: what differs from the end of the last one, the person did."""
        out = self._changes(state, "you")
        self.command += 1
        self.last.update(state)
        return out

    def ended(self, state: dict, said: str) -> list[Move]:
        """After a command: what differs from its start, HEED did."""
        out = self._changes(state, "HEED")
        self.said[self.command] = said
        self.last.update(state)
        return out

    # ---- for the planner ------------------------------------------------------------------------------------------------
    def old_places(self, state: dict) -> dict[str, tuple]:
        """name -> (command, (x, y)): where it stood on the table before HEED last took it from there, for things that are not there now."""
        out = {}
        for m in self.moves:
            if m.by == "HEED" and m.was[0] == "table":
                out[m.name] = (m.command, m.was[1])
        return {n: v for n, v in out.items() if n in state and not (state[n][0] == "table" and np.linalg.norm(np.subtract(state[n][1], v[1])) <= SHIFT)}

    def lines(self, where, count: int = 10) -> list[str]:
        """where(place, xy) -> words. The last `count` moves, oldest first."""
        out = []
        for m in self.moves[-count:]:
            who = f'HEED, on "{self.said.get(m.command, "")}"' if m.by == "HEED" else "the person, by hand"
            out.append(f"command {m.command}: {m.name} from {where(*m.was)} to {where(*m.now)} ({who})")
        return out
