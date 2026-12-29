"""What HEED does not do, whatever the language model plans. The rules of the desk conversation (scripts/desk_talk.py), for goals:

    living things      never moved; with a person, a hand or an animal's part in the picture there is no plan at all
    personal things    (configs/personal_items.txt: phones, keys, medicine, ...) never into the trash; moved at all only when the person names them in that sentence
"""
from __future__ import annotations

from ..perception.things import words
from ..skills.make_room import _listed, may_move

PEOPLE = {"person", "hand", "finger", "foot", "face", "man", "woman", "child", "baby", "people"}
TRASH = ("bin", "trash", "trash_can")


def readable(name: str) -> str:
    return name.replace("_", " ")


class Guard:
    def __init__(self, sight=None, trash=TRASH):
        self.sight, self.trash = sight, set(trash)

    def _names(self, obj: str) -> str:
        """Everything this thing has been called."""
        k = self.sight.known.get(obj) if self.sight is not None else None
        return " ".join([readable(obj), *(sorted(k.also | {k.said}) if k is not None else [])])

    def __call__(self, goal, sentence: str) -> str:
        """'' when the goal is allowed, else what to tell the person."""
        for said, _ in getattr(getattr(self.sight, "eyes", None), "all", []):
            if words(said) & PEOPLE and "robot" not in said.lower():
                return f"I see {said} in the picture, so I will not move. Please clear the table and ask again."
        for r in goal.relations:
            for obj in ([r.obj] if r.obj else []) + list(r.objs):
                names = self._names(obj)
                if not may_move(names):
                    return f"I never move living things, so I will leave the {readable(obj)} alone."
                if _listed(names, "personal_items.txt"):
                    if r.rel == "inside" and r.to in self.trash:
                        return f"The {readable(obj)} looks personal, so I will not throw it away."
                    if not words(names) & words(sentence):
                        return f"The {readable(obj)} looks personal. If you want me to move it, please name it."
        return ""
