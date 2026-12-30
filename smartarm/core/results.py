"""What a skill tells the Executive (and, as text, the LLM) after it runs.

Text and numbers only: raw images stay in the perception monitor and the logs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Status(str, Enum):
    SUCCESS = "success"
    FAILED = "failed"            # ran to the end, the outcome was wrong
    ABORTED = "aborted"          # could not run (bad arguments, crash)
    INTERRUPTED = "interrupted"  # stopped early because the scene changed


class FailureCode(str, Enum):
    NOT_DETECTED = "NOT_DETECTED"      # object not found by perception
    IK_UNREACHABLE = "IK_UNREACHABLE"  # no joint solution for the target
    GRASP_MISSED = "GRASP_MISSED"      # gripper closed on nothing / object not held
    SLIPPED = "SLIPPED"                # object left the gripper while moving
    PLACED_OUTSIDE = "PLACED_OUTSIDE"  # released, but the object is not in the container
    CONTAINER_FULL = "CONTAINER_FULL"  # what is inside comes up to the rim: one more thing would fall out
    COLLISION = "COLLISION"
    TIMEOUT = "TIMEOUT"
    TOO_WIDE = "TOO_WIDE"              # narrowest side is wider than the jaws open
    OBJECT_MOVED = "OBJECT_MOVED"      # something moved that the plan did not expect
    PRECONDITION = "PRECONDITION"      # a check before the skill failed (gripper not empty, nothing held, ...); nothing moved
    NO_SKILL = "NO_SKILL"              # the goal needs a skill this system does not have yet (pour, pull, ...)
    ERROR = "ERROR"                    # a bug or exception inside a skill


# Worth trying again (re-detect, re-grasp). The others need a different plan or a human.
RETRYABLE = frozenset(
    {
        FailureCode.NOT_DETECTED,
        FailureCode.GRASP_MISSED,
        FailureCode.SLIPPED,
        FailureCode.PLACED_OUTSIDE,
        FailureCode.TIMEOUT,
        FailureCode.OBJECT_MOVED,
    }
)

# predicate name -> (value, confidence 0..1), e.g. {"in_gripper(apple)": (False, 0.93)}
Predicates = dict


@dataclass
class SkillResult:
    skill: str
    args: dict
    status: Status
    failure_code: FailureCode | None = None
    pre: Predicates = field(default_factory=dict)
    post: Predicates = field(default_factory=dict)
    pose_before: list | None = None   # object position (m) before the skill
    pose_after: list | None = None
    attempts: int = 1
    duration: float = 0.0             # seconds (simulated time in simulation)
    visual_diff: str = ""             # one sentence on what changed
    retry_suggestion: str = ""
    evidence: str = ""                # the numbers behind the verdict, e.g. "centroid 2.1 cm inside the bin rim" (row 2.13)

    def __post_init__(self):
        self.status = Status(self.status)
        if self.failure_code is not None:
            self.failure_code = FailureCode(self.failure_code)
        if self.status is Status.SUCCESS and self.failure_code is not None:
            raise ValueError("a successful result cannot carry a failure code")
        if self.status is not Status.SUCCESS and self.failure_code is None:
            raise ValueError(f"a {self.status.value} result needs a failure code")
        for name in ("pre", "post"):
            fixed = {}
            for k, v in getattr(self, name).items():
                value, conf = v
                if not 0.0 <= float(conf) <= 1.0:
                    raise ValueError(f"confidence of {k} must be in 0..1, got {conf}")
                fixed[k] = (bool(value), float(conf))
            setattr(self, name, fixed)

    # ---- constructors ------------------------------------------------------
    @classmethod
    def ok(cls, skill: str, args: dict, **kw) -> "SkillResult":
        return cls(skill, dict(args), Status.SUCCESS, **kw)

    @classmethod
    def fail(cls, skill: str, args: dict, code: FailureCode, status: Status = Status.FAILED, **kw) -> "SkillResult":
        return cls(skill, dict(args), status, FailureCode(code), **kw)

    # ---- views -----------------------------------------------------------------
    @property
    def succeeded(self) -> bool:
        return self.status is Status.SUCCESS

    @property
    def retryable(self) -> bool:
        return self.failure_code in RETRYABLE

    def to_dict(self) -> dict:
        def preds(p):
            return {k: [v, round(c, 3)] for k, (v, c) in p.items()}

        def pose(p):
            return None if p is None else [round(float(x), 4) for x in p]

        return {
            "skill": self.skill,
            "args": self.args,
            "status": self.status.value,
            "failure_code": self.failure_code.value if self.failure_code else None,
            "pre": preds(self.pre),
            "post": preds(self.post),
            "pose_before": pose(self.pose_before),
            "pose_after": pose(self.pose_after),
            "attempts": self.attempts,
            "duration": round(self.duration, 3),
            "visual_diff": self.visual_diff,
            "retry_suggestion": self.retry_suggestion,
            "evidence": self.evidence,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SkillResult":
        d = dict(d)
        d["pre"] = {k: tuple(v) for k, v in d.get("pre", {}).items()}
        d["post"] = {k: tuple(v) for k, v in d.get("post", {}).items()}
        return cls(**d)

    def to_text(self) -> str:
        """One line for a log or an LLM prompt."""
        call = f"{self.skill}({', '.join(str(v) for v in self.args.values())})"
        head = f"{call}: {self.status.value}" + (f" {self.failure_code.value}" if self.failure_code else "")
        facts = "; ".join(f"{k}={'true' if v else 'false'} ({c:.2f})" for k, (v, c) in self.post.items())
        parts = [head] + ([facts] if facts else []) + ([self.visual_diff] if self.visual_diff else []) + ([f"evidence: {self.evidence}"] if self.evidence else [])
        return ". ".join(parts)
