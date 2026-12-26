"""Options for the control worker's own in-memory map saves."""
from dataclasses import dataclass
import json
import math


def _number(value, minimum, maximum):
    return type(value) in (int, float) and minimum <= value <= maximum


@dataclass(frozen=True)
class Sampling:
    """First game is fresh. Later draws depend on available saves.

    The fixed target concerns floor coverage. Problem saves use available
    counts unless problem_mode is 'target'. Neither is a per-act quota.
    """
    episodes: int
    save_share: float = 0.0
    problem_share: float = 0.5
    act_weights: tuple[float, float, float] = (35, 33, 32)
    act_floor: float = .1
    problem_mode: str = "natural"
    uses: int = 8
    capacity: int = 16

    def __post_init__(self):
        for count in (self.episodes, self.uses, self.capacity):
            if type(count) is not int or not 0 < count < 2**31:
                raise ValueError("expected positive native counts")
        if (not _number(self.save_share, 0, 1) or not _number(self.problem_share, 0, 1)
                or not _number(self.act_floor, 0, 1 / 3)):
            raise ValueError("invalid sampling probability or act floor")
        if (not isinstance(self.act_weights, tuple) or len(self.act_weights) != 3
                or not all(_number(v, 0, 1e6) for v in self.act_weights)
                or not sum(self.act_weights)):
            raise ValueError("expected three nonnegative act weights with a positive sum")
        if self.problem_mode not in ("natural", "target"):
            raise ValueError("expected natural or target problem sampling")

    def options(self, seed: str) -> dict[str, str]:
        return dict(ARM="control", SEED=seed, MAX_EPISODES=str(self.episodes),
                    SAVE_STARTS_SHARE=str(self.save_share), DIED_LATER_WEIGHT=str(self.problem_share),
                    SAVE_ACT_TARGET="fixed", SAVE_ACT_WEIGHTS=json.dumps(self.act_weights),
                    SAVE_ACT_FLOOR=str(self.act_floor), SAVE_PROBLEM_ACT_MODE=self.problem_mode,
                    USES_PER_SAVE=str(self.uses), SAVE_POOL_MAX=str(self.capacity))

    def matches(self, ready: dict) -> bool:
        """Only fields actually reported by the worker can be verified."""
        share = ready.get("save_starts_share")
        if not _number(share, 0, 1) or share != self.save_share:
            return False
        reported = ready.get("save_sampling")
        if not self.save_share:
            return reported is None
        if not isinstance(reported, dict):
            return False
        weights = reported.get("initial")
        return (reported.get("mode") == "fixed" and reported.get("draws") is True
                and reported.get("problem_mode") == self.problem_mode
                and _number(reported.get("floor"), 0, 1/3)
                and reported["floor"] == self.act_floor
                and isinstance(weights, list) and len(weights) == 3
                and all(_number(w, 0, 1) and math.isclose(w, v / sum(self.act_weights))
                        for w, v in zip(weights, self.act_weights)))
