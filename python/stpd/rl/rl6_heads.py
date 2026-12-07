"""RL6 verifiable discrete outcome and post-combat HP heads.

The outcome head is a *classification* head over public natural terminals, not a
scalar value bin: every class is one terminal fact whose worth is checked against
`stpd.rl.reward.episode_reward` before the class is admitted. Because the classes
are discrete, the frozen target recursion `q_t = (1 - l) p_{t+1} + l q_{t+1}` and
the policy advantage `(q_t - p_t) . reward_table` stay exact; there is no bin
grid, boundary truncation or floor interpolation to move the expectation yet.
HL-Gauss can be added later as a separate smoothing step without changing this
table.

Class space (53 classes, shared by every ascension; the model sees ascension in
its public input and only the *values* change with the ascension):

  * 0..48   natural loss with `max_observed_floor` 0..48 and the public Boss
            witnesses implied by the fixed native floor layout (17/33/48);
  * 49      natural victory (final Boss defeated);
  * 50      Golden Compass alternate Act-2 map: death on floor 35 with only
            Boss 1 cleared (one witness);
  * 51      A10 only: death on floor 49 with 2 confirmed public Boss witnesses;
  * 52      A10 only: death on floor 49 with 3 confirmed public Boss witnesses.

A10 has 49 floors and 4 Bosses (DoubleBoss adds the second last-act Boss). The
two floor-49 loss classes are the split the old 51-class head refused
(`terminal_a10_floor49_loss_unsupported`): reward.py gives 0.5 + 0.1 * 2 = 0.7
and 0.5 + 0.1 * 3 = 0.8, which no floor-48 class can represent. A witness count
is used verbatim; a missing witness is never filled from the floor.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import cast

import torch
from torch import Tensor, nn

from .heads import SUPPORTED_ASCENSIONS, finish_floor
from .reward import episode_reward

# Native Boss floors of the fixed map (the act-advance witnesses).
BOSS_FLOORS = (17, 33, 48)
BOSS_TOTALS = {**{level: 3 for level in range(10)}, 10: 4}
# A victory itself is not an act advance: at most `total - 1` witnesses are
# public before the final Boss falls (A0 victory cases in the old chain use 2).
WIN_WITNESS_CAP = {level: total - 1 for level, total in BOSS_TOTALS.items()}

FLOOR_CLASSES = 49
WIN_CLASS = 49
GOLDEN_COMPASS_CLASS = 50
A10_FLOOR49_BOSS2_CLASS = 51
A10_FLOOR49_BOSS3_CLASS = 52
OUTCOME_CLASSES = 53
A10_FLOOR49_CLASSES = (A10_FLOOR49_BOSS2_CLASS, A10_FLOOR49_BOSS3_CLASS)
# Terminal floor each class stands for. The A10 floor-49 classes and the
# saturated A0/A9 floor-48 class cover every later floor as well (mask below).
CLASS_FLOORS = tuple(range(FLOOR_CLASSES)) + (WIN_CLASS, 35, 49, 49)
# Public Boss witnesses implied by the fixed floor layout, class by class.
CLASS_BOSS_WITNESSES = tuple(
    sum(boss < floor for boss in BOSS_FLOORS) for floor in range(FLOOR_CLASSES)
) + (WIN_WITNESS_CAP[0], 1, 2, 3)
# Number of classes reachable per ascension (A10 adds the floor-49 split).
LEGAL_CLASSES = {**{level: 51 for level in range(10)}, 10: OUTCOME_CLASSES}
# All class indices legal for an ascension (classes outside this set stay masked).
LEGAL_CLASS_INDICES = {
    level: tuple(range(FLOOR_CLASSES + 2)) if level != 10 else tuple(range(OUTCOME_CLASSES))
    for level in SUPPORTED_ASCENSIONS
}

# Numeric mask codes: the contract distinguishes three states explicitly.
NUM_NA = 0
NUM_PRESENT = 1
NUM_MISSING = 2
NUM_MASK_CODES = (NUM_NA, NUM_PRESENT, NUM_MISSING)

# Static 53-class tables used by the mask.  The model registers identical
# non-persistent buffers so a captured forward never constructs a tensor from a
# Python list; standalone callers get a one-time per-device fallback (never a
# fresh host->device copy after warmup).
_STATIC_MASK_TABLES: dict[tuple[str, int | None], tuple[Tensor, ...]] = {}


def _static_mask_tables(device: torch.device) -> tuple[Tensor, ...]:
    key = (device.type, device.index)
    cached = _STATIC_MASK_TABLES.get(key)
    if cached is None:
        cached = (
            torch.tensor(CLASS_FLOORS, dtype=torch.long, device=device),
            torch.tensor(CLASS_BOSS_WITNESSES, dtype=torch.long, device=device),
            torch.arange(OUTCOME_CLASSES, dtype=torch.long, device=device),
            torch.tensor([BOSS_TOTALS[level] for level in range(11)],
                         dtype=torch.long, device=device),
        )
        _STATIC_MASK_TABLES[key] = cached
    return cached


@dataclass(frozen=True)
class TerminalCase:
    """One reachable public natural terminal (ascension, result, floor, witnesses)."""

    ascension: int
    result: str
    floor: int
    bosses_cleared: int


def _validate_ascension(ascension: int) -> int:
    if type(ascension) is not int or ascension not in SUPPORTED_ASCENSIONS:
        raise ValueError("rl6_unsupported_ascension")
    return ascension


def _validate_terminal(ascension: int, result: str, floor: int, bosses: int) -> None:
    _validate_ascension(ascension)
    if result not in {"win", "loss"}:
        raise ValueError("rl6_invalid_natural_terminal")
    if type(floor) is not int or floor < 0:
        raise ValueError("rl6_invalid_terminal_floor")
    if type(bosses) is not int or bosses < 0 or bosses > BOSS_TOTALS[ascension]:
        raise ValueError("rl6_invalid_boss_witnesses")


def _episode_reward(ascension: int, result: str, floor: int, bosses: int) -> float:
    """reward.py ground truth for one natural terminal; never reimplemented here."""
    _validate_terminal(ascension, result, floor, bosses)
    reward, disposition = episode_reward({
        "identity": {"ascension": ascension},
        "outcome": {"status": "finished", "unknown": False,
                    "terminal": {"status": "observed", "result": result},
                    "max_observed_floor": floor,
                    "boss_clearance": {"count": bosses}},
    })
    if reward is None:
        raise ValueError(f"rl6_terminal_reward_{disposition}")
    if disposition != result:
        raise ValueError("rl6_terminal_reward_disposition")
    return float(reward)


def outcome_class_for_terminal(*, ascension: int, result: str, floor: int,
                               bosses_cleared: int = 0) -> int:
    """The unique class whose table value equals reward.py's value for this terminal.

    Raises when reward.py gives no reward (censored/unknown), or when the public
    terminal is outside the class space (e.g. an A0 floor-49 loss with 3 witnesses,
    which the old chain also refuses). A witness count is used exactly as given.
    """
    _validate_terminal(ascension, result, floor, bosses_cleared)
    reward = _episode_reward(ascension, result, floor, bosses_cleared)
    finish = finish_floor(ascension)
    candidates: list[int] = []
    if result == "win":
        candidates = [WIN_CLASS]
    elif ascension == 10 and floor >= finish:
        candidates = list(A10_FLOOR49_CLASSES)
    elif floor >= finish:
        # reward v2 saturates the floor term at the A0/A9 finish floor. Class 48
        # is the only loss class that covers later equal-floor-term losses.
        candidates = [FLOOR_CLASSES - 1]
    else:
        candidates = [floor]
        if floor == 35 and bosses_cleared == 1:
            candidates.append(GOLDEN_COMPASS_CLASS)
    values = outcome_reward_table(device=None, dtype=torch.float64)[ascension]
    matched = [label for label in candidates
               if math.isclose(reward, float(values[label]), abs_tol=1e-6)]
    if len(matched) != 1:
        raise ValueError("rl6_terminal_class_reward_mismatch")
    legal = legal_outcome_mask(ascension, floor, bosses_cleared)
    if not bool(legal[matched[0]]):
        raise ValueError("rl6_terminal_class_illegal")
    return matched[0]


def _standard_witnesses(floor: int) -> int:
    return sum(boss < floor for boss in BOSS_FLOORS)


def _terminal_cases(ascensions: Iterable[int]) -> list[TerminalCase]:
    cases: list[TerminalCase] = []
    for ascension in ascensions:
        _validate_ascension(ascension)
        finish = finish_floor(ascension)
        for floor in range(finish + 1):
            if ascension == 10 and floor == finish:
                # Floor 49 is representable only through the witness split.
                for bosses in (2, 3):
                    cases.append(TerminalCase(ascension, "loss", floor, bosses))
            else:
                cases.append(TerminalCase(ascension, "loss", floor,
                                          _standard_witnesses(floor)))
            if floor == 35:
                cases.append(TerminalCase(ascension, "loss", floor, 1))
        cases.append(TerminalCase(ascension, "win", finish, WIN_WITNESS_CAP[ascension]))
    return cases


@lru_cache(maxsize=1)
def _reward_rows() -> tuple[tuple[float, ...], ...]:
    rows: list[tuple[float, ...]] = []
    for ascension in SUPPORTED_ASCENSIONS:
        values = [0.0] * OUTCOME_CLASSES
        for label in range(FLOOR_CLASSES):
            values[label] = _episode_reward(ascension, "loss", label, CLASS_BOSS_WITNESSES[label])
        values[WIN_CLASS] = _episode_reward(
            ascension, "win", finish_floor(ascension), WIN_WITNESS_CAP[ascension])
        values[GOLDEN_COMPASS_CLASS] = _episode_reward(ascension, "loss", 35, 1)
        values[A10_FLOOR49_BOSS2_CLASS] = _episode_reward(ascension, "loss", 49, 2)
        values[A10_FLOOR49_BOSS3_CLASS] = _episode_reward(ascension, "loss", 49, 3)
        rows.append(tuple(values))
    return tuple(rows)


def outcome_reward_table(device: torch.device | str | None = None,
                         dtype: torch.dtype = torch.float32) -> Tensor:
    """[11, 53] class values, every entry built by `reward.episode_reward`.

    Values of classes that an ascension cannot reach (51/52 on A0-A9) are still
    finite so `(q - p) @ table` can never manufacture a NaN through 0 * value;
    legality is a separate mask.
    """
    return torch.tensor(_reward_rows(), dtype=dtype, device=device)


def class_reward_values(ascension: int = 0, device: torch.device | str | None = None,
                        dtype: torch.dtype = torch.float32) -> Tensor:
    """The [53] value row of one ascension (defaults to A0 for the old chain)."""
    _validate_ascension(ascension)
    return outcome_reward_table(device=device, dtype=dtype)[ascension]


def legal_outcome_mask(ascension: int, floor: int, bosses_cleared: int = 0, *,
                       device: torch.device | str | None = None) -> Tensor:
    """[53] bool mask of outcome classes still reachable at public progress.

    `floor` and `bosses_cleared` are the current public facts. A class is legal
    only while its terminal floor is still reachable (or already saturated for
    the classes that cover later floors) and the current witness count does not
    exceed the class's witness count: witnesses can only grow. The mask is
    therefore monotone in both arguments. Both are validated here, so callers
    cannot silently pass a negative floor or an impossible witness count.
    """
    _validate_ascension(ascension)
    if type(floor) is not int or floor < 0:
        raise ValueError("rl6_invalid_terminal_floor")
    if type(bosses_cleared) is not int or not 0 <= bosses_cleared <= BOSS_TOTALS[ascension]:
        raise ValueError("rl6_invalid_boss_witnesses")
    return legal_outcome_mask_batch(
        torch.tensor([ascension]), torch.tensor([floor]), torch.tensor([bosses_cleared]),
        device=device, validate=True)[0]


def legal_outcome_mask_batch(ascension: Tensor, floor: Tensor, bosses_cleared: Tensor, *,
                             device: torch.device | str | None = None,
                             validate: bool = False,
                             class_floors: Tensor | None = None,
                             class_witnesses: Tensor | None = None,
                             boss_totals: Tensor | None = None) -> Tensor:
    """Vectorised [B, 53] form of `legal_outcome_mask` (the GPU forward's path).

    ``validate=False`` (the CUDA-graph path) performs tensor-only arithmetic and
    never transfers a value to the host.  ``validate=True`` is the admission
    boundary used by the trainer/assembly and raises on out-of-range progress.

    ``class_floors``/``class_witnesses``/``boss_totals`` may be pre-registered
    module buffers.  When omitted, a per-device static cache supplies them; that
    fallback allocates once per device and never rebuilds a tensor from Python
    tuples on the hot path.
    """
    target = floor.device if device is None else torch.device(device)
    a = ascension.to(device=target, dtype=torch.long)
    f = floor.to(device=target, dtype=torch.long)
    b = bosses_cleared.to(device=target, dtype=torch.long)
    if a.ndim != 1 or f.shape != a.shape or b.shape != a.shape:
        raise ValueError("rl6_progress_batch_mismatch")
    fallback = (_static_mask_tables(target)
                if class_floors is None or class_witnesses is None
                or (validate and boss_totals is None) else None)
    if class_floors is None:
        class_floors = fallback[0]
    if class_witnesses is None:
        class_witnesses = fallback[1]
    if validate and boss_totals is None:
        boss_totals = fallback[3]
    floors = class_floors.to(device=target, dtype=torch.long)
    witnesses = class_witnesses.to(device=target, dtype=torch.long)
    if validate:
        if bool((a < 0).any()) or bool((a >= len(SUPPORTED_ASCENSIONS)).any()):
            raise ValueError("rl6_unsupported_ascension")
        if bool((f < 0).any()):
            raise ValueError("rl6_invalid_terminal_floor")
        totals = boss_totals.to(device=target, dtype=torch.long)
        if bool((b < 0).any()) or bool((b > totals[a]).any()):
            raise ValueError("rl6_invalid_boss_witnesses")
    # The mask itself stays a pure tensor expression for out-of-range inputs;
    # callers that need rejection use ``validate=True`` above.
    rows = a.shape[0]
    legal = torch.zeros((rows, OUTCOME_CLASSES), dtype=torch.bool, device=target)
    # Standard floors 0..47 stand for exactly that terminal floor.
    standard = floors[:FLOOR_CLASSES - 1]
    legal[:, :FLOOR_CLASSES - 1] = (
        (f[:, None] <= standard[None, :])
        & (b[:, None] <= witnesses[None, :FLOOR_CLASSES - 1]))
    # Class 48 covers every saturated floor for A0-A9; A10 floor 49 has its own
    # witness split, so on A10 class 48 ends at floor 48.
    legal[:, FLOOR_CLASSES - 1] = (
        (b <= witnesses[FLOOR_CLASSES - 1])
        & ((a != 10) | (f <= 48)))
    # Victory is reachable from every public state: it has no terminal-floor
    # bound (the final Boss floor is the end) and a public witness can only
    # appear, never disappear. `outcome_class_for_terminal` still checks the
    # terminal's own reward, so this does not admit a non-victory as class 49.
    legal[:, WIN_CLASS] = True
    # Golden Compass is exactly floor 35 with one witness.
    legal[:, GOLDEN_COMPASS_CLASS] = (f <= 35) & (b <= 1)
    # A10 floor-49 loss split, reachable only on A10. The floor term saturates,
    # so the class covers floor 49 and every later public floor.
    legal[:, A10_FLOOR49_BOSS2_CLASS] = (a == 10) & (b <= 2)
    legal[:, A10_FLOOR49_BOSS3_CLASS] = (a == 10) & (b <= 3)
    return legal


def verify_reward_parity(*, atol: float = 1e-6,
                         ascensions: Sequence[int] = SUPPORTED_ASCENSIONS) -> dict[str, object]:
    """Check every reachable natural terminal against reward.py, class by class.

    Coverage is exact: each ascension must exercise every legal class
    (51 for A0-A9, 53 for A10), so a missing or duplicated terminal fact fails
    here instead of being noticed only after a training run. Returns a small
    report for the test suite and for logging at admission time.
    """
    if not 0 < atol < 1:
        raise ValueError("rl6_invalid_reward_parity_tolerance")
    table = outcome_reward_table(dtype=torch.float64)
    seen: dict[int, list[int]] = {level: [] for level in ascensions}
    maximum = 0.0
    checked = 0
    for case in _terminal_cases(ascensions):
        reward = _episode_reward(case.ascension, case.result, case.floor, case.bosses_cleared)
        label = outcome_class_for_terminal(
            ascension=case.ascension, result=case.result, floor=case.floor,
            bosses_cleared=case.bosses_cleared)
        delta = abs(float(table[case.ascension, label]) - reward)
        maximum = max(maximum, delta)
        if delta > atol:
            raise ValueError(
                f"rl6_reward_parity_mismatch:{case.ascension}:{label}:{delta:.3e}")
        seen[case.ascension].append(label)
        checked += 1
    for level, labels in seen.items():
        expected = list(LEGAL_CLASS_INDICES[level])
        if sorted(labels) != expected:
            raise ValueError(f"rl6_reward_table_incomplete:{level}")
    return {"ascensions": len(tuple(ascensions)), "classes_checked": checked,
            "max_abs_delta": maximum}


def categorical_lambda_targets(probabilities: Tensor, boundary: Tensor | None, *,
                               terminal_class: int | None = None,
                               gae_lambda: float = 0.99,
                               ascension: int = 0) -> tuple[Tensor, Tensor]:
    """Exact frozen gamma=1 recursion over the discrete table (no extra rho).

    `probabilities` holds the T current states only; a non-terminal segment also
    supplies its confirmed successor distribution, a terminal one its checked
    class. The table is discrete, so `(q_t - p_t) . reward_table` is the exact
    scalar advantage (up to float rounding), with no HL-Gauss bin error.
    """
    values = probabilities.detach().float()
    if (values.ndim != 2 or values.shape[1] != OUTCOME_CLASSES or not 1 <= len(values) <= 64
            or not math.isfinite(gae_lambda) or not 0 <= gae_lambda <= 1):
        raise ValueError("rl6_invalid_segment_distribution_or_lambda")
    if terminal_class is not None:
        if type(terminal_class) is not int or not 0 <= terminal_class < OUTCOME_CLASSES:
            raise ValueError("rl6_invalid_terminal_class")
        if boundary is not None:
            raise ValueError("rl6_terminal_has_no_bootstrap")
        tail = torch.nn.functional.one_hot(torch.tensor(terminal_class, device=values.device),
                                           OUTCOME_CLASSES).float()
    elif boundary is None:
        raise ValueError("rl6_nonterminal_requires_confirmed_boundary")
    else:
        tail = boundary.detach().to(device=values.device, dtype=torch.float32)
    if (not bool(torch.isfinite(values).all()) or bool((values < 0).any())
            or not torch.allclose(values.sum(1), torch.ones_like(values[:, 0]), atol=1e-5)):
        raise ValueError("rl6_invalid_segment_probability_mass")
    if (tail.shape != (OUTCOME_CLASSES,) or not bool(torch.isfinite(tail).all())
            or bool((tail < 0).any())
            or not torch.isclose(tail.sum(), tail.new_tensor(1), atol=1e-5)):
        raise ValueError("rl6_invalid_segment_probability_mass")
    targets = torch.empty_like(values)
    targets[-1] = tail
    for index in range(len(values) - 2, -1, -1):
        targets[index] = (1 - gae_lambda) * values[index + 1] + gae_lambda * targets[index + 1]
    advantages = (targets - values) @ class_reward_values(ascension, device=values.device)
    return targets, advantages


def discrete_lambda_targets(probabilities: Tensor, boundary: Tensor | None, *,
                            terminal_class: int | None = None,
                            gae_lambda: float = 0.99,
                            ascension: int = 0) -> tuple[Tensor, Tensor]:
    """Caller-facing name for the discrete categorical lambda target generator.

    The target is a ``[T, 53]`` soft distribution for TD rows and a one-hot row
    for a terminal row; :func:`rl6_ppo_step` consumes it directly through
    ``Rl6PpoTargets.outcome_soft`` while hard terminal labels remain in
    ``outcome_classes``.
    """
    return categorical_lambda_targets(
        probabilities, boundary, terminal_class=terminal_class,
        gae_lambda=gae_lambda, ascension=ascension)


class _AttentionReadout(nn.Module):
    """One learned query over the scene, then a small MLP on [pooled; mean]."""

    def __init__(self, d_model: int, hidden: int, out_features: int, n_heads: int) -> None:
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.attention = nn.MultiheadAttention(d_model, n_heads, dropout=0.0,
                                               batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(2 * d_model, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, out_features))
        final = cast(nn.Linear, self.mlp[-1])
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    def readout(self, scene: Tensor, key_padding_mask: Tensor, mean: Tensor,
                shift: Tensor | None, *, fp32_mlp: bool = False) -> Tensor:
        query = self.query.to(dtype=scene.dtype).expand(scene.shape[0], -1, -1)
        pooled, _ = self.attention(
            query, scene, scene,
            key_padding_mask=key_padding_mask, need_weights=False)
        if fp32_mlp:
            with torch.autocast(device_type=scene.device.type, enabled=False):
                fused = torch.cat((pooled[:, 0].float(), mean.float()), dim=1)
                hidden = self.mlp[0](fused)
                if shift is not None:
                    hidden = hidden + shift.float()
                return cast(Tensor, self.mlp[1:](hidden))
        hidden = self.mlp[0](torch.cat((pooled[:, 0], mean), dim=1))
        if shift is not None:
            hidden = hidden + shift.to(hidden.dtype)
        return cast(Tensor, self.mlp[1:](hidden))


class Rl6OutcomeHpHeads(nn.Module):
    """Shared scene readout with independent outcome and HP MLPs.

    The value-config projection is a single zero-initialized linear from the
    sampling configuration to `2 * hidden` (outcome half, HP half). At control
    (config 0, or `config=None`) its shift is exactly zero, so a head snapshot
    without the input keeps the same function until the projection is trained.
    `fp32_readout` runs the query attention and both MLPs in strict FP32 with
    autocast off and returns FP32 outputs, independent of the trunk's BF16
    stream (learner/EMA/inference parity).
    """

    def __init__(self, d_model: int, num_classes: int = OUTCOME_CLASSES,
                 value_config_dim: int = 0, *, hidden: int = 256, n_heads: int = 4,
                 init_frequencies: Sequence[float] | None = None,
                 fp32_readout: bool = True) -> None:
        super().__init__()
        if d_model <= 0 or num_classes <= 0 or hidden <= 0 or n_heads <= 0:
            raise ValueError("rl6_invalid_head_shape")
        if d_model % n_heads:
            raise ValueError("rl6_head_width_not_divisible_by_heads")
        if value_config_dim < 0:
            raise ValueError("rl6_invalid_value_config_dim")
        self.d_model = d_model
        self.num_classes = num_classes
        self.value_config_dim = value_config_dim
        self.fp32_readout = bool(fp32_readout)
        # Static outcome-mask tables travel with the module (non-persistent:
        # they are constants, not learned state) so a captured forward reads
        # them on-device without a per-call host-to-device construction.
        self.register_buffer("_outcome_class_index",
                             torch.arange(OUTCOME_CLASSES, dtype=torch.long),
                             persistent=False)
        self.register_buffer("_outcome_floor",
                             torch.tensor(CLASS_FLOORS, dtype=torch.long),
                             persistent=False)
        self.register_buffer("_outcome_clears",
                             torch.tensor(CLASS_BOSS_WITNESSES, dtype=torch.long),
                             persistent=False)
        self.register_buffer("_outcome_act",
                             torch.tensor([10 if index in A10_FLOOR49_CLASSES
                                           else 0
                                           for index in range(OUTCOME_CLASSES)],
                                          dtype=torch.long), persistent=False)
        self.register_buffer("_outcome_is_win",
                             torch.tensor([index == WIN_CLASS
                                           for index in range(OUTCOME_CLASSES)],
                                          dtype=torch.bool), persistent=False)
        self.register_buffer("_outcome_a10_only",
                             torch.tensor([index in A10_FLOOR49_CLASSES
                                           for index in range(OUTCOME_CLASSES)],
                                          dtype=torch.bool), persistent=False)
        self.register_buffer(
            "_outcome_boss_totals",
            torch.tensor([BOSS_TOTALS[level] for level in range(11)],
                         dtype=torch.long), persistent=False)
        self.outcome = _AttentionReadout(d_model, hidden, num_classes, n_heads)
        self.hp = _AttentionReadout(d_model, hidden, 1, n_heads)
        if init_frequencies is not None:
            counts = torch.as_tensor(list(init_frequencies), dtype=torch.float32)
            if counts.shape != (num_classes,) or not bool(torch.isfinite(counts).all()):
                raise ValueError("rl6_invalid_outcome_frequencies")
            with torch.no_grad():
                cast(nn.Linear, self.outcome.mlp[-1]).bias.copy_((counts + 1e-3).log())
        if value_config_dim:
            self.value_config_input = nn.Linear(value_config_dim, 2 * hidden, bias=False)
            nn.init.zeros_(self.value_config_input.weight)

    @property
    def has_value_config(self) -> bool:
        return self.value_config_dim > 0

    def config_shifts(self, config: Tensor | None, rows: int
                      ) -> tuple[Tensor | None, Tensor | None]:
        """(outcome, HP) first-layer shifts from a [rows, value_config_dim] config."""
        if not self.has_value_config:
            if config is not None:
                raise ValueError("rl6_value_config_given_to_heads_without_it")
            return None, None
        hidden = self.outcome.mlp[0].out_features
        if config is None:
            return None, None
        if config.shape != (rows, self.value_config_dim):
            raise ValueError("rl6_value_config_batch_mismatch")
        table = self.value_config_input.weight
        values = config.to(device=table.device, dtype=table.dtype)
        shift = torch.nn.functional.linear(values, table)
        return shift[:, :hidden], shift[:, hidden:]

    def forward(self, scene: Tensor, valid: Tensor, mean: Tensor | None = None,
                config: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """[B, L, d] scene and [B, L] bool valid -> (FP32 logits, FP32 HP)."""
        if scene.ndim != 3 or scene.shape[-1] != self.d_model:
            raise ValueError("rl6_head_scene_shape_mismatch")
        if valid.shape != scene.shape[:2] or valid.dtype is not torch.bool:
            raise ValueError("rl6_head_valid_mask_mismatch")
        # No host-side `valid.any()` here: graph capture must stay sync-free.  A
        # row without valid tokens is rejected by the batch assembly contract.
        if mean is None:
            denominator = valid.sum(1, keepdim=True).clamp(min=1)
            mean = (scene * valid.unsqueeze(-1)).sum(1) / denominator
        if mean.shape != (scene.shape[0], self.d_model):
            raise ValueError("rl6_head_mean_shape_mismatch")
        shifts = self.config_shifts(config, scene.shape[0])
        outcome_shift, hp_shift = shifts
        padding = ~valid
        if self.fp32_readout:
            # Run query cross-attention in the trunk's BF16 autocast stream so
            # A100 executes FlashAttention-2 BF16 instead of FP32 fmha backward,
            # then keep both readout MLPs and the 53-class/HP outputs strict FP32.
            logits = self.outcome.readout(
                scene, padding, mean, outcome_shift, fp32_mlp=True)
            hp = self.hp.readout(
                scene, padding, mean, hp_shift, fp32_mlp=True)
        else:
            logits = self.outcome.readout(scene, padding, mean, outcome_shift)
            hp = self.hp.readout(scene, padding, mean, hp_shift)
        return logits.float(), hp[:, 0].float()
