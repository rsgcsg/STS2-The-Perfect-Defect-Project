from types import SimpleNamespace

import pytest
import torch

from spire.learning import _normalize
from spire.learning.objective import _outcome, _policy, returns


def test_clock_cost_does_not_discount_immediate_payout():
    # One budget outcome class can cover multiple factual rewards.
    rewards = torch.zeros(53)
    rewards[49], rewards[48] = 1., .7
    steps = [SimpleNamespace(combat=c, hp_target=hp, reward=.8, outcome_class=48)
             for c, hp in [(True, 20), (True, 17), (False, 14), (True, 0)]]
    prior = torch.zeros((4, 53))
    prior[:, 49] = 1
    soft, hp = returns(steps, prior, rewards, .995)
    torch.testing.assert_close(soft.sum(1), torch.ones(4))
    assert float(soft[-1] @ rewards) == pytest.approx(.8)
    assert float(soft[-2] @ rewards) == pytest.approx((.99 * .8 + .01) * .995 ** .001)
    assert hp.tolist() == [17, 17, 14, 0]
    undiscounted, _ = returns(steps, prior, rewards, 1.)
    assert undiscounted[-1, 48] == 1


def test_forced_action_survives_padding_without_policy_weight():
    valid = torch.tensor([[True, False], [True, True], [True, True]])
    rows = [SimpleNamespace(inputs=SimpleNamespace(action_valid=v[None]),
                            action=0, logp=-float(v.sum().log()), combat=False) for v in valid]
    scores = torch.zeros(3, 2, requires_grad=True)
    norm = _normalize(rows, torch.tensor([100., 2., 4.]))
    assert norm.tolist() == [0., -1., 1.]
    loss, diff = _policy(scores, valid, rows, norm)
    loss.backward()
    assert diff == 0 and scores.grad[0].abs().sum() == 0
    assert scores.grad[1:].abs().sum() > 0
    rows[1].logp = -.1
    with pytest.raises(ValueError, match="sampled"):
        _policy(scores, valid, rows, norm)


def test_excluded_logits_have_no_gradient_and_empty_target_is_rejected():
    logits = torch.tensor([[-torch.inf, 1., 0.]], requires_grad=True)
    ce = _outcome(logits, torch.tensor([[.3, .7, .0]]))
    ce.sum().backward()
    assert torch.isfinite(logits.grad).all() and logits.grad[0, 0] == 0
    with pytest.raises(ValueError, match="reachable"):
        _outcome(logits, torch.tensor([[1., 0., 0.]]))


@pytest.fixture
def sample():
    from spire.learning.critic import Critic, predict
    from spire.learning.targets import Segment, derive_targets
    from spire.p1 import Vocabulary
    from spire.players.actor import Actor
    from spire.players.batch import CPU_BATCH_SIZE, pack
    from spire.players.features import prepare
    from tests.test_player import FRAME, VOCAB

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(91)
        actor, critic = Actor(), Critic()
    vocab = Vocabulary.loads(VOCAB)
    rows, segments = [], []
    # The middle block is a combat cut with no policy or HP supervision.
    for i, n in enumerate((CPU_BATCH_SIZE, CPU_BATCH_SIZE, 3)):
        inputs = [prepare(FRAME, vocab, actor.config, step=j, budget=8192,
                          include_progress=True) for j in range(n)]
        if i == 1:
            for row in inputs:
                row.action_valid[0, 1] = False
        with torch.no_grad():
            pred = predict(actor, critic, pack(inputs), retention=.995)
            logp = pred.scores.log_softmax(1)[:, 0]
        rows.extend(SimpleNamespace(inputs=row, action=0, logp=float(p), combat=True)
                    for row, p in zip(inputs, logp, strict=True))
        tail = dict(successor=pred.probabilities[0]) if i == 1 else dict(outcome_class=49)
        segments.append(Segment(i, 0, pred.value, pred.probabilities, [0.] * (n - 1) + [float(i != 1)],
                                [True] * n, [20.] * n, [1 if i == 1 else 2] * n, **tail))
    recorded = torch.cat([s.values for s in segments]), torch.cat([s.probabilities for s in segments])
    return actor, critic, rows, derive_targets(segments, .995), recorded


def test_rank_contributions_cover_the_full_batch_once(sample):
    from spire.learning.objective import accumulate, apply_gradients
    from spire.players.batch import CPU_BATCH_SIZE as width

    actor, critic, rows, targets, recorded = sample
    params = [*actor.parameters(), *critic.parameters()]
    optimizer = torch.optim.SGD(params, lr=.001)
    full = accumulate(actor, critic, rows, targets, .995, recorded=recorded)
    reference = [p.grad for p in params]
    optimizer.zero_grad(set_to_none=True)
    parts = [accumulate(actor, critic, rows, targets, .995, recorded=recorded,
                        rank=rank, world_size=2) for rank in range(2)]
    assert [m["rows"] for m in parts] == [width + 3, width]
    assert [m["policy_rows"] for m in parts] == [width + 3, 0]
    assert [m["terminal_rows"] for m in parts] == [2, 0]
    assert [m["hp_valid_rows"] for m in parts] == [width + 3, 0]
    for key, total in full.items():
        reduce = max if key.endswith("_max_error") else sum
        assert reduce(m[key] for m in parts) == pytest.approx(total)
    for p, grad in zip(params, reference, strict=True):
        torch.testing.assert_close(p.grad, grad, rtol=1e-5, atol=1e-6)
    norms = apply_gradients(actor, critic, optimizer)
    assert min(norms.values()) > 0


def test_empty_rank_and_stale_behavior_rejected(sample):
    from spire.learning.objective import accumulate

    actor, critic, rows, targets, recorded = sample
    for rank, size in [(0, 4), (3, 4), (-1, 2), (2, 2), (True, 2), (0, 0)]:
        with pytest.raises(ValueError, match="rank"):
            accumulate(actor, critic, rows, targets, .995, rank=rank, world_size=size)
    from spire.players.batch import CPU_BATCH_SIZE
    recorded[1][CPU_BATCH_SIZE, 0] += .01
    with pytest.raises(ValueError, match="fresh critic"):
        accumulate(actor, critic, rows, targets, .995, rank=1, world_size=2, recorded=recorded)
    assert all(p.grad is None for p in actor.parameters())


@pytest.mark.parametrize("recipe", [
    {"learner_device": "auto"}, {"learner_device": None},
    {"learner_device": "mps", "learners": 2}, {"learner_device": "cuda:0", "learners": 3},
])
def test_no_implicit_device_or_multi_accelerator(recipe):
    from spire.learning.multibatch import device_for

    with pytest.raises(ValueError, match="learner"):
        device_for(recipe, require_available=False)


def test_cold_read_without_device_and_no_fallback(monkeypatch):
    from spire.learning.multibatch import device_for

    recipe = {"learner_device": "mps"}
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
    assert device_for(recipe, require_available=False).type == "mps"
    assert device_for({}, require_available=True).type == "cpu"
    with pytest.raises(ValueError, match="unavailable"):
        device_for(recipe, require_available=True)
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    with pytest.raises(ValueError, match="FALLBACK"):
        device_for(recipe, require_available=True)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires Metal")
def test_mps_contribution_matches_cpu_and_repeats_with_reused_ids(sample):
    from spire.learning.multibatch import _single

    actor, critic, rows, targets, recorded = sample
    params = [*actor.parameters(), *critic.parameters()]

    def compute(device):
        for param in params:
            param.grad = None
        metrics = _single(actor, critic, torch.device(device), rows, targets, .995,
                          recorded=tuple(x.double() for x in recorded), sampler=None)
        assert metrics["rows"] == len(rows)
        assert all(p.device.type == "cpu" for p in params)
        return [p.grad for p in params]

    expected = compute("cpu")
    first = compute("mps")
    second = compute("mps")
    for cpu, gpu, again in zip(expected, first, second, strict=True):
        if cpu is None:
            assert gpu is again is None
        else:
            torch.testing.assert_close(cpu, gpu, rtol=1e-4, atol=1e-6)
            assert torch.equal(gpu, again)


@pytest.mark.parametrize("bad", [False, -1, 1e-50, 1e40, 10**400, float("nan"), float("inf"), None, "0.1"])
def test_joint_loss_rejects_invalid_coefficients(bad):
    from spire.learning.objective import Loss
    with pytest.raises(ValueError, match="hp_coef"):
        Loss(hp_coef=bad)


def test_native_loss_is_complete_or_historical():
    from dataclasses import asdict
    from spire.learning.objective import Loss

    assert Loss.from_recipe({}) == Loss()
    changed = Loss(hp_coef=0., entropy_coef=.02)
    assert Loss.from_recipe({"loss": asdict(changed)}) == changed
    for values in [None, {"hp_coef": 0}, dict(asdict(changed), extra=0)]:
        with pytest.raises(ValueError, match="coefficients"):
            Loss.from_recipe({"loss": values})
    with pytest.raises(ValueError, match="critic"):
        Loss(value_coef=0., terminal_coef=0., hp_coef=0.)


def test_zero_hp_weight_only_removes_its_direct_loss(sample):
    from spire.learning.objective import Loss, accumulate

    actor, critic, rows, targets, recorded = sample
    def run(coef):
        actor.zero_grad(set_to_none=True)
        critic.zero_grad(set_to_none=True)
        metrics = accumulate(actor, critic, rows, targets, .995, recorded=recorded, coefficients=coef)
        return metrics, {k: p.grad for k, p in critic.named_parameters()}

    base, orig = run(Loss())
    altered, no_hp = run(Loss(hp_coef=0))
    assert altered == base and base["hp_valid_rows"] > 0
    assert any(grad is not None and grad.abs().max() > 0
               for name, grad in orig.items() if name.startswith("hp."))
    for name, grad in no_hp.items():
        if grad is None or orig[name] is None:
            assert grad is orig[name] is None
        elif name.startswith("hp."):
            assert not grad.count_nonzero()
        else:
            assert torch.equal(grad, orig[name])


def test_cuda_workers_use_distinct_visible_indices_and_refuse_a_partial_group(monkeypatch):
    from spire.learning.multibatch import device_for
    from spire.learning.objective import microbatch_size

    recipe = {"learner_device": "cuda", "learners": 2}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    assert device_for(recipe, require_available=False, rank=1) == torch.device("cuda:1")
    with pytest.raises(ValueError, match="visible CUDA"):
        device_for(recipe, require_available=True, rank=0)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    devices = [device_for(recipe, require_available=True, rank=i) for i in range(2)]
    assert devices == [torch.device("cuda:0"), torch.device("cuda:1")]
    assert all(microbatch_size(d) == 64 for d in devices)
    for bad in (-1, 2, False):
        with pytest.raises(ValueError, match="rank"):
            device_for(recipe, require_available=True, rank=bad)
    with pytest.raises(ValueError, match="single learner"):
        device_for({"learner_device": "cuda"}, require_available=True)
