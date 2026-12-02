"""Requested-token scoring, reference KL, and finite score-centering gradients."""

from argparse import Namespace

import pytest
import torch
from tests.fast.fixtures.score_centering_fixtures import _args

from miles.backends.training_utils import parallel
from miles.backends.training_utils.loss.hub import score_centering_loss as loss_module
from miles.backends.training_utils.loss.hub.score_centering_loss import _regularization
from miles.backends.training_utils.parallel import GroupInfo, ParallelState


@pytest.fixture
def single_rank(monkeypatch: pytest.MonkeyPatch) -> None:
    singleton = GroupInfo(rank=0, size=1, group=None)
    monkeypatch.setattr(
        parallel,
        "_parallel_state",
        ParallelState(
            **{name: singleton for name in ("intra_dp", "intra_dp_cp", "cp", "tp", "pp", "ep", "etp", "indep_dp")}
        ),
    )


@pytest.mark.parametrize("with_support", [False, True])
def test_candidate_scoring_preserves_requested_layout(single_rank: None, with_support: bool) -> None:
    logits = torch.tensor([[0.2, -0.3, 0.8, 0.4, 10.0]], requires_grad=True)
    args = Namespace(
        train_backend="megatron",
        backend=Namespace(vocab_size=4),
        rollout_temperature=0.7,
    )
    ids = torch.tensor([[3, -1, 2, 3]])
    support_ids = torch.tensor([[1, 2, 3]]) if with_support else None
    selected, entropy = loss_module.score_candidates(
        args, logits, token_ids=ids, support_ids=support_ids, chunk_size=2, with_entropy=True
    )
    allowed = torch.tensor([[not with_support, True, True, True]])
    logp = (logits[:, :4] / 0.7).masked_fill(~allowed, -torch.inf).log_softmax(-1)
    expected = logp.gather(-1, ids.clamp_min(0)).masked_fill(ids < 0, 0)
    expected_entropy = -(logp.exp() * logp.masked_fill(~allowed, 0)).sum(-1)
    torch.testing.assert_close(selected, expected)
    torch.testing.assert_close(entropy, expected_entropy)
    weights = torch.tensor([[0.3, 0.0, -0.5, 1.1]])
    actual = torch.autograd.grad((selected * weights).sum() + 0.2 * entropy.sum(), logits, retain_graph=True)[0]
    reference = torch.autograd.grad((expected * weights).sum() + 0.2 * expected_entropy.sum(), logits)[0]
    torch.testing.assert_close(actual, reference)


@pytest.mark.parametrize("replay", [False, True])
def test_loss_retains_full_vocabulary_kl_scores(single_rank: None, replay: bool) -> None:
    args = _args(
        vocab_size=4,
        use_kl_loss=True,
        use_sampling_support_replay=replay,
        use_unbiased_kl=False,
        kl_loss_type="k2",
        kl_loss_coef=0.1,
    )
    logits = torch.tensor([[[0.2, -0.3, 0.8, 0.4, 10.0], [0.0] * 5]], requires_grad=True)
    batch = dict(
        total_lengths=[2],
        response_lengths=[1],
        unconcat_tokens=[torch.tensor([0, 2])],
        loss_masks=[torch.ones(1)],
        rollout_topk_token_ids=[torch.tensor([[3, 2, -1]])],
        rollout_topk_log_probs=[torch.tensor([[0.4, 0.6, 0.0]]).log()],
        rollout_log_probs=[torch.tensor([0.6]).log()],
        advantages=[torch.zeros(1)],
        ref_log_probs=[torch.tensor([-1.7])],
    )
    loss, metrics = loss_module.score_centering_loss_function(args, batch, logits, torch.mean)
    full = (logits[0, 0, :4] / 0.7).log_softmax(-1)[2]
    expected_kl = (full + 1.7).square() / 2
    torch.testing.assert_close(metrics["kl_loss"], expected_kl.detach())
    torch.testing.assert_close(loss, 0.1 * expected_kl)
    actual = torch.autograd.grad(loss, logits, retain_graph=True)[0]
    torch.testing.assert_close(actual, torch.autograd.grad(0.1 * expected_kl, logits)[0])


@pytest.mark.parametrize("kind", ["k1", "k2", "k3", "low_var_kl"])
@pytest.mark.parametrize("unbiased", [False, True])
def test_reference_kl_matches_full_vocabulary_gradient(kind: str, unbiased: bool) -> None:
    logits = torch.tensor([0.2, -0.3, 0.8], requires_grad=True)
    full = logits.log_softmax(-1)[0:1]
    support = logits[:2].log_softmax(-1)[0:1]
    rollout = torch.tensor([-0.5])
    reference = torch.tensor([-1.3])
    args = Namespace(use_kl_loss=True, use_unbiased_kl=unbiased, kl_loss_type=kind, kl_loss_coef=0.1)
    loss, _ = _regularization(
        args,
        None,
        support,
        rollout,
        torch.tensor([True]),
        torch.mean,
        kl_log_probs=full,
        ref_log_probs=reference,
    )
    difference = full - reference
    if kind == "k1":
        expected = difference
    elif kind == "k2":
        expected = difference.square() / 2
    else:
        expected = (-difference).exp() - 1 + difference
    if unbiased:
        expected = expected * (support - rollout).exp()
    if kind == "low_var_kl":
        expected = expected.clamp(-10, 10)
    expected = 0.1 * expected.mean()
    torch.testing.assert_close(loss, expected)
    actual_gradient = torch.autograd.grad(loss, logits, retain_graph=True)[0]
    torch.testing.assert_close(actual_gradient, torch.autograd.grad(expected, logits)[0])


@pytest.mark.parametrize("coefficient", [0.0, 0.1])
@pytest.mark.parametrize("unbiased", [False, True])
def test_extreme_reference_kl_has_finite_loss_and_gradients(coefficient: float, unbiased: bool) -> None:
    log_probs = torch.tensor([-100.0, -1.0, -torch.inf, -0.5], requires_grad=True)
    reference = torch.tensor([0.0, -0.8, -torch.inf, -torch.inf])
    rollout = torch.tensor([-200.0, -1.1, -torch.inf, -torch.inf])
    args = Namespace(use_kl_loss=True, use_unbiased_kl=unbiased, kl_loss_type="k3", kl_loss_coef=coefficient)
    loss, metrics = _regularization(
        args,
        None,
        log_probs,
        rollout,
        torch.tensor([True, True, False, True]),
        torch.mean,
        kl_log_probs=None,
        ref_log_probs=reference,
    )
    assert torch.isfinite(loss)
    assert torch.isfinite(metrics["kl_loss"])
    if coefficient:
        loss.backward()
        assert torch.isfinite(log_probs.grad).all()
        assert log_probs.grad[0] == log_probs.grad[2] == log_probs.grad[3] == 0
        assert log_probs.grad[1] != 0
    else:
        assert loss == 0


def test_identical_full_vocabulary_policies_have_zero_kl_under_replay() -> None:
    logits = torch.tensor([0.2, -0.3, 0.8], requires_grad=True)
    full = logits.log_softmax(-1)[0:1]
    support = logits[:2].log_softmax(-1)[0:1]
    args = Namespace(use_kl_loss=True, use_unbiased_kl=False, kl_loss_type="k2", kl_loss_coef=0.1)
    loss, metrics = _regularization(
        args,
        None,
        support,
        support.detach(),
        torch.tensor([True]),
        torch.mean,
        kl_log_probs=full,
        ref_log_probs=full.detach(),
    )
    assert metrics["kl_loss"] == 0
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits))
