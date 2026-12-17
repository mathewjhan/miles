"""Support scoring against an independent dense masked-softmax oracle."""

import pytest
import torch

from miles.backends.training_utils.loss.hub.score_centering import selected_log_probs_and_entropy


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16])
@pytest.mark.parametrize("temperature", [0.7, 1.3])
@pytest.mark.parametrize("chunk_size", [1, -1])
@pytest.mark.parametrize("with_entropy", [False, True])
@pytest.mark.parametrize(
    "ids",
    [
        [[3, 3, 7, 11], [8, 8, -1, -1], [2, -1, -1, -1], [7, 7, 3, -1]],
        [[11, 3, 3, -1, 11], [8, 8, -1, 8, 8], [-1, 2, 2, -1, 0], [3, 3, 7, -1, 7]],
    ],
    ids=["all_candidates", "subset_with_repeats"],
)
def test_support_scores_gradients_and_saved_state(dtype, temperature, chunk_size, with_entropy, ids):
    logits = torch.randn(4, 31, generator=torch.Generator().manual_seed(72), dtype=dtype).requires_grad_()
    ids = torch.tensor(ids)
    support_ids = torch.tensor([[3, 7, 11], [8, -1, -1], [-1, -1, -1], [7, 3, -1]])
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(
        lambda value: saved.append(value.shape) or value, lambda value: value
    ):
        actual, entropy = selected_log_probs_and_entropy(
            logits,
            ids,
            vocab_size=29,
            temperature=temperature,
            chunk_size=chunk_size,
            with_entropy=with_entropy,
            support_ids=support_ids,
        )
    assert all(31 not in shape for shape in saved)
    reference_logits = logits.detach().clone().requires_grad_()
    support = torch.zeros_like(logits, dtype=torch.bool)
    for row in range(len(ids)):
        support[row, support_ids[row][support_ids[row] >= 0]] = True
    active = support.any(-1)
    dtype_work = torch.float64 if dtype == torch.float64 else torch.float32
    work = (reference_logits.to(dtype_work) / temperature).masked_fill(~support, -torch.inf)
    work = torch.where(active[:, None], work, 0.0)
    logp = work.log_softmax(-1)
    reference = logp.gather(-1, ids.clamp_min(0)).masked_fill((ids < 0) | ~active[:, None], 0)
    safe_logp = logp.masked_fill(~support, 0)
    expected_entropy = -(logp.exp() * safe_logp).sum(-1) if with_entropy else entropy.new_zeros(4)
    weights = torch.randn(actual.shape, generator=torch.Generator().manual_seed(4), dtype=dtype_work)
    ((actual * weights).sum() - 0.2 * entropy.sum()).backward()
    ((reference * weights).sum() - 0.2 * expected_entropy.sum()).backward()
    tolerance = 0.02 if dtype == torch.bfloat16 else (1e-12 if dtype == torch.float64 else 2e-6)
    torch.testing.assert_close(actual, reference, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(entropy, expected_entropy, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(logits.grad, reference_logits.grad, atol=tolerance, rtol=tolerance)
    assert torch.count_nonzero(logits.grad[~support]) == 0


@pytest.mark.parametrize("num_rows", [0, 2])
@pytest.mark.parametrize("token_id", [0, -1])
def test_empty_support_response(num_rows, token_id):
    logits = torch.zeros(num_rows, 31, requires_grad=True)
    selected, entropy = selected_log_probs_and_entropy(
        logits,
        torch.full((num_rows, 4), token_id, dtype=torch.long),
        support_ids=torch.empty(num_rows, 0, dtype=torch.long),
        with_entropy=True,
    )
    (selected.sum() + entropy.sum()).backward()
    torch.testing.assert_close(selected, torch.zeros(num_rows, 4))
    torch.testing.assert_close(entropy, torch.zeros(num_rows))
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits))


@pytest.mark.parametrize("field", ["token_ids", "support_ids"])
@pytest.mark.parametrize("bad_ids", [[0, 1], [[0]], [[0, 5], [0, 1]], [[0, -2], [0, 1]]])
def test_scoring_validates_id_tensors(field, bad_ids):
    ids = {"token_ids": torch.zeros(2, 1, dtype=torch.long), "support_ids": torch.zeros(2, 1, dtype=torch.long)}
    ids[field] = torch.tensor(bad_ids)
    with pytest.raises(ValueError, match="token ID"):
        selected_log_probs_and_entropy(torch.zeros(2, 8), vocab_size=5, **ids)
