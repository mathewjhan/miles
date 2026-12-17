"""TP=2, CP=2 parity on CPU/Gloo and opt-in four-GPU NCCL."""

import os
from argparse import Namespace
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from tests.ci.ci_register import register_cpu_ci

from miles.backends.training_utils.data.context_parallel import (
    get_sum_of_sample_mean,
    slice_log_prob_with_cp,
    slice_with_cp,
)
from miles.backends.training_utils.loss.hub.logit_processors import get_log_probs_and_entropy
from miles.backends.training_utils.loss.hub.score_centering import (
    ScoreCenteringInputs,
    score_centering_loss,
    selected_log_probs_and_entropy,
)
from miles.backends.training_utils.loss.hub.score_centering_loss import score_centering_loss_function
from miles.backends.training_utils.parallel import GroupInfo, ParallelState, set_parallel_state
from miles.utils.sampling_mask import RolloutSamplingMask

register_cpu_ci(est_time=40, suite="stage-b-cpu", labels=["algorithm", "precision"])

# (total lengths, response lengths, loss masks). Packed samples; the last has no response.
_PACKED = ([5, 9, 3], [2, 3, 0], [[1, 0], [1, 1, 1], []])
# One sample whose response lies in the second CP half, so all-gather CP rank 0 scores no row.
_LATE_RESPONSE = ([9], [2], [[1, 1]])


def _layout(parts: list[torch.Tensor], args: Namespace, cp_rank: int) -> torch.Tensor:
    if args.allgather_cp:
        if args.qkv_format == "bshd":
            return torch.stack([F.pad(part, (0, 0, 0, 12 - part.size(0))).chunk(2)[cp_rank] for part in parts])
        full = torch.cat(parts)
        full = F.pad(full, (0, 0, 0, full.size(0) % 2))
        return full.chunk(2)[cp_rank].unsqueeze(0)
    pieces = [slice_with_cp(part, 0, args.qkv_format, 12) for part in parts]
    return torch.stack(pieces) if args.qkv_format == "bshd" else torch.cat(pieces).unsqueeze(0)


def _check_selected(tp: GroupInfo, dtype: torch.dtype, device: torch.device, *, with_support: bool) -> None:
    full = (
        torch.randn(4, 8, generator=torch.Generator().manual_seed(31)).to(device=device, dtype=dtype).requires_grad_()
    )
    local = full.detach()[:, tp.rank * 4 : (tp.rank + 1) * 4].clone().requires_grad_()
    ids = torch.tensor([[0, 3, 6, -1], [1, 4, 4, 1], [6, 3, -1, -1], [5, 2, 4, 6]], device=device)
    support_ids = None
    if with_support:
        support_ids = torch.tensor(
            [[6, 0, 3, -1, -1], [4, 1, 0, -1, -1], [-1, -1, -1, -1, -1], [4, 5, 2, 6, 0]], device=device
        )
    with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as all_reduce:
        actual, entropy = selected_log_probs_and_entropy(
            local,
            ids,
            group=tp.group,
            vocab_size=7,
            temperature=0.7,
            chunk_size=2,
            with_entropy=True,
            support_ids=support_ids,
        )
    scored_ids = torch.cat((ids, support_ids), dim=-1) if with_support else ids
    expected_sizes = [sum(len(set(row[row >= 0].tolist())) for row in chunk) for chunk in scored_ids.split(2)]
    if not with_support:
        # Maximum, denominator, and entropy each reduce one scalar per row.
        expected_sizes.extend(chunk.size(0) for chunk in ids.split(2) for _ in range(3))
    assert sorted(call.args[0].numel() for call in all_reduce.call_args_list) == sorted(expected_sizes)
    support = torch.ones(4, 7, dtype=torch.bool, device=device)
    if support_ids is not None:
        support.zero_()
        for row in range(len(ids)):
            support[row, support_ids[row][support_ids[row] >= 0]] = True
    active = support.any(-1, keepdim=True)
    work = (full.float()[:, :7] / 0.7).masked_fill(~support, -torch.inf)
    logp = torch.where(active, work, 0.0).log_softmax(-1)
    reference = logp.gather(-1, ids.clamp_min(0)).masked_fill((ids < 0) | ~active, 0)
    expected_entropy = -(logp.exp() * logp.masked_fill(~support, 0)).sum(-1)
    torch.testing.assert_close(entropy, expected_entropy, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(actual, reference, atol=1e-6, rtol=1e-6)
    weights = torch.randn(4, 4, generator=torch.Generator().manual_seed(41)).to(device)
    ((actual * weights).sum() - 0.2 * entropy.sum()).backward()
    ((reference * weights).sum() - 0.2 * expected_entropy.sum()).backward()
    expected = full.grad[:, tp.rank * 4 : (tp.rank + 1) * 4]
    torch.testing.assert_close(
        local.grad,
        expected,
        atol=0.01 if dtype == torch.bfloat16 else 1e-6,
        rtol=0.01 if dtype == torch.bfloat16 else 1e-6,
    )


def _check_loss(
    tp: GroupInfo,
    cp: GroupInfo,
    layout: str,
    mode: str,
    device: torch.device,
    replay: bool = False,
    use_kl: bool = True,
    dtype: torch.dtype = torch.float32,
    samples: tuple[list[int], list[int], list[list[int]]] = _PACKED,
    estimator: str = "rollout_head_trainer_tail",
) -> None:
    args = Namespace(
        log_probs_backend="torch",
        loss_type="score_centering",
        qkv_format="bshd" if layout in ("bshd", "bshd_allgather") else "thd",
        allgather_cp=layout in ("allgather", "bshd_allgather"),
        true_on_policy_mode=False,
        rollout_temperature=0.7,
        log_probs_chunk_size=2,
        train_backend="megatron",
        backend=Namespace(vocab_size=7),
        score_centering_is=mode,
        score_centering_estimator=estimator,
        score_centering_tis_clip=2.0,
        score_centering_mis_low=0.5,
        score_centering_mis_high=5.0,
        entropy_coef=0.03,
        observe_training_entropy=True,
        use_kl_loss=use_kl,
        use_sampling_support_replay=replay,
        use_unbiased_kl=False,
        kl_loss_type="k2",
        kl_loss_coef=0.1,
    )
    generator = torch.Generator().manual_seed(19)
    totals, responses, masks = samples
    # Round to the model precision so the fp32 reference sees the logits the loss sees.
    parts = [
        torch.randn(total, 8, generator=generator).to(dtype).float().to(device).requires_grad_() for total in totals
    ]
    tokens = [torch.randint(0, 7, (total,), generator=generator).to(device) for total in totals]
    masks = [torch.tensor(mask, device=device) for mask in masks]
    advantages = [torch.randn(response, generator=generator).to(device) for response in responses]
    distributions = [torch.randn(response, 7, generator=generator).to(device).softmax(-1) for response in responses]
    candidates = [q.topk(3, dim=-1) for q in distributions]
    if replay:
        for token, response, head in zip(tokens, responses, candidates, strict=True):
            if response:
                token[-response:] = head.indices[:, 0]
                head.values.div_(head.values.sum(-1, keepdim=True))
        candidates[0].indices[1].fill_(-1)
        candidates[0].values[1].zero_()
    sampled_q = [
        q.gather(-1, token[-response:, None] if response else token[:0, None]).squeeze(-1).log()
        for q, token, response in zip(distributions, tokens, responses, strict=True)
    ]
    if replay:
        sampled_q = [head.values[:, 0].clamp_min(1e-30).log() for head in candidates]
    draw_ids = [head.indices[:, [1, 1]] if estimator == "monte_carlo" else head.indices for head in candidates]
    draw_logps = [
        head.values[:, [1, 1]].log() if estimator == "monte_carlo" else head.values.log() for head in candidates
    ]
    expected_loss = torch.zeros((), device=device)
    for part, token, total, response, advantage, mask, head, q_sample, ids, draw_q in zip(
        parts, tokens, totals, responses, advantages, masks, candidates, sampled_q, draw_ids, draw_logps, strict=True
    ):
        logp = (part[total - response - 1 : total - 1, :7] / 0.7).log_softmax(-1)
        sampled = token[-response:] if response else token[:0]
        valid = head.indices >= 0
        if replay:
            selected = logp.gather(-1, head.indices.clamp_min(0)).masked_fill(~valid, -torch.inf)
            normalizer = torch.logsumexp(selected, -1, keepdim=True)
            logp = logp - torch.where(valid.any(-1, keepdim=True), normalizer, 0.0)
        per_token, _ = score_centering_loss(
            ScoreCenteringInputs(
                train_log_probs=logp.gather(-1, sampled[:, None]).squeeze(-1),
                train_head_log_probs=logp.gather(-1, ids.clamp_min(0)),
                rollout_log_probs=q_sample,
                rollout_head_log_probs=draw_q,
                head_mask=ids >= 0,
                advantages=advantage * mask,
                mode=mode,
                estimator=estimator,
            ),
        )
        if replay:
            head_logp = logp.gather(-1, head.indices.clamp_min(0)).masked_fill(~valid, -torch.inf)
            entropy = -(head_logp.exp() * head_logp.masked_fill(~valid, 0.0)).sum(-1)
        else:
            entropy = -(logp.exp() * logp).sum(-1)
        expected_loss = expected_loss + (
            (per_token - args.entropy_coef * entropy) * mask
        ).sum() / mask.sum().clamp_min(1)
    expected_loss.backward()
    local = (
        _layout([part.detach() for part in parts], args, cp.rank)[..., tp.rank * 4 : (tp.rank + 1) * 4]
        .to(dtype)
        .clone()
        .requires_grad_()
    )
    batch = dict(
        total_lengths=totals,
        response_lengths=responses,
        unconcat_tokens=tokens,
        loss_masks=masks,
        max_seq_lens=[12] * len(totals) if args.qkv_format == "bshd" else None,
        rollout_topk_token_ids=[head.indices.cpu().numpy().astype("int32") for head in candidates],
        rollout_topk_log_probs=[head.values.log().cpu().numpy() for head in candidates],
        rollout_log_probs=[
            slice_log_prob_with_cp(q, t, r, args.qkv_format, 12)
            for q, t, r in zip(sampled_q, totals, responses, strict=True)
        ],
        advantages=[
            slice_log_prob_with_cp(a, t, r, args.qkv_format, 12)
            for a, t, r in zip(advantages, totals, responses, strict=True)
        ],
    )
    if replay:
        dense_ids = [torch.from_numpy(ids) for ids in batch.pop("rollout_topk_token_ids")]
        batch["rollout_topk_lengths"] = [(ids >= 0).sum(-1).to(torch.int32) for ids in dense_ids]
        supports = [
            RolloutSamplingMask.from_mask_list(
                [
                    row[row >= 0].tolist() if (row >= 0).any() else [int(token[-response + i])]
                    for i, row in enumerate(ids)
                ]
            )
            for ids, token, response in zip(dense_ids, tokens, responses, strict=True)
        ]
        batch["rollout_sampling_mask_ids"] = [mask._as_tensors()[0] for mask in supports]
        batch["rollout_sampling_mask_offsets"] = [mask._as_tensors()[1] for mask in supports]
    if estimator == "monte_carlo":
        batch.pop("rollout_topk_token_ids", None)
        batch.pop("rollout_topk_lengths", None)
        batch.pop("rollout_topk_log_probs")
        batch["rollout_mc_token_ids"] = [ids.cpu().numpy().astype("int32") for ids in draw_ids]
        batch["rollout_mc_log_probs"] = [logps.cpu().numpy() for logps in draw_logps]
    # A reference identical to the actor must give zero KL, including with a padded vocabulary.
    with torch.no_grad():
        batch["ref_log_probs"] = get_log_probs_and_entropy(
            local.detach(),
            args=args,
            unconcat_tokens=tokens,
            total_lengths=totals,
            response_lengths=responses,
            max_seq_lens=batch["max_seq_lens"],
        )["log_probs"]
    reduce = get_sum_of_sample_mean(
        totals, responses, masks, qkv_format=args.qkv_format, max_seq_lens=batch["max_seq_lens"]
    )
    loss, metrics = score_centering_loss_function(args, batch, local, reduce)
    if use_kl:
        torch.testing.assert_close(metrics["kl_loss"], torch.zeros_like(metrics["kl_loss"]), atol=0, rtol=0)
    loss.backward()
    expected_grad = _layout([part.grad for part in parts], args, cp.rank)[..., tp.rank * 4 : (tp.rank + 1) * 4]
    atol, rtol = (2e-6, 2e-5) if dtype == torch.float32 else (0.01, 0.01)
    torch.testing.assert_close(local.grad.float(), expected_grad, atol=atol, rtol=rtol)
    actual_loss = loss.detach().clone()
    dist.all_reduce(actual_loss, group=cp.group)
    torch.testing.assert_close(actual_loss, expected_loss, atol=2e-6, rtol=2e-5)
    assert all(torch.isfinite(value) for value in metrics.values())


def _worker(rank: int, rendezvous: str, backend: str) -> None:
    torch.set_num_threads(1)
    device = torch.device("cuda", rank) if backend == "nccl" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    dist.init_process_group(backend, init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(seconds=120))
    try:
        tp_groups = [dist.new_group(ranks) for ranks in ([0, 1], [2, 3])]
        cp_groups = [dist.new_group(ranks) for ranks in ([0, 2], [1, 3])]
        tp = GroupInfo(rank=rank % 2, size=2, group=tp_groups[rank // 2])
        cp = GroupInfo(rank=rank // 2, size=2, group=cp_groups[rank % 2])
        singleton = GroupInfo(rank=0, size=1, group=None)
        state = {name: singleton for name in ("intra_dp", "intra_dp_cp", "pp", "ep", "etp", "indep_dp")}
        set_parallel_state(ParallelState(**state, tp=tp, cp=cp))
        for dtype in (torch.float32, torch.bfloat16):
            for with_support in (False, True):
                _check_selected(tp, dtype, device, with_support=with_support)
        for layout in ("thd", "bshd", "allgather", "bshd_allgather"):
            for mode in ("none", "tis", "mis"):
                _check_loss(tp, cp, layout, mode, device)
                for use_kl in (False, True):
                    _check_loss(tp, cp, layout, mode, device, replay=True, use_kl=use_kl)
                for replay in (False, True):
                    _check_loss(tp, cp, layout, mode, device, replay=replay, use_kl=False, estimator="monte_carlo")
        # Model-precision logits where one CP rank scores no row in the micro-batch: every
        # CP rank must all-reduce the same dtype, or the collective fails (Gloo) or hangs (NCCL).
        for layout in ("allgather", "bshd_allgather"):
            for replay in (False, True):
                _check_loss(tp, cp, layout, "mis", device, replay=replay, dtype=torch.bfloat16, samples=_LATE_RESPONSE)
    finally:
        dist.destroy_process_group()


def test_tensor_and_context_parallel_gradients(tmp_path: Path) -> None:
    mp.spawn(_worker, args=((tmp_path / "rendezvous").as_uri(), "gloo"), nprocs=4, join=True)


@pytest.mark.skipif(
    os.environ.get("MILES_TEST_CUDA_DISTRIBUTED") != "1" or torch.cuda.device_count() < 4,
    reason="opt-in four-GPU NCCL parity",
)
def test_tensor_and_context_parallel_cuda_gradients(tmp_path: Path) -> None:
    mp.spawn(_worker, args=((tmp_path / "rendezvous").as_uri(), "nccl"), nprocs=4, join=True)
