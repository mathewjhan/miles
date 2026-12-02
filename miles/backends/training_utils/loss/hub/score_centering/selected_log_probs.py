"""Selected-token log-probabilities from vocabulary-sharded logits."""

from typing import Any

import torch
import torch.distributed as dist


class _SelectedLogProbs(torch.autograd.Function):
    """Vocabulary-sharded log-softmax gather with a replicated loss on TP ranks.

    Only selected logits and normalization scalars are communicated. Backward
    computes each rank's vocabulary slice directly; reducing identical output
    gradients across TP ranks would incorrectly multiply the gradient by TP.
    """

    @staticmethod
    def forward(
        ctx: Any,
        logits: torch.Tensor,
        token_ids: torch.Tensor,
        group: dist.ProcessGroup | None,
        vocab_size: int,
        with_entropy: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rank = dist.get_rank(group) if group is not None else 0
        width = logits.shape[-1]
        valid = token_ids >= 0
        local_ids = token_ids - rank * width
        local = valid & (local_ids >= 0) & (local_ids < width)
        local_ids = local_ids.clamp(0, width - 1)
        padded = torch.arange(width, device=logits.device) + rank * width >= vocab_size
        work = logits.masked_fill(padded, -torch.inf)
        maximum = work.amax(-1, keepdim=True)
        if group is not None:
            dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=group)
        probabilities = (work - maximum).exp()
        denominator = probabilities.sum(-1, keepdim=True)
        # Include the row so equal token IDs at different positions stay distinct.
        offsets = torch.arange(logits.size(0), device=logits.device).unsqueeze(-1) * vocab_size
        unique_ids, inverse = torch.unique((token_ids + offsets)[valid], return_inverse=True)
        unique_rows = unique_ids // vocab_size
        unique_local_ids = unique_ids % vocab_size - rank * width
        unique_local = (unique_local_ids >= 0) & (unique_local_ids < width)
        unique_logits = torch.where(unique_local, work[unique_rows, unique_local_ids.clamp(0, width - 1)], 0.0)
        if group is not None:
            dist.all_reduce(denominator, group=group)
            if unique_logits.numel():
                dist.all_reduce(unique_logits, group=group)
        selected = logits.new_zeros(token_ids.shape)
        selected[valid] = unique_logits[inverse]
        probabilities.div_(denominator)
        entropy = probabilities.new_zeros(probabilities.size(0))
        if with_entropy:
            entropy = -(probabilities * torch.where(probabilities > 0, probabilities.log(), 0.0)).sum(-1)
            if group is not None:
                dist.all_reduce(entropy, group=group)
        ctx.with_entropy = with_entropy
        ctx.save_for_backward(probabilities, local_ids, local, valid, entropy)
        return torch.where(valid, selected - maximum - denominator.log(), 0.0), entropy

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor, grad_entropy: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, None, None]:
        probabilities, local_ids, local, valid, entropy = ctx.saved_tensors
        grad = grad_output.masked_fill(~valid, 0.0)
        grad_logits = probabilities * (-grad.sum(-1, keepdim=True))
        grad_logits.scatter_add_(-1, local_ids, grad.masked_fill(~local, 0.0))
        if ctx.with_entropy:
            logp = torch.where(probabilities > 0, probabilities.log(), 0.0)
            grad_logits -= grad_entropy.unsqueeze(-1) * probabilities * (logp + entropy.unsqueeze(-1))
        return grad_logits, None, None, None, None


class _SupportLogProbs(torch.autograd.Function):
    """Score requested IDs against a separate support without saving vocabulary-sized probabilities."""

    @staticmethod
    def forward(
        ctx: Any,
        logits: torch.Tensor,
        token_ids: torch.Tensor,
        support_ids: torch.Tensor,
        group: dist.ProcessGroup | None,
        temperature: float,
        with_entropy: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rank = dist.get_rank(group) if group is not None else 0
        width = logits.size(-1)
        valid = token_ids >= 0
        local_ids = token_ids - rank * width
        local = valid & (local_ids >= 0) & (local_ids < width)
        local_ids = local_ids.clamp(0, width - 1)
        dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
        head_valid = support_ids >= 0
        head_local_ids = support_ids - rank * width
        head_local = head_valid & (head_local_ids >= 0) & (head_local_ids < width)
        head_local_ids = head_local_ids.clamp(0, width - 1)
        ids = torch.cat((token_ids, support_ids), dim=-1)
        valid_ids = torch.cat((valid, head_valid), dim=-1)
        vocab_width = width * (dist.get_world_size(group) if group is not None else 1)
        # Include the row so equal token IDs at different positions stay distinct.
        offsets = torch.arange(logits.size(0), device=logits.device).unsqueeze(-1) * vocab_width
        unique_ids, inverse = torch.unique((ids + offsets)[valid_ids], return_inverse=True)
        unique_rows = unique_ids // vocab_width
        unique_local_ids = unique_ids % vocab_width - rank * width
        unique_local = (unique_local_ids >= 0) & (unique_local_ids < width)
        unique_logits = (
            torch.where(unique_local, logits[unique_rows, unique_local_ids.clamp(0, width - 1)].to(dtype), 0.0)
            / temperature
        )
        if group is not None and unique_logits.numel():
            dist.all_reduce(unique_logits, group=group)
        values = logits.new_zeros(ids.shape, dtype=dtype)
        values[valid_ids] = unique_logits[inverse]
        selected, head = values.split((token_ids.size(-1), support_ids.size(-1)), dim=-1)
        has_support = head_valid.any(-1, keepdim=True)
        head = head.masked_fill(~head_valid, -torch.inf)
        head = torch.where(has_support, head, 0.0)
        normalizer = torch.logsumexp(head, dim=-1, keepdim=True)
        logp = selected - normalizer
        logp = torch.where(valid & has_support, logp, 0.0)
        head_logp = head - normalizer
        probabilities = torch.where(head_valid, head_logp.exp(), 0.0)
        entropy = logits.new_zeros(logits.size(0), dtype=dtype)
        if with_entropy:
            entropy = -(probabilities * torch.where(probabilities > 0, head_logp, 0.0)).sum(-1)
        ctx.logits_shape = logits.shape
        ctx.temperature = temperature
        ctx.with_entropy = with_entropy
        ctx.save_for_backward(
            probabilities, local_ids, local, valid & has_support, head_local_ids, head_local, entropy
        )
        return logp, entropy

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
        grad_entropy: torch.Tensor,
    ) -> tuple[torch.Tensor, None, None, None, None, None]:
        probabilities, local_ids, local, valid, head_local_ids, head_local, entropy = ctx.saved_tensors
        grad = grad_output.masked_fill(~valid, 0.0)
        head_grad = probabilities * (-grad.sum(-1, keepdim=True))
        if ctx.with_entropy:
            logp = torch.where(probabilities > 0, probabilities.log(), 0.0)
            head_grad -= grad_entropy.unsqueeze(-1) * probabilities * (logp + entropy.unsqueeze(-1))
        grad_logits = grad.new_zeros(ctx.logits_shape)
        grad_logits.scatter_add_(-1, local_ids, grad.masked_fill(~local, 0.0))
        grad_logits.scatter_add_(-1, head_local_ids, head_grad.masked_fill(~head_local, 0.0))
        grad_logits.div_(ctx.temperature)
        return grad_logits, None, None, None, None, None


def selected_log_probs(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    *,
    group: dist.ProcessGroup | None = None,
    vocab_size: int | None = None,
    temperature: float = 1.0,
    chunk_size: int = -1,
) -> torch.Tensor:
    """Log-probabilities at global IDs [T, K] from local logits [T, V/TP].

    -1 is a padding ID and produces zero with zero gradient. The true vocabulary
    size excludes Megatron's padded vocabulary entries from normalization.
    """
    return selected_log_probs_and_entropy(
        logits, token_ids, group=group, vocab_size=vocab_size, temperature=temperature, chunk_size=chunk_size
    )[0]


def selected_log_probs_and_entropy(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    *,
    group: dist.ProcessGroup | None = None,
    vocab_size: int | None = None,
    temperature: float = 1.0,
    chunk_size: int = -1,
    with_entropy: bool = False,
    support_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Selected logprobs and optional entropy of the same unpadded distribution.

    ``support_ids=None`` normalizes over the true vocabulary. Otherwise, ``[T, S]``
    support IDs define normalization and entropy independently of requested IDs.
    Requested IDs may repeat; support IDs must be unique except for -1 padding.
    Nonempty support rows must contain every requested non-padding ID. Empty rows return zeros.
    """
    size = dist.get_world_size(group) if group is not None else 1
    vocab_size = vocab_size if vocab_size is not None else logits.size(-1) * size
    if temperature <= 0 or not 0 < vocab_size <= logits.size(-1) * size:
        raise ValueError("Score centering needs a positive temperature and valid vocabulary size")
    if token_ids.ndim != 2 or logits.ndim != 2 or logits.size(0) != token_ids.size(0):
        raise ValueError("Expected logits [T, V/TP] and selected token IDs [T, K]")
    if ((token_ids < -1) | (token_ids >= vocab_size)).any():
        raise ValueError("Score-centering token ID is outside the model vocabulary")
    if support_ids is not None:
        if support_ids.ndim != 2 or logits.size(0) != support_ids.size(0):
            raise ValueError("Expected support token IDs [T, S] with the same row count as logits")
        if ((support_ids < -1) | (support_ids >= vocab_size)).any():
            raise ValueError("Score-centering support token ID is outside the model vocabulary")
    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    if logits.size(0) == 0:
        # Match the non-empty dtype: an all-gather CP rank with no response rows
        # all-reduces these with ranks that have rows, and differing bytes hang NCCL.
        logits = logits.to(dtype)
        return logits.sum(-1, keepdim=True).expand_as(token_ids), logits.sum(-1)
    chunk_size = chunk_size if chunk_size > 0 else logits.size(0)
    chunks = []
    for i, (chunk, ids) in enumerate(zip(logits.split(chunk_size), token_ids.split(chunk_size), strict=True)):
        if support_ids is not None:
            support = support_ids[i * chunk_size : (i + 1) * chunk_size]
            chunks.append(_SupportLogProbs.apply(chunk, ids, support, group, temperature, with_entropy))
        else:
            chunks.append(_SelectedLogProbs.apply(chunk.to(dtype) / temperature, ids, group, vocab_size, with_entropy))
    return torch.cat([chunk[0] for chunk in chunks]), torch.cat([chunk[1] for chunk in chunks])
