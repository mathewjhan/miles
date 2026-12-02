"""Request and retain independent draws from SGLang's sampling distribution."""

from collections.abc import Mapping

import numpy as np
import pybase64

from miles.utils.rollout_topk_logprobs import validate_rollout_candidate_sampling
from miles.utils.types import Sample


def configure_distribution_samples_request(args, request: dict, *, openai: bool = False) -> None:
    k = args.score_centering_mc_samples
    if not k:
        return
    if request.get("sampling_distribution_samples", k) != k:
        raise ValueError("sampling_distribution_samples must match --score-centering-mc-samples")
    sampling = request if openai else request["sampling_params"]
    for key, default in (("temperature", args.rollout_temperature), ("top_p", 1.0), ("top_k", -1), ("min_p", 0.0)):
        if sampling.get(key) is None:
            sampling[key] = default
    validate_rollout_candidate_sampling(sampling, temperature=args.rollout_temperature)
    # Training selects MC collection and response-only sampling logprobs, overriding client output options.
    for key in (
        "top_logprobs",
        "top_logprobs_num",
        "return_flat_raw_output_top_logprobs",
        "return_flat_raw_top_logprobs_b64",
    ):
        request.pop(key, None)
    request["sampling_distribution_samples"] = k
    request["sampling_logprobs_mode"] = "selected"


def append_distribution_samples(sample: Sample, meta: Mapping, k: int) -> None:
    """Append [generated tokens, K] draws; repeats count as separate samples."""
    n = len(meta.get("output_token_logprobs") or [])
    payload = meta.get("output_sampling_distribution_samples")
    if n and (payload is None or payload.get("shape") != [n, k]):
        raise ValueError(f"SGLang must return output_sampling_distribution_samples with shape [{n}, {k}]")
    for field, key, dtype in (
        ("rollout_mc_token_ids", "token_ids", np.dtype("<i4")),
        ("rollout_mc_log_probs", "log_probs", np.dtype("<f4")),
    ):
        if n:
            if payload.get(f"{key}_dtype") != dtype.name:
                raise ValueError(f"SGLang Monte Carlo {key} must have dtype {dtype.name}")
            values = (
                np.frombuffer(pybase64.b64decode(payload[f"{key}_b64"], validate=True), dtype=dtype)
                .copy()
                .reshape(n, k)
            )
            if key == "token_ids" and (values < 0).any():
                raise ValueError("SGLang Monte Carlo token IDs must be nonnegative")
            if key == "log_probs" and (not np.isfinite(values).all() or (values > 0).any()):
                raise ValueError("SGLang Monte Carlo logprobs must be finite and nonpositive")
        else:
            values = np.empty((0, k), dtype=dtype)
        previous = getattr(sample, field)  # config-access-exempt: paired MC array fields
        setattr(sample, field, values if previous is None else np.concatenate((previous, values)))


def validate_distribution_samples(sample: Sample, k: int) -> None:
    """Require K draws on trained rows, including restored and custom rollouts."""
    sample.validate()
    ids, logps = sample.rollout_mc_token_ids, sample.rollout_mc_log_probs
    if ids is None or logps is None or sample.rollout_log_probs is None:
        raise ValueError("Monte Carlo requires sampled IDs, sampled logprobs, and response logprobs on every rollout")
    if ids.shape[1] != k:
        raise ValueError("Monte Carlo arrays must have --score-centering-mc-samples columns")
    active = np.asarray(sample.loss_mask if sample.loss_mask is not None else [1] * sample.response_length, dtype=bool)
    if (ids[active] < 0).any() or not np.isfinite(logps[active]).all() or (logps[active] > 0).any():
        raise ValueError("Every trained token needs K Monte Carlo draws with finite, nonpositive logprobs")


def pad_distribution_samples(sample: Sample, count: int) -> None:
    for field, fill in (("rollout_mc_token_ids", -1), ("rollout_mc_log_probs", -np.inf)):
        values = getattr(sample, field)  # config-access-exempt: paired MC array fields
        if values is not None:
            setattr(
                sample, field, np.concatenate((values, np.full((count, values.shape[1]), fill, dtype=values.dtype)))
            )


def merge_distribution_samples_field(first: Sample, second: Sample, field: str, gap: int) -> np.ndarray | None:
    a, b = getattr(first, field), getattr(second, field)  # config-access-exempt: paired MC array fields
    if a is None and b is None:
        return None
    if a is None or b is None or a.shape[1] != b.shape[1]:
        raise ValueError(f"Both turns must carry matching {field} for Monte Carlo score centering")
    fill = -1 if field == "rollout_mc_token_ids" else -np.inf
    return np.concatenate((a, np.full((gap, a.shape[1]), fill, dtype=a.dtype), b))
