"""Fixed-denominator Dr.GRPO-style token loss aggregation."""

import math


def dr_grpo_aggregate_loss(per_token: list[list[float]], mask: list[list[int]],
                           max_completion_length: int) -> float:
    """Average masked token losses using batch_size * max_completion_length.

    Unlike token-average DAPO, the denominator is fixed by the batch size and
    configured completion limit; padding and masked tokens contribute zero.
    """
    if isinstance(max_completion_length, bool) or not isinstance(max_completion_length, int):
        raise ValueError("max_completion_length must be an integer")
    if max_completion_length <= 0:
        raise ValueError("max_completion_length must be positive")
    if not isinstance(per_token, list) or not isinstance(mask, list):
        raise ValueError("per_token and mask must be lists")
    if len(per_token) != len(mask):
        raise ValueError("per_token and mask must have equal outer length")

    kept_loss_sum = 0.0
    for losses, completion_mask in zip(per_token, mask):
        if not isinstance(losses, list) or not isinstance(completion_mask, list):
            raise ValueError("rows must be lists")
        if len(losses) != len(completion_mask):
            raise ValueError("loss and mask rows must have equal length")
        for loss, keep in zip(losses, completion_mask):
            if (isinstance(loss, bool) or not isinstance(loss, (int, float))
                    or not math.isfinite(loss)):
                raise ValueError("token losses must be finite numbers")
            if isinstance(keep, bool) or not isinstance(keep, int) or keep not in (0, 1):
                raise ValueError("mask values must be integer 0 or 1")
            if keep:
                kept_loss_sum += loss

    if not per_token:
        return 0.0
    return kept_loss_sum / (len(per_token) * max_completion_length)
