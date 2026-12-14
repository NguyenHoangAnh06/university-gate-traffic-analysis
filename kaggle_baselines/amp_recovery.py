"""Retry an effective batch after FP16 gradient overflow without advancing training."""
import math

import torch

from kaggle_baselines.runtime import precision_context, restore_rng, rng_state
from p05.numerics import tensor_norm

MAX_OVERFLOW_RETRIES = 5


class NonfiniteGroup(FloatingPointError):
    """A group failed before it could commit an optimizer update."""


def train_update_group(model, optimizer, scaler, batches, loss_for, device, precision, log,
                       *, max_retries=MAX_OVERFLOW_RETRIES):
    """Commit one update, or roll FP16 RNG and buffers back to the group boundary."""
    items = sum(len(batch[1]) for batch in batches)
    if not items:
        raise ValueError("Empty optimizer group")
    scaled = scaler.is_enabled()
    optimizer.zero_grad(set_to_none=True)
    saved_rng = rng_state(device) if scaled else None
    saved_buffers = [(buffer, buffer.detach().clone()) for buffer in model.buffers()] if scaled else ()

    def rollback():
        optimizer.zero_grad(set_to_none=True)
        if saved_rng is not None:
            with torch.no_grad():
                for buffer, saved in saved_buffers:
                    buffer.copy_(saved)
            restore_rng(saved_rng, device)

    def stop(reason, **fields):
        rollback()
        log("amp_stop", reason=reason, **fields)
        raise NonfiniteGroup(reason)

    for attempt in range(max_retries + 1):
        scale_before = scaler.get_scale() if scaled else None
        if scaled and (not math.isfinite(scale_before) or scale_before <= 0):
            stop("invalid_scaler_scale", attempt=attempt, scale_before=str(scale_before))
        if attempt:
            log("amp_retry", attempt=attempt, scale_before=scale_before)
        loss_sum = 0.0
        for microbatch, batch in enumerate(batches, 1):
            size = len(batch[1])
            with precision_context(device, precision):
                loss = loss_for(batch)
            value = float(loss.detach())
            if not math.isfinite(value):
                stop("nonfinite_forward_loss", attempt=attempt, microbatch=microbatch,
                     scale_before=scale_before, loss=str(value))
            scaler.scale(loss * (size / items)).backward()
            loss_sum += value * size

        scaler.unscale_(optimizer)
        gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
        norm = float(tensor_norm(gradients))
        if not math.isfinite(norm):
            named = [(name, parameter.grad) for name, parameter in model.named_parameters()
                     if parameter.grad is not None]
            flags = torch.stack([torch.isfinite(grad).all() for _, grad in named]).tolist()
            bad = [name for (name, _), finite in zip(named, flags, strict=True) if not finite]
            diagnostics = dict(gradient_norm=str(norm), nonfinite_parameters=bad[:16],
                               nonfinite_parameter_count=len(bad))
            if not bad:
                stop("nonfinite_norm_with_finite_gradients", attempt=attempt, scale_before=scale_before, **diagnostics)
            if not scaled:
                stop("nonfinite_gradients_without_scaler", attempt=attempt, scale_before=scale_before, **diagnostics)

            # Use the scaler's public backoff factor and clear its per-step state.
            # The optimizer is never called for an explicitly invalid gradient.
            new_scale = scale_before * scaler.get_backoff_factor()
            if not math.isfinite(new_scale) or not 0 < new_scale < scale_before:
                stop("invalid_scaler_backoff", attempt=attempt, scale_before=str(scale_before), **diagnostics)
            scaler.update(new_scale=new_scale)
            state = scaler.state_dict()
            state["_growth_tracker"] = 0
            scaler.load_state_dict(state)
            reason = "nonfinite_gradient_elements"
        else:
            scaler.step(optimizer)
            scaler.update()
            new_scale = scaler.get_scale() if scaled else None
            if not scaled or new_scale >= scale_before:
                optimizer.zero_grad(set_to_none=True)
                if attempt:
                    log("amp_recovered", attempt=attempt, scale_before=scale_before, scale_after=new_scale,
                        gradient_norm=norm)
                return loss_sum, norm, new_scale
            reason = "grad_scaler_skipped_step"
            diagnostics = dict(gradient_norm=norm)

        log("amp_overflow", attempt=attempt, reason=reason, scale_before=scale_before,
            scale_after=new_scale, **diagnostics)
        if attempt == max_retries:
            stop("fp16_retries_exhausted", attempt=attempt, scale_before=scale_before,
                 scale_after=new_scale, last_overflow_reason=reason, **diagnostics)
        rollback()
