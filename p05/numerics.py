"""Record the first non-finite forward stage and the optimizer state around it."""

import torch


def tensor_norm(values):
    if not values:
        raise RuntimeError("No gradients available for the optimizer update")
    # An FP64 reduction prevents the diagnostic norm itself overflowing on finite FP32 gradients.
    norms = torch._foreach_norm(values, 2, dtype=torch.float64)
    return torch.linalg.vector_norm(torch.stack(norms))


def describe_tensors(values):
    if not values:
        return {"count": 0, "nonfinite": [], "max_abs": None}
    names, tensors = zip(*values)
    abs_max = torch.stack([tensor.detach().abs().amax().double() for tensor in tensors]).cpu().tolist()
    good = [(name, value) for name, value in zip(names, abs_max) if value < float("inf")]
    bad = [name for name, value in zip(names, abs_max) if not value < float("inf")]
    name, value = max(good, key=lambda item: item[1], default=(None, None))
    return {"count": len(values), "nonfinite": bad, "max_abs": value, "largest": name}


def describe_state(model, optimizer):
    names = {parameter: name for name, parameter in model.named_parameters()}
    device = next(model.parameters()).device
    optimizer_values = [(f"{names[parameter]}:{key}", value) for parameter, state in optimizer.state.items()
                        for key, value in state.items()
                        if isinstance(value, torch.Tensor) and value.device == device and value.numel()]
    return {
        "parameters": describe_tensors(list(model.named_parameters())),
        "buffers": describe_tensors([(key, tensor) for key, tensor in model.named_buffers() if tensor.numel()]),
        "optimizer_state": describe_tensors(optimizer_values),
    }


class ForwardTrace:
    def __init__(self, model):
        self.active = False
        self.values = []
        self.handles = [
            module.register_forward_hook(self.hook(name)) for name, module in model.named_modules()
            if name and (not list(module.children()) or name in ("backbone", "head", "transform"))
        ]

    def hook(self, name):
        def collect(_module, _inputs, output):
            if not self.active:
                return
            tensors = output.values() if isinstance(output, dict) else (output,)
            for index, tensor in enumerate(tensors):
                if isinstance(tensor, torch.Tensor) and tensor.numel() and tensor.is_floating_point():
                    self.values.append((f"{name}[{index}]", str(tensor.dtype), tensor.detach().abs().amax().float()))
        return collect

    def reset(self, active):
        self.active = active
        self.values.clear()

    def summary(self):
        if not self.values:
            return {}
        maxima = torch.stack([item[2] for item in self.values]).cpu().tolist()
        records = [(name, dtype, value) for (name, dtype, _), value in zip(self.values, maxima)]
        nonfinite = [(name, dtype) for name, dtype, value in records if not value < float("inf")]
        selected = {name: {"dtype": dtype, "max_abs": str(value)} for name, dtype, value in records
                    if ".cls_logits[" in name or ".bbox_reg[" in name or name.startswith("backbone[")}
        return {"first_nonfinite": nonfinite[:8], "selected_activations": selected}

    def close(self):
        for handle in self.handles:
            handle.remove()
