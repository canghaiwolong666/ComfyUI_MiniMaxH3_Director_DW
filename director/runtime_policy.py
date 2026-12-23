"""Local H3 execution policy. Never change global PyTorch settings or the graph's weights."""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)


def attention_choices():
    choices = ["auto"]
    try:
        import comfy.model_management as mm
        from comfy.ldm.modules.attention import get_attention_function
        if not mm.is_nvidia():
            return choices
        for name in ("pytorch", "flash", "sage"):
            if get_attention_function(name, None) is not None:
                choices.append(name)
    except (ImportError, AttributeError):
        pass
    return choices


def select_attention(model, name):
    # The default ComfyUI dispatcher already selects fused SDPA kernels on supported GPUs.
    if name == "auto":
        return model
    if name not in attention_choices():
        raise ValueError("当前引擎不支持所选 H3 注意力后端，请改用 auto")
    from comfy.ldm.modules.attention import get_attention_function
    if "optimized_attention_override" in model.model_options.get("transformer_options", {}):
        raise ValueError("主模型已连接注意力补丁，请将导演台注意力后端设为 auto")
    function = get_attention_function(name)

    copy = model.clone()
    if hasattr(copy, "set_model_optimized_attention"):
        copy.set_model_optimized_attention(function)
    else:
        def override(original, *args, **kwargs):
            return function(*args, **kwargs)

        if getattr(function, "container_function", None) is not None:
            override.container_function = function.container_function
        copy.model_options.setdefault("transformer_options", {})["optimized_attention_override"] = override
    return copy


def needs_decode_cleanup(vae, samples, model):
    """Compare the active VAE's own allocation estimate with free CUDA memory."""
    try:
        device = vae.device
        if device.type != "cuda":
            return False
        import comfy.model_management as mm
        if not mm.is_nvidia() or mm.get_torch_device() != device:
            return False
        video = samples["samples"]
        if getattr(video, "is_nested", False):
            video = video.unbind()[0]
        required = vae.memory_used_decode(video.shape, vae.vae_dtype)
        if not required or required <= 0:
            return False
        budget = max(mm.minimum_inference_memory(), required + mm.extra_reserved_memory())
        if mm.get_free_memory(device) >= budget:
            return False
        return any(getattr(slot.model, "model", None) is model.model
                   for slot in mm.current_loaded_models if not slot.is_dead())
    except (AttributeError, ImportError, KeyError, IndexError, TypeError, ValueError, RuntimeError) as exc:
        log.debug("VAE estimate unavailable, using ComfyUI memory management: %s", exc)
        return False


class SampledMemory:
    """Stage-boundary maxima, in MiB. Avoid GPU sync and process-wide peak counter resets."""

    def __init__(self, device):
        self.device = device
        self.rss = self.gpu = None
        try:
            import psutil
            self.process = psutil.Process()
        except Exception:
            self.process = None

    def observe(self):
        snapshot = {}
        if self.process is not None:
            try:
                rss = self.process.memory_info().rss
                self.rss = max(self.rss or 0, rss)
                snapshot['rss_mib'] = rss >> 20
            except Exception:
                self.process = None
        if getattr(self.device, "type", None) == "cuda":
            try:
                import torch
                allocated = torch.cuda.memory_allocated(self.device)
                self.gpu = max(self.gpu or 0, allocated)
                snapshot['allocated_mib'] = allocated >> 20
            except Exception:
                self.device = None
        return snapshot

    def report(self):
        def mib(value):
            return str(value // (1024 ** 2)) if value is not None else "na"
        return f"sampled_rss_mib={mib(self.rss)} sampled_allocated_mib={mib(self.gpu)}"
