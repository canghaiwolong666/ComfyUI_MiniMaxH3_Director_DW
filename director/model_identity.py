"""First-pass model identity shared by execution and the cache-status route."""

from __future__ import annotations

import math
import os
import uuid

from .segment_loras import effective_lora_rows

_FOLDERS = {
    "unet_name": "diffusion_models",
    "ckpt_name": "checkpoints",
    "lora_name": "loras",
}


def _model_record(kind, name, strength):
    """Use loader names and cheap file stamps, never read weight payloads."""
    import folder_paths

    if not isinstance(name, str) or not name.strip():
        return None
    try:
        strength = float(strength)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(strength):
        return None
    row = {"kind": kind, "name": name, "strength": strength}
    try:
        path = folder_paths.get_full_path(_FOLDERS[kind], name)
        if path:
            stat = os.stat(path)
            row.update(size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    except (OSError, ValueError):
        pass
    return row


def normalize_model_chain(rows):
    """Director-facing LoRA first, base loader last. Invalid chains never match."""
    if not isinstance(rows, list) or not rows:
        return None
    result = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            return None
        kind = row.get("kind")
        if kind == "attention" and index < len(rows) - 1:
            name = row.get("name")
            if not isinstance(name, str) or not name.strip():
                return None
            result.append({"kind": kind, "name": name})
            continue
        allowed = ("unet_name", "ckpt_name") if index == len(rows) - 1 else ("lora_name",)
        if kind not in allowed:
            return None
        item = _model_record(kind, row.get("name"), row.get("strength", 1))
        if item is None:
            return None
        if kind == "unet_name" and row.get("weight_dtype") not in (None, "", "default"):
            if not isinstance(row["weight_dtype"], str):
                return None
            item["weight_dtype"] = row["weight_dtype"]
        result.append(item)
    return result


def _prompt_model_chain(prompt, node_id):
    if not isinstance(prompt, dict):
        return None
    node = prompt.get(str(node_id))
    rows, seen = [], set()
    while isinstance(node, dict):
        link = (node.get("inputs") or {}).get("model")
        if not isinstance(link, (tuple, list)) or len(link) != 2:
            break
        upstream = str(link[0])
        if upstream in seen:
            return None
        seen.add(upstream)
        node = prompt.get(upstream)
        if not isinstance(node, dict):
            return None
        inputs = node.get("inputs") or {}
        if node.get("class_type") == "ModelAttentionBackend":
            # ComfyUI calls the input "attention"; "backend" is its UI label.
            rows.append({"kind": "attention", "name": inputs.get("attention", "pytorch attention")})
            continue
        kind = next((key for key in _FOLDERS if key in inputs), None)
        if not kind:
            return None
        rows.append({
            "kind": kind,
            "name": inputs[kind],
            "strength": inputs.get("strength_model", 1),
            "weight_dtype": inputs.get("weight_dtype"),
        })
    return normalize_model_chain(rows)


def execution_model_chain(prompt, node_id, model):
    chain = _prompt_model_chain(prompt, node_id)
    if chain:
        return chain
    # Custom loaders or linked widget values cannot be reconstructed safely.
    # Restrict reuse to the same ComfyUI patch set, or one execution if unknown.
    return [{"runtime_patches": str(getattr(model, "patches_uuid", None) or uuid.uuid4())}]


def segment_lora_identity(rows):
    return [
        _model_record("lora_name", row["name"], row["strength"])
        for row in effective_lora_rows(rows)
    ]
