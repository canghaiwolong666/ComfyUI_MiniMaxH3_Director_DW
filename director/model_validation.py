"""Validate known H3 loader branches without loading or guessing model weights."""

from __future__ import annotations

import json


def model_chain(prompt, link):
    """Follow only MODEL inputs; include LoRA strength in the cache identity."""
    records, seen = [], set()
    while isinstance(link, (list, tuple)) and len(link) == 2:
        node_id = str(link[0])
        if node_id in seen:
            raise ValueError("Model wiring contains a cycle")
        seen.add(node_id)
        node = (prompt or {}).get(node_id, {})
        inputs = node.get("inputs", {})
        for key in ("unet_name", "ckpt_name", "lora_name"):
            name = inputs.get(key)
            if isinstance(name, str):
                records.append({"kind": key, "name": name,
                                "strength": inputs.get("strength_model", 1.0)})
        link = inputs.get("model")
    return records


def weight_family(name):
    name = str(name).lower()
    if "ref2va" in name or "ref2v" in name:
        return "ref2va"
    if "fl2va" in name or "fl2v" in name:
        return "fl2va"
    return None


def validate_model_chain(records, tasks, label="一采"):
    required = {"ref2va" if t in {"r2v", "v2v", "rv2v"} else "fl2va" for t in tasks}
    if len(required) > 1:
        raise ValueError("同一个导演台模型不能混用 FL2VA 与 Ref2VA 镜头；请拆成两个导演台。")
    expected = next(iter(required), None)
    for record in records:
        if record["kind"] == "lora_name" and record.get("strength") == 0:
            continue
        actual = weight_family(record["name"])
        if expected and actual and actual != expected:
            raise ValueError(f"{label}模型不匹配：任务需要 {expected}，但连接了 {record['name']}。")


def model_identity(records):
    if not isinstance(records, list) or not records:
        return ""
    normalized = [{"kind": str(r.get("kind", "")), "name": str(r.get("name", "")),
                   "strength": float(r.get("strength", 1))} for r in records if isinstance(r, dict)]
    return json.dumps(normalized, sort_keys=True) if normalized else ""


def validate_director_models(plan, prompt, node_id):
    inputs = (prompt or {}).get(str(node_id), {}).get("inputs", {})
    main = model_chain(prompt, inputs.get("model"))
    tasks = {s.task_key for s in plan.segments}
    validate_model_chain(main, tasks)
    refine_link = inputs.get("refine")
    refine_inputs = {}
    if isinstance(refine_link, (list, tuple)) and len(refine_link) == 2:
        refine_inputs = (prompt or {}).get(str(refine_link[0]), {}).get("inputs", {})
    refined = model_chain(prompt, refine_inputs.get("refine_model")) or main
    from .refine_pack import refine_will_sample
    refine_tasks = {s.task_key for s in plan.segments if refine_will_sample(plan, s)}
    validate_model_chain(refined, refine_tasks, "二采")
    plan.model_identity = model_identity(main)
    plan.refine_model_identity = model_identity(refined)
    known = any(r["kind"] != "lora_name" and weight_family(r["name"]) for r in main)
    return [] if known else ["模型分支无法从接线名称确认；请自行确认任务与模型分支匹配。"]
