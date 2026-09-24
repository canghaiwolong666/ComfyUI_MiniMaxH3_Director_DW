"""Persist an honest record of generated, cached and incomplete shots."""

import json
import uuid
from pathlib import Path
import folder_paths


def write_run_status(plan, error=None):
    path = getattr(plan, "run_status_path", None)
    if path is None:
        root = Path(folder_paths.get_output_directory()) / "minimax_run_status"
        root.mkdir(parents=True, exist_ok=True)
        path = root / f"{uuid.uuid4().hex}.json"
        plan.run_status_path = str(path)
    path = Path(path)
    payload = {
        "seed": getattr(plan, "sample_seed", None),
        "export_mode": plan.export_mode,
        "segments": getattr(plan, "segment_status", {}),
        "warnings": getattr(plan, "validation_warnings", []),
        "stream_outputs": getattr(plan, "stream_outputs", {}),
        "error": str(error) if error else None,
    }
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)
    return str(path)


def completion_message(plan):
    stages = [v.get("stage", "") for v in getattr(plan, "segment_status", {}).values()]
    if "awaiting_confirmation" in stages:
        return "一采已保存，等待确认后再次运行二采"
    if any(s.endswith("failed") for s in stages):
        return "已保留降级画面，存在失败镜头，请检查运行报告"
    if "omitted" in stages:
        return "合片缺少部分镜头，请检查运行报告"
    return ""
