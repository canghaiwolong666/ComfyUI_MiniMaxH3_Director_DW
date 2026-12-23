"""WebSocket progress updates for MiniMax H3 Director multi-segment runs."""

from __future__ import annotations

import json
import logging
import time

log = logging.getLogger("ComfyUI-MiniMaxH3-Director.director")

DIRECTOR_PHASES = (
    "prepare",
    "context_encode",
    "sample",
    "upscale",
    "refine",
    "decode",
)

PHASE_LABELS = {
    "prepare": "准备片段",
    "context_encode": "H3 条件编码",
    "sample": "采样",
    "upscale": "放大",
    "refine": "精修采样",
    "decode": "AV 解码",
    "plan": "解析时间轴 / 加载视频",
    "finish": "全部完成",
}


def _prompt_id(node_id):
    try:
        from comfy_execution.utils import get_executing_context
        context = get_executing_context()
        if context and context.prompt_id and str(context.node_id) == str(node_id):
            return str(context.prompt_id)
    except Exception:
        pass
    return None


class DirectorProgress:
    """One execution only. Never retain preview tensors or use GPU synchronization."""

    def __init__(self, node_id):
        self.node_id = node_id
        self.prompt_id = _prompt_id(node_id)
        self.meta = {}
        self.memory = None
        self.stage = self.phase_name = None
        self.started = self.phase_started = time.perf_counter()
        self.completed = {}
        self.step = self.total_steps = 0
        self.completed_segments = 0

    def _log(self, status, *, error=None):
        try:
            now = time.perf_counter()
            fields = dict(
                prompt_id=self.prompt_id, node_id=self.node_id,
                segment=self.meta.get("timeline_segment_index", -1) + 1,
                segment_total=self.meta.get("timeline_segment_total", 0),
                stage=self.stage or "between_stages", status=status,
                elapsed_ms=0 if status == "start" else round((now - self.started) * 1000),
            )
            if self.step:
                fields.update(step=self.step, total_steps=self.total_steps)
            if error is not None:
                fields.update(error_type=type(error).__name__, completed_ms=self.completed,
                              completed_segments=self.completed_segments)
            if self.memory is not None and (status not in {"start", "step"} or self.step == 1):
                fields.update(self.memory.observe())
            log.info("H3 stage %s", json.dumps(fields, separators=(",", ":")))
            return fields["elapsed_ms"]
        except Exception:
            # A telemetry failure must never replace a generation result or an interrupt.
            return 0

    def begin(self, stage):
        self.end()
        self.stage = stage
        self.step = self.total_steps = 0
        self.started = self.last_step_log = time.perf_counter()
        self._log("start")

    def end(self):
        if self.stage:
            elapsed = self._log("end")
            self.completed[self.stage] = self.completed.get(self.stage, 0) + elapsed
            self.stage = None
            self.step = 0
            self.started = time.perf_counter()

    def failed(self, exc):
        interrupted = isinstance(exc, KeyboardInterrupt) or type(exc).__name__ == "InterruptProcessingException"
        self._log("interrupted" if interrupted else "failed", error=exc)
        self.stage = None

    def segment(self, memory, **meta):
        self.end()
        self.meta = meta
        self.memory = memory
        self.completed.clear()
        self.phase_name = None
        self.phase("prepare", 0)

    def phase(self, phase, value, *, stage=None):
        # Upscale sends repeated 0/1 frame boundaries. Each refine pass has its
        # own fractional start and its own sampler (step count resets).
        stage = stage or phase
        if value < 1 and (self.stage != stage or phase == "refine"):
            self.begin(stage)
            self.phase_started = self.started
        elapsed = 0
        if self.phase_name == phase:
            elapsed = round((time.perf_counter() - self.phase_started) * 1000)
            if value >= 1:
                self.end()
        self.phase_name = phase
        self.phase_value = value
        report_director_progress(self.node_id, phase=phase, phase_value=value,
                                 elapsed_ms=elapsed, **self.meta)

    def sampled(self, step, total_steps):
        # The native callback is zero-based and runs after a denoising step.
        self.step, self.total_steps = int(step) + 1, int(total_steps)
        now = time.perf_counter()
        if self.step not in (1, self.total_steps) and now - self.last_step_log < 1:
            return
        self.last_step_log = now
        self._log("step")
        value = self.phase_value if self.phase_name == "refine" else self.step / max(1, self.total_steps)
        report_director_progress(
            self.node_id, phase=self.phase_name, phase_value=value,
            step=self.step, total_steps=self.total_steps,
            elapsed_ms=round((now - self.phase_started) * 1000), **self.meta,
        )


def _phase_index(phase: str) -> int:
    try:
        return DIRECTOR_PHASES.index(phase)
    except ValueError:
        return 0


def report_director_progress(
    node_id: str | None,
    *,
    segment_index: int,
    segment_total: int,
    phase: str,
    phase_value: float = 0,
    phase_max: float = 1,
    frames_label: str = "",
    task_key: str = "",
    elapsed_ms: int = 0,
    step: int | None = None,
    total_steps: int | None = None,
    timeline_segment_index: int | None = None,
    timeline_segment_total: int | None = None,
) -> None:
    if not node_id:
        return

    phases_per = len(DIRECTOR_PHASES)
    overall_max = max(1, segment_total * phases_per)
    phase_fraction = max(0.0, min(1.0, phase_value / max(phase_max, 1)))
    overall_value = min(
        overall_max,
        segment_index * phases_per + _phase_index(phase) + phase_fraction,
    )

    remaining_segments = max(0, segment_total - segment_index - 1)
    if phase == "finish":
        overall_value = overall_max
        remaining_segments = 0

    timeline_seg = (
        timeline_segment_index + 1
        if timeline_segment_index is not None
        else segment_index + 1
    )
    timeline_total = timeline_segment_total if timeline_segment_total is not None else segment_total
    partial_run = (
        timeline_segment_total is not None
        and segment_total < timeline_segment_total
    )

    payload = {
        "node_id": str(node_id),
        "segment": segment_index + 1,
        "segment_total": segment_total,
        "timeline_segment": timeline_seg,
        "timeline_segment_total": timeline_total,
        "partial_run": partial_run,
        "phase": phase,
        "phase_label": PHASE_LABELS.get(phase, phase),
        "phase_value": phase_value,
        "phase_max": phase_max,
        "overall_value": overall_value,
        "overall_max": overall_max,
        "remaining_segments": remaining_segments,
        "frames_label": frames_label,
        "task_key": task_key,
        "elapsed_ms": elapsed_ms,
    }
    prompt_id = _prompt_id(node_id)
    if prompt_id:
        payload["prompt_id"] = prompt_id
    if step is not None:
        payload.update(step=step, total_steps=total_steps)

    try:
        from server import PromptServer

        srv = PromptServer.instance
        if srv:
            srv.send_sync("minimax_director_progress", payload, srv.client_id)
            if step is None:
                srv.send_progress_text("", str(node_id))
    except Exception as exc:
        log.debug("Director progress send skipped: %s", exc)

    # Sampler callbacks already drive ComfyUI native progress.
    if step is not None:
        return
    try:
        from comfy_execution.progress import get_progress_state

        get_progress_state().update_progress(str(node_id), overall_value, overall_max)
    except Exception:
        pass


def report_director_segment_preview(
    node_id: str | None,
    *,
    segment_index: int,
    image_b64: str,
    width: int = 0,
    height: int = 0,
    frames: list[str] | None = None,
    fps: float = 24.0,
    live: bool = False,
    step: int | None = None,
    total_steps: int | None = None,
    mime: str | None = None,
) -> None:
    if not node_id or not image_b64:
        return
    payload = {
        "node_id": str(node_id),
        "segment_index": segment_index,
        "image_b64": image_b64,
        "width": width,
        "height": height,
        "live": bool(live),
    }
    if mime:
        payload["mime"] = str(mime)
    if frames:
        payload["frames"] = frames
        payload["fps"] = fps
    elif fps and mime in ("image/webp", "video/mp4"):
        payload["fps"] = fps
    if step is not None:
        payload["step"] = int(step)
    if total_steps is not None:
        payload["total_steps"] = int(total_steps)
    try:
        from server import PromptServer

        srv = PromptServer.instance
        if srv and srv.client_id:
            prompt_id = _prompt_id(node_id)
            if prompt_id:
                payload["prompt_id"] = prompt_id
            srv.send_sync("minimax_director_preview", payload, srv.client_id)
    except Exception as exc:
        log.debug("Director preview send skipped: %s", exc)


def report_director_finish(node_id: str | None, segment_total: int) -> None:
    report_director_progress(
        node_id,
        segment_index=max(0, segment_total - 1),
        segment_total=max(1, segment_total),
        phase="finish",
        phase_value=1,
        phase_max=1,
    )


def report_director_planning(
    node_id: str | None,
    segment_total: int = 1,
    *,
    timeline_segment_total: int | None = None,
) -> None:
    report_director_progress(
        node_id,
        segment_index=0,
        segment_total=max(1, segment_total),
        phase="plan",
        phase_value=0,
        phase_max=1,
        timeline_segment_total=timeline_segment_total,
    )
