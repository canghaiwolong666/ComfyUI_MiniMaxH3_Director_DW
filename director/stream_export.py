"""Lossless per-shot spool and bounded-memory, single-encode timeline export."""

from pathlib import Path
import torch

from .audio_export import prepare_segment_audio_for_file_export, _merge_generated_segment_audios
from .segment_continuity import fix_continuity_pair
from .segment_cache import _frames_to_disk
from ..lib.video_export import write_frame_batches_to_mp4


class StreamExport:
    def __init__(self, root, plan):
        self.root = Path(root)
        self.plan = plan
        self.records = {}
        self.audios = {}
        self.counts = {}

    def put(self, seg, frames, audio=None, suffix=""):
        if suffix.startswith("p") and suffix != "pre":
            return  # Intermediate refine passes are not timeline variants.
        path = self.root / f"spool_{seg.index:04d}_{suffix or 'final'}.pt"
        temporary = path.with_suffix(".tmp")
        try:
            torch.save(_frames_to_disk(frames), temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        self.records[(seg.index, suffix)] = path
        if not suffix or (suffix == "pre" and (seg.index, "") not in self.records):
            self.counts[seg.index] = len(frames)
            self.audios[seg.index] = prepare_segment_audio_for_file_export(
                self.plan, seg, audio_dict=audio, frame_count=len(frames),
            )

    def batches(self, segments, suffix):
        pending = previous = None
        for seg in segments:
            path = self.records.get((seg.index, suffix)) or self.records.get((seg.index, ""))
            if path is None:
                raise ValueError(f"镜头 {seg.index + 1} 缺少流式导出素材")
            current = torch.load(path, map_location="cpu", weights_only=True).float().div_(255)
            if pending is not None:
                pending, current = fix_continuity_pair(pending, current, previous, seg, self.plan)
                yield pending
            pending, previous = current, seg
        if pending is not None:
            yield pending

    def finish(self, segments, *, held=False):
        segments = [s for s in segments if s.index in self.counts]
        if not segments:
            raise ValueError("没有可合片的镜头")
        counts = [self.counts[s.index] for s in segments]
        audio = _merge_generated_segment_audios(
            self.plan, [self.audios.get(s.index) for s in segments],
            total_frames=sum(counts), fps=self.plan.frame_rate, frame_counts=counts,
        )
        suffixes = ["pre"] if held else [""]
        if not held and any(suffix == "pre" for _, suffix in self.records):
            suffixes.append("pre")
        if not held and any(suffix == "facepre" for _, suffix in self.records):
            suffixes.append("facepre")
        outputs = {}
        for suffix in suffixes:
            # Any degraded shot makes the timeline explicitly a fallback export.
            degraded = any(v.get("stage", "").endswith("failed") for v in self.plan.segment_status.values())
            name = suffix or ("fallback" if degraded else "final")
            path = self.root / f"timeline_{name}.mp4"
            outputs[name] = str(write_frame_batches_to_mp4(
                path, self.batches(segments, suffix), fps=self.plan.frame_rate,
                audio=audio if (self.plan.raw.get("output") or {}).get("audioMode") != "mute" else None,
            ))
        # Keep spool files if export fails, so the expensive generation is recoverable.
        for path in self.records.values():
            path.unlink(missing_ok=True)
        self.plan.stream_outputs = outputs
        return outputs, counts
