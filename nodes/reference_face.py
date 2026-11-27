"""Reference-face preparation and audio alignment for downstream per-segment repair.

H3FaceTrackCrop owns tracking; H3 sampling and compositing stay in the workflow.
No sampling patches are installed on the Director's generation model.
"""
from ..director.segment_outputs import checked_segments
from ..director.face_refine.pack import detector_choices
from .face_runs import prepare_local_track, reliable_runs, slice_transform
from .face_anchor import build_face_pick


class MiniMaxH3ReferenceFaceTrack:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "detector": (detector_choices(),),
            "position": ("INT", {"default": -1, "min": -1, "max": 3}),
            "motion": (["fast", "steady"],),
        }, "optional": {"reference": ("IMAGE",), "repair_gaps": ("BOOLEAN", {"default": False})}}

    RETURN_TYPES = ("IMAGE", "H3FACEXFORM", "IMAGE", "STRING")
    FUNCTION = "prepare"
    CATEGORY = "MiniMax H3/Outputs"

    def prepare(self, images, detector, position, motion, reference=None, repair_gaps=False):
        import nodes
        from ..director.face_refine.track import load_detector, _to_bgr_u8
        tracker = nodes.NODE_CLASS_MAPPINGS.get("H3FaceTrackCrop")
        if tracker is None:
            raise RuntimeError("参考脸重绘需要安装 ComfyUI-H3-FaceRefine")
        model = load_detector(detector)
        if reference is not None:
            if int(reference.shape[0]) != 1:
                raise ValueError("参考图必须是单张单人脸部图")
            boxes = model.predict(_to_bgr_u8(reference[0]), conf=0.35, verbose=False)[0].boxes
            if len(boxes) != 1:
                raise ValueError(f"参考图检测到 {len(boxes)} 张脸，请使用清晰单人脸部图，不能使用拼图")
        elif int(position) < 0:
            raise ValueError("无参考图时必须指定首次可识别画面从左第几人")
        import sys
        backend = sys.modules[tracker.__module__]
        position = int(position)
        pick = build_face_pick(images, model, backend, position, reference, detector)
        result = tracker().run(
            images=images, detector=detector, confidence=0.35, crop_factor=2.5,
            canvas_width=768, canvas_height=768, canvas_mode="manual",
            smooth_window=7 if motion == "fast" else 21,
            size_smooth_window=15 if motion == "fast" else 51,
            smooth_method="savgol", size_mode="per_frame", identity_track=True,
            identity_model="insightface", identity_threshold=0.28,
            select="left_most", select_index=max(0, int(position)),
            # Reference names the person only in automatic mode; explicit placement
            # builds its identity anchor from the video, never from a mismatched face.
            identity_reference=None,
            absent_shots="off", cut_detection="none", face_pick=pick,
        )
        crops, transform, _, report = result[:4]
        unresolved = set(pick["unresolved_prefix"])
        if unresolved:
            source = transform.get("source", list(range(int(crops.shape[0]))))
            transform = {**transform,
                         "detected": [d and i not in unresolved for i, d in zip(source, transform["detected"])],
                         "weights": [0.0 if i in unresolved else w for i, w in
                                     zip(source, transform.get("weights", [1.0] * len(source)))]}
        if int(crops.shape[0]) == 0:
            raise ValueError("未找到可重绘的人脸，请检查定位；未执行修复")
        if not transform.get("detected") or not any(transform["detected"]):
            raise ValueError("人脸轨迹无有效检测，未执行修复")
        # The upstream identity backend may report a fallback rather than throw.
        # Never allow that to silently select a different actor.
        if any(reason in str(report).lower() for reason in (
            "unavailable, tracking by continuity", "no anchor could be built",
            "found no face in identity_reference",
        )):
            raise ValueError(f"身份跟踪未就绪，未执行修复：{report}")
        if repair_gaps:
            import sys
            backend = sys.modules[tracker.__module__]
            crops, transform, note = prepare_local_track(
                images, crops, transform, model, backend)
            report = f"{report}\n{note}"
            if reference is not None:
                # A dedicated face condition: retain head context, not the full-body canvas.
                x, y, right, bottom = boxes.xyxy.tolist()[0]
                h, w = reference.shape[1:3]
                side = min((bottom - y) * 2.0, h, w)
                px = min(max((x + right - side) / 2, 0), w - side)
                py = min(max((y + bottom - side) / 2, 0), h - side)
                reference = backend._affine_crop(reference, (px, py, side, side), 768, 768)
                report += "\nlocal reference: single-face portrait crop 768x768; conditioning is opt-in"
        anchors = [p["frame"] for p in pick["picks"] if "frame" in p]
        skipped_shots = sum(bool(p.get("absent")) for p in pick["picks"])
        report = f"anchors={anchors}; unresolved shots={skipped_shots}; unresolved prefix frames={len(unresolved)}; {report}"
        print(f"[ReferenceFace] position={position}; {report}")
        return crops, transform, reference if reference is not None else images[:1], str(report)


class MiniMaxH3SegmentAudio:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"segments": ("MMX_DIR_SEGMENTS",),
                             "index": ("INT", {"default": 0, "min": 0}), "audio": ("AUDIO",)}}

    INPUT_IS_LIST = True
    RETURN_TYPES = ("AUDIO",)
    FUNCTION = "select"
    CATEGORY = "MiniMax H3/Outputs"

    def select(self, segments, index, audio):
        if len(segments) != 1 or len(index) != 1:
            raise ValueError("Audio selector requires one actual segment packet")
        packet = segments[0]
        rows = checked_segments(packet)
        pos = next((i for i, row in enumerate(rows) if row["index"] == int(index[0])), None)
        if pos is None:
            raise ValueError("Actual audio segment is missing")
        if packet["mode"] == "all" and len(audio) == 1:
            source = audio[0]
            start = sum(row["frame_count"] for row in rows[:pos])
        elif packet["mode"] == "segments" and len(audio) == len(rows):
            source, start = audio[pos], 0
        else:
            raise ValueError("Audio list does not match actual segment output layout")
        if not isinstance(source, dict) or "waveform" not in source:
            raise ValueError("本段没有可用音频，请关闭原声约束重绘")
        rate = int(source["sample_rate"])
        a = round(start * rate / packet["fps"])
        b = round((start + rows[pos]["frame_count"]) * rate / packet["fps"])
        wave = source["waveform"]
        if b > wave.shape[-1] + 1:
            raise ValueError("原声长度不足，不能按实际片段边界对齐")
        return ({**source, "waveform": wave[..., a:b]},)


class MiniMaxH3FaceAudio:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"audio": ("AUDIO",), "transform": ("H3FACEXFORM",),
                             "fps": ("FLOAT", {"default": 24, "min": 1})}}

    RETURN_TYPES = ("AUDIO",)
    FUNCTION = "align"
    CATEGORY = "MiniMax H3/Outputs"

    def align(self, audio, transform, fps):
        import torch
        indices = transform.get("source")
        if indices is None:
            indices = list(range(len(transform["boxes"])))
        if not indices or len(indices) != len(transform["boxes"]):
            raise ValueError("Face crop timestamps are missing")
        wave, rate = audio["waveform"], int(audio["sample_rate"])
        clips = []
        for frame in indices:
            a, b = round(frame * rate / fps), round((frame + 1) * rate / fps)
            if a < 0 or b > wave.shape[-1] + 1:
                raise ValueError("Face crop timestamps exceed source audio")
            clips.append(wave[..., a:b])
        return ({**audio, "waveform": torch.cat(clips, dim=-1)},)


class MiniMaxH3FaceRuns:
    """Sample only reliable spans, carrying their actual timestamps alongside them."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "transform": ("H3FACEXFORM",)}}

    RETURN_TYPES = ("IMAGE", "H3FACEXFORM")
    OUTPUT_IS_LIST = (True, True)
    FUNCTION = "split"
    CATEGORY = "MiniMax H3/Outputs"

    def split(self, images, transform):
        count = int(images.shape[0])
        runs = reliable_runs(transform, count)
        if not runs:
            raise ValueError("局部 LMS 没有可靠人脸区间，未执行重绘")
        print(f"[LocalLMS] {count} crop frames, {len(runs)} reliable runs: {runs}; "
              f"skipped={count - sum(b-a for a, b in runs)}")
        return ([images[a:b] for a, b in runs],
                [slice_transform(transform, a, b, count) for a, b in runs])


class MiniMaxH3FaceJoin:
    """Collapse mapped run outputs back to the original tracker order before stitch."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "original": ("IMAGE",), "transform": ("H3FACEXFORM",)}}

    INPUT_IS_LIST = True
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "join"
    CATEGORY = "MiniMax H3/Outputs"

    def join(self, images, original, transform):
        if len(original) != 1 or len(transform) != 1 or not images:
            raise ValueError("局部 LMS 轨迹输出数量无效")
        runs = reliable_runs(transform[0], int(original[0].shape[0]))
        if len(images) != len(runs) or any(int(image.shape[0]) != b-a for image, (a, b) in zip(images, runs)):
            raise ValueError("局部 LMS 修复前后帧数不一致，未贴回")
        if any(image.shape[1:] != original[0].shape[1:] for image in images):
            raise ValueError("局部 LMS 修复前后裁剪尺寸不一致，未贴回")
        restored = original[0].clone()
        for image, (a, b) in zip(images, runs):
            restored[a:b] = image
        return (restored,)
