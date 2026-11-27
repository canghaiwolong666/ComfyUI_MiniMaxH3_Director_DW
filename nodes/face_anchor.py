"""Detect once, name a subject on a usable frame, and respect shot boundaries."""
from .face_runs import _next_face


def detect_clip(images, detector, backend):
    from ..director.face_refine.track import _to_bgr_u8
    import comfy.model_management as mm

    cut_detector, timecode = backend._make_cut_detector(3.0)
    boxes, confs, cuts = [], [], []
    for i in range(int(images.shape[0])):
        mm.throw_exception_if_processing_interrupted()
        bgr = _to_bgr_u8(images[i])
        cuts.extend(int(t.get_frames()) for t in cut_detector.process_frame(timecode(i, fps=24.0), bgr))
        # Increasing detector input resolution helps small faces without lowering
        # confidence. Ultralytics returns coordinates in the ORIGINAL image space.
        found = detector.predict(bgr, conf=0.35, imgsz=1280, verbose=False)[0].boxes
        if not len(found):
            found = detector.predict(bgr, conf=0.35, imgsz=1920, verbose=False)[0].boxes
        boxes.append(found.xyxy.tolist())
        confidence = getattr(found, "conf", None)
        confs.append(confidence.tolist() if confidence is not None else [1.0] * len(found))
    return boxes, confs, backend._segments(len(boxes), cuts)


def advance_anchor(boxes, frame, index, end):
    """Keep the original actor; stop at a gap or ambiguous crossing, never rerank."""
    q = boxes[frame][index]
    previous = (q[0], q[1], q[2] - q[0], q[3] - q[1])
    for i in range(frame + 1, end):
        if previous[3] >= 32:
            break
        candidates = [(x, y, r - x, b - y) for x, y, r, b in boxes[i]]
        j = _next_face(previous, candidates)
        if j is None:
            break
        frame, index, previous = i, j, candidates[j]
    return frame, index


def position_anchor(images, boxes, start, end, position, embedder, backend):
    """Rank viable face tracks, not isolated detector hits on the scenery.

    32px matches FaceRefine's minimum for building a clip identity. Small faces
    may lead to a later anchor, but a broken path must never become a lock.
    """
    embeddings = {}
    for first in range(start, end):
        candidates = []
        for index in sorted(range(len(boxes[first])), key=lambda j: boxes[first][j][0]):
            frame, chosen = advance_anchor(boxes, first, index, end)
            box = boxes[frame][chosen]
            if box[3] - box[1] < 32 or any(
                backend._iou(box, q) > 0.05 for j, q in enumerate(boxes[frame]) if j != chosen
            ):
                continue
            candidates.append((frame, chosen))
        if len(candidates) > position:
            frame, chosen = candidates[position]
            if frame not in embeddings:
                embeddings[frame] = embedder.embed(images[frame:frame + 1], boxes[frame])
            matched = [embedding for bb, embedding in embeddings[frame]
                       if backend._iou(bb, boxes[frame][chosen]) >= 0.3]
            if len(matched) == 1:
                return frame, chosen, matched[0]
    return None


def unresolved_prefix(boxes, frame, index, start):
    """Do not allow the upstream geometric backfill to jump a gap or crossing."""
    q = boxes[frame][index]
    previous = (q[0], q[1], q[2] - q[0], q[3] - q[1])
    for i in range(frame - 1, start - 1, -1):
        candidates = [(x, y, r - x, b - y) for x, y, r, b in boxes[i]]
        j = _next_face(previous, candidates)
        if j is None:
            return list(range(start, i + 1))
        previous = candidates[j]
    return []


def identity_match(embedder, images, boxes, start, end, reference, backend):
    """Accept only an unambiguous identity match; an ordinal is not a cross-cut ID."""
    import comfy.model_management as mm

    for frame in range(start, end):
        mm.throw_exception_if_processing_interrupted()
        if not boxes[frame]:
            continue
        candidates = embedder.embed(images[frame:frame + 1], boxes[frame])
        scores = sorted(((float(embedder.best_match([c], reference)[1]), i)
                         for i, c in enumerate(candidates)), reverse=True)
        if not scores or scores[0][0] < embedder.default_threshold:
            continue
        if len(scores) > 1 and scores[0][0] - scores[1][0] < 0.05:
            continue
        overlaps = [backend._iou(q, candidates[scores[0][1]][0]) for q in boxes[frame]]
        if overlaps and max(overlaps) >= 0.5:
            return frame, max(range(len(overlaps)), key=overlaps.__getitem__)
    return None


def build_face_pick(images, detector, backend, position, reference, detector_name):
    boxes, confs, segments = detect_clip(images, detector, backend)
    if not any(boxes):
        raise ValueError("整段视频经高分辨率检测仍未找到可定位人脸，未执行增强；将保留原视频")
    embedder = backend._make_embedder("insightface", None)
    identity = None
    if position < 0:
        identity = embedder.embed_reference(reference, None, 0.35)
        if identity is None:
            raise ValueError("无法提取参考图身份，请使用清晰单人脸部图")
    picks = []
    unresolved = []
    locked = False
    for start, end in segments:
        anchor = None
        if not locked and position >= 0:
            match = position_anchor(images, boxes, start, end, position, embedder, backend)
            if match is not None:
                frame, index, identity = match
                anchor = (frame, index)
        elif identity is not None:
            anchor = identity_match(embedder, images, boxes, start, end, identity, backend)
        if anchor is None:
            picks.append({"segment": [start, end], "absent": True})
            continue
        frame, index = anchor
        unresolved.extend(unresolved_prefix(boxes, frame, index, start))
        picks.append({"segment": [start, end], "frame": frame, "box": index})
        locked = True
    if not locked:
        if position >= 0:
            raise ValueError(f"整段可识别画面均无法绑定第 {position + 1} 人，未执行增强；未找到可建立身份的稳定人脸轨迹，请检查人物定位")
        raise ValueError("整段视频无可靠参考身份匹配，未执行增强；请指定首次可识别画面从左第几人")
    return {"frames": len(boxes), "src_size": (int(images.shape[2]), int(images.shape[1])),
            "boxes": boxes, "confs": confs, "segments": segments, "picks": picks,
            "detector": detector_name, "confidence": 0.35, "unresolved_prefix": unresolved}
