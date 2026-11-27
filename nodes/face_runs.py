"""Reliable local-repair spans. Frame indices always refer to the tracker crop batch."""
import math


def track_layout(transform, count):
    source = transform.get("source", list(range(count)))
    detected = transform.get("detected", [])
    absent = transform.get("absent", [False] * count)
    if not count or any(len(v) != count for v in (source, detected, absent)):
        raise ValueError("人脸轨迹检测标记与裁剪帧数不一致")
    if any(not isinstance(v, int) or v < 0 for v in source) or any(
        b <= a for a, b in zip(source, source[1:])
    ):
        raise ValueError("人脸轨迹时间顺序无效")
    segments = transform.get("segments") or [(0, count)]
    cursor = 0
    for a, b in segments:
        if a != cursor or not a < b <= count:
            raise ValueError("人脸轨迹镜头边界无效")
        cursor = b
    if cursor != count:
        raise ValueError("人脸轨迹镜头边界不完整")
    edges = {0, count, *(a for a, _ in segments), *(b for _, b in segments)}
    edges.update(i for i in range(1, count) if source[i] != source[i - 1] + 1)
    return source, [bool(d) and not a for d, a in zip(detected, absent)], sorted(edges)


def reliable_runs(transform, count):
    _, valid, edges = track_layout(transform, count)
    runs = []
    for start, end in zip(edges, edges[1:]):
        a = start
        while a < end:
            if not valid[a]:
                a += 1
                continue
            b = a + 1
            while b < end and valid[b]:
                b += 1
            runs.append((a, b))
            a = b
    return runs


def _next_face(previous, boxes):
    """Conservative geometric gate: ambiguous overlaps/crossings are never filled."""
    x, y, w, h = previous
    costs = []
    for i, (bx, by, bw, bh) in enumerate(boxes):
        if min(w, h, bw, bh) <= 0 or max(bh / h, h / bh) > 1.6:
            continue
        distance = math.hypot(bx + bw / 2 - x - w / 2, by + bh / 2 - y - h / 2) / min(h, bh)
        if distance <= 1:
            costs.append((distance + abs(math.log(bh / h)), i))
    costs.sort()
    if not costs:
        return None
    if len(costs) > 1 and costs[1][0] <= costs[0][0] * 2 + 0.15:
        return None
    bx, by, bw, bh = boxes[costs[0][1]]
    for i, (ox, oy, ow, oh) in enumerate(boxes):
        if i == costs[0][1]:
            continue
        overlap = max(0, min(bx+bw, ox+ow)-max(bx, ox)) * max(0, min(by+bh, oy+oh)-max(by, oy))
        if overlap / max(1e-6, bw*bh + ow*oh - overlap) > 0.2:
            return None
    return costs[0][1]


def bidirectional_gap(left, right, candidates):
    """Require the same unique detections in both directions AND both end anchors."""
    if not 1 <= len(candidates) <= 8:
        return None
    forward, reverse = [], []
    previous = left
    for boxes in [*candidates, [right]]:
        index = _next_face(previous, boxes)
        if index is None:
            return None
        forward.append(index)
        previous = boxes[index]
    previous = right
    for boxes in [*reversed(candidates), [left]]:
        index = _next_face(previous, boxes)
        if index is None:
            return None
        reverse.append(index)
        previous = boxes[index]
    return forward[:-1] if forward[:-1] == list(reversed(reverse[:-1])) else None


def prepare_local_track(images, crops, transform, detector, backend):
    """Recheck short dropouts, then set explicit weights for only reliable spans."""
    from ..director.face_refine.track import _to_bgr_u8
    import comfy.model_management as mm

    count = int(crops.shape[0])
    source, valid, edges = track_layout(transform, count)
    if any(len(transform[key]) != count for key in ("boxes", "face_rect")) or source[-1] >= images.shape[0]:
        raise ValueError("人脸轨迹坐标或源视频帧数不一致")
    transform = {**transform, "boxes": list(transform["boxes"]),
                 "face_rect": list(transform["face_rect"]), "detected": list(valid)}
    cw, ch = transform["canvas"]
    width, height = transform["src_size"]
    recovered = []

    def face_box(i):
        x, y, w, h = transform["boxes"][i]
        fx, fy, fw, fh = transform["face_rect"][i]
        return x + fx * w / cw, y + fy * h / ch, fw * w / cw, fh * h / ch

    for start, end in zip(edges, edges[1:]):
        a = start
        while a < end:
            if valid[a]:
                a += 1
                continue
            b = a + 1
            while b < end and not valid[b]:
                b += 1
            # Never extrapolate into tails, absences or long occlusions.
            if a > start and b < end and b - a <= 8 and not any(
                transform.get("absent", [False] * len(valid))[a:b]
            ):
                candidates = []
                for i in range(a, b):
                    mm.throw_exception_if_processing_interrupted()
                    boxes = detector.predict(_to_bgr_u8(images[source[i]]), conf=0.35, verbose=False)[0].boxes
                    candidates.append([(x, y, r-x, bottom-y) for x, y, r, bottom in boxes.xyxy.tolist()])
                picks = bidirectional_gap(face_box(a - 1), face_box(b), candidates)
                if picks is not None:
                    for i, boxes, pick in zip(range(a, b), candidates, picks):
                        fx, fy, fw, fh = boxes[pick]
                        bh = min(fh * 2.5, height, width * ch / cw)
                        bw = bh * cw / ch
                        x = min(max(fx + fw / 2 - bw / 2, 0), width - bw)
                        y = min(max(fy + fh / 2 - bh / 2, 0), height - bh)
                        box = (x, y, bw, bh)
                        transform["boxes"][i] = box
                        transform["face_rect"][i] = ((fx-x)*cw/bw, (fy-y)*ch/bh, fw*cw/bw, fh*ch/bh)
                        crops[i:i+1] = backend._affine_crop(images[source[i]:source[i]+1], box, cw, ch).to(crops.dtype)
                        transform["detected"][i] = True
                        recovered.append(source[i])
            a = b
    runs = reliable_runs(transform, len(valid))
    weights = [0.0] * len(valid)
    # Fade on reliable frames next to a rejected interval, never paint its missing face.
    for a, b in runs:
        for i in range(a, b):
            weights[i] = min(1.0, (i-a+1)/4 if a not in edges else 1.0,
                             (b-i)/4 if b not in edges else 1.0)
    transform["weights"] = weights
    tiny = sum(face_box(i)[3] < 24 for i, d in enumerate(transform["detected"]) if d)
    note = (f"local tracking: recovered={len(recovered)} frames {recovered}; "
            f"skipped={sum(not d for d in transform['detected'])}; runs={len(runs)}; "
            f"small faces (<24px)={tiny} (detail uncertain)")
    return crops, transform, note


def slice_transform(transform, a, b, count):
    result = dict(transform)
    for key in ("boxes", "source", "detected", "weights", "absent", "face_rect"):
        if key in transform:
            if len(transform[key]) != count:
                raise ValueError(f"人脸轨迹 {key} 长度不一致")
            result[key] = transform[key][a:b]
    result["source"] = transform.get("source", list(range(count)))[a:b]
    result["frames"] = b - a
    result["segments"] = [(0, b - a)]
    return result
