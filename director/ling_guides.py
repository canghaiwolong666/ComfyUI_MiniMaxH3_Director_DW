"""LinG TV — validate approved, timed image guides before first-pass sampling."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

PROTOCOL = "ling-keyframes-v1"


def _path(file):
    import folder_paths

    root = Path(folder_paths.get_input_directory()).resolve(strict=True)
    if not isinstance(file, str) or not file or "\\" in file or ":" in file or Path(file).is_absolute():
        raise ValueError("Invalid guide input name")
    path = (root / file).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size > 100 * 1024**2:
        raise ValueError("Invalid guide input file")
    return path


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def signature(spatial):
    if not isinstance(spatial, dict) or spatial.get("protocol") != PROTOCOL or spatial.get("mode") != "keyframes":
        raise ValueError("Unsupported Director guide format")
    guides = spatial.get("guides")
    if not isinstance(guides, list) or not 1 <= len(guides) <= 8:
        raise ValueError("Expected 1–8 approved keyframes")
    seen = set()
    files = []
    for item in guides:
        frame = item.get("frame") if isinstance(item, dict) else None
        if type(frame) is not int or frame in seen or not 0 <= frame < spatial["frames"]:
            raise ValueError("Duplicate or out-of-range keyframe")
        seen.add(frame)
        path = _path(item.get("file"))
        files.append([frame, _digest(path)])
    return files


def disk_signature(timeline_data):
    if not isinstance(timeline_data, str) or '"spatial"' not in timeline_data:
        return []
    return [[i, signature(row["spatial"])] for i, row in enumerate(json.loads(timeline_data).get("segments", []))
            if row.get("spatial") is not None]


def bind_guides(plan, timeline_data, protocol, incompatible):
    if not timeline_data or '"spatial"' not in timeline_data:
        return
    rows = json.loads(timeline_data).get("segments", [])
    for i, row in enumerate(rows):
        spec = row.get("spatial")
        if spec is None:
            continue
        if protocol != PROTOCOL or incompatible or len(rows) != len(plan.segments):
            raise ValueError("Timed keyframes require a compatible standalone Director timeline")
        seg = plan.segments[i]
        if (seg.index != i or seg.task_key not in ("t2v", "r2v") or
                (i and plan.continuity_enabled and seg.continuity_from_prev)):
            raise ValueError("Timed keyframes require t2v/r2v with no previous-segment context")
        if (not isinstance(spec, dict) or spec.get("frames") != seg.frame_count or
                spec.get("fps") != plan.frame_rate or spec.get("width") != plan.width or
                spec.get("height") != plan.height or spec.get("strength") != 1):
            raise ValueError("Keyframe geometry, frame count, fps or strength differs from the sampling plan")
        seg.guide_identity = signature(spec)
        seg.timed_guides = spec["guides"]


def inject_guides(seg, positive, latent, vae, width, height, length):
    """AddGuide returns only positive. Keep the official AV latent and all reference blocks."""
    import numpy as np
    import torch
    from PIL import Image
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3AddGuide

    if length != seg.frame_count or positive[0][1].get("minimax_keyframes"):
        raise ValueError("Keyframe timeline conflicts with the active context")
    refs = positive[0][1].get("minimax_refs", [])
    for pos, guide in enumerate(seg.timed_guides):
        frame = guide["frame"]
        data = _path(guide["file"]).read_bytes()
        if [frame, hashlib.sha256(data).hexdigest()] != seg.guide_identity[pos]:
            raise ValueError("Keyframe file changed during preparation")
        from io import BytesIO
        with Image.open(BytesIO(data)) as image:
            if image.format not in ("JPEG", "PNG") or image.size != (width, height):
                raise ValueError("Expected a prepared PNG/JPEG at sampling dimensions")
            pixels = torch.from_numpy(np.array(image.convert("RGB"), dtype=np.float32)).unsqueeze(0).div_(255)
        result = MiniMaxH3AddGuide.execute(positive=positive, latent=latent, frame_idx=frame, vae=vae, image=pixels)
        positive = getattr(result, "args", result)[0]
        meta = positive[0][1]
        keys = meta.get("minimax_keyframes", [])
        if (len(keys) != pos + 1 or keys[-1].get("resolved_frame_index") != frame or
                keys[-1].get("latent") is None or len(meta.get("minimax_refs", [])) != len(refs)):
            raise ValueError("H3 did not preserve the requested keyframe and reference conditions")
    return positive


def verify_reference_slots(seg, row):
    # On a failed load never let Picture N+1 silently become Picture N.
    for name, file, loaded in (("refs", "imageFile", seg.refs), ("refVideos", "videoFile", seg.ref_videos)):
        slots = [int(item.get("index", item.get("slot", i))) for i, item in enumerate(row.get(name) or [])
                 if item.get(file)]
        if slots and (len(slots) != len(set(slots)) or not set(slots).issubset({ref.index for ref in loaded})):
            raise ValueError(f"Segment {seg.index+1}: {name} failed to load or duplicate reference slot")


def verify_conditions(positive, images, videos, guides):
    meta = positive[0][1]
    blocks = meta.get("minimax_refs", [])
    actual = [r.get("kind") for r in blocks if r.get("latent") is not None]
    expected = ["image"] * len(images or {}) + ["video"] * len(videos or {})
    if ["video" if k == "video_audio" else k for k in actual] != expected:
        raise ValueError("H3 visual reference count or order changed during conditioning")
    indices = [item["frame"] for item in guides]
    if indices != [k.get("resolved_frame_index") for k in meta.get("minimax_keyframes", [])]:
        raise ValueError("H3 timed conditions changed before sampling")
    return f"H3 conditioning: images={len(images or {})}, videos={len(videos or {})}, timed_frames={indices}"
