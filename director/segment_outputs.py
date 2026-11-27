"""Execution-scoped decoded outputs. No file lookup, duration inference or sampling."""
from __future__ import annotations


def capture_segment_outputs(combined, chunks, segments, mode, fps):
    packet = {"version": 1, "mode": mode, "fps": float(fps), "segments": ()}
    counts = [int(chunk.shape[0]) for chunk in chunks]
    indices = [int(segment.index) for segment in segments]
    if not counts or len(counts) != len(indices) or len(set(indices)) != len(indices) or min(counts) < 1:
        return {**packet, "error": "Actual segment outputs are incomplete or duplicated"}
    if mode == "all":
        # Keep the author's seam processing. Boundaries come solely from the
        # actual post-trim tensors, never from requested timeline durations.
        if int(combined.shape[0]) != sum(counts):
            return {**packet, "error": "Actual segment counts do not match the combined output"}
        start, frames = 0, []
        for count in counts:
            frames.append(combined[start:start + count])
            start += count
    elif mode == "segments":
        frames = chunks
    else:
        return {**packet, "error": "Unsupported segment output mode"}
    packet["segments"] = tuple(
        {"index": index, "frames": frame, "frame_count": count}
        for index, frame, count in zip(indices, frames, counts)
    )
    return packet


def checked_segments(packet):
    if not isinstance(packet, dict) or packet.get("version") != 1:
        raise ValueError("Actual segment output protocol is unavailable")
    if packet.get("error"):
        raise ValueError(packet["error"])
    rows = packet.get("segments") or ()
    if not rows or len({row["index"] for row in rows}) != len(rows):
        raise ValueError("Actual segment outputs are missing or duplicated")
    for row in rows:
        if row["frame_count"] < 1 or int(row["frames"].shape[0]) != row["frame_count"]:
            raise ValueError("Actual segment frame count is inconsistent")
    return rows


def bind_final_images(packet, images):
    """Use exactly the finalized native IMAGE output, or fail only the LMS branch."""
    if not isinstance(packet, dict) or packet.get("error"):
        return packet
    rows = packet["segments"]
    counts = [row["frame_count"] for row in rows]
    if packet["mode"] == "all":
        if len(images) != 1 or int(images[0].shape[0]) != sum(counts):
            return {**packet, "error": "Final video length differs from actual segment outputs"}
        start, frames = 0, []
        for count in counts:
            frames.append(images[0][start:start + count])
            start += count
    else:
        if len(images) != len(rows) or [int(image.shape[0]) for image in images] != counts:
            return {**packet, "error": "Final segment outputs are incomplete"}
        frames = images
    return {**packet, "segments": tuple({**row, "frames": frame} for row, frame in zip(rows, frames))}
