"""Stable cache slots for timeline cards and graph-wired groups."""

import hashlib


def segment_identity(seg, plan):
    index = int(seg.index)
    groups = (getattr(plan, "external_groups_witness", None) or {}).get("groups") or []
    if index < len(groups):
        group = groups[index]
        if group.get("node"):
            occurrence = sum(g.get("node") == group["node"] for g in groups[:index])
            return f"group:{group['node']}:{occurrence}"
    if getattr(seg, "cache_id", ""):
        return f"card:{seg.cache_id}"
    cards = (getattr(plan, "raw", None) or {}).get("segments") or []
    ui_index = getattr(seg, "timeline_index", index)
    if 0 <= ui_index < len(cards) and cards[ui_index].get("id") is not None:
        return f"card:{cards[ui_index]['id']}"
    # Legacy/API timelines without ids still have content-checked positional slots.
    return f"legacy:{index}"


def cache_slot(seg, plan):
    identity = segment_identity(seg, plan)
    if identity.startswith("legacy:"):
        return int(seg.index)
    return int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], "big")
