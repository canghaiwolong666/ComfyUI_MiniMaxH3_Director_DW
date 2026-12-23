"""Lossless backing for completed clips during a long segmented export."""

from __future__ import annotations

import logging
import mmap
import os
import shutil
import tempfile
import time

import torch

log = logging.getLogger("ComfyUI-MiniMaxH3-Director.director.capture")


def _mapped_frames(frames: torch.Tensor) -> torch.Tensor:
    """Write before mapping. A short write is recoverable, a full-disk SIGBUS isn't."""
    size = frames.numel() * frames.element_size()
    if shutil.disk_usage(tempfile.gettempdir()).free < size + (2 << 30):
        raise OSError("insufficient temp space to keep a 2 GiB reserve")
    # TemporaryFile is anonymous on POSIX and delete-on-close on Windows.
    # torch.frombuffer holds the mmap until the last tensor/view is released,
    # including any downstream views kept alive by ComfyUI's execution cache.
    with tempfile.TemporaryFile(prefix="minimax-h3-") as stream:
        batch = max(1, (16 << 20) // (size // len(frames)))
        for start in range(0, len(frames), batch):
            block = frames[start:start + batch].detach().contiguous().numpy()
            data = memoryview(block).cast("B")
            if stream.write(data) != len(data):
                raise OSError("short write while backing segment frames")
        stream.flush()
        if os.fstat(stream.fileno()).st_size != size:
            raise OSError("incomplete segment backing file")
        backing = mmap.mmap(stream.fileno(), size, access=mmap.ACCESS_WRITE)
    return torch.frombuffer(backing, dtype=frames.dtype).reshape(frames.shape)


class CaptureStorage:
    """One execution's budget for older clips. No references to output tensors."""

    def __init__(self, ram_budget: int = 1 << 30):
        self.remaining = ram_budget
        self.mapped_bytes = 0
        self.elapsed = 0.0
        self.disabled = False

    def retain(self, *clips):
        """Keep final/pre-refine/pre-face aliases shared, even after a tail trim."""
        retained = {}
        result = []
        for clip in clips:
            if (not isinstance(clip, torch.Tensor)
                    or clip.device.type != "cpu" or clip.dtype != torch.float32
                    or clip.ndim != 4 or clip.numel() == 0 or clip.requires_grad):
                result.append(clip)
                continue
            key = (clip.data_ptr(), clip.shape, clip.stride())
            if key not in retained:
                size = clip.numel() * clip.element_size()
                retained[key] = clip
                if size <= self.remaining:
                    # A post-pin slice can still own the entire untrimmed clip.
                    # Only compact it when keeping that storage exceeds the budget.
                    if clip.untyped_storage().nbytes() > self.remaining:
                        try:
                            retained[key] = clip.clone(memory_format=torch.contiguous_format)
                        except (RuntimeError, MemoryError) as exc:
                            log.warning("Keeping original segment view: %s", exc)
                    self.remaining = max(0, self.remaining - retained[key].untyped_storage().nbytes())
                elif not self.disabled:
                    started = time.perf_counter()
                    try:
                        retained[key] = _mapped_frames(clip)
                        self.mapped_bytes += size
                    except (OSError, RuntimeError, ValueError, BufferError, OverflowError, MemoryError) as exc:
                        self.disabled = True
                        log.warning("Segment backing unavailable, retaining frames in RAM: %s", exc)
                    finally:
                        self.elapsed += time.perf_counter() - started
            result.append(retained[key])
        return result
