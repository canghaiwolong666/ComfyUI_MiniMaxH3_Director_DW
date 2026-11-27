"""Read and assemble real Director outputs without changing the sampler."""
from ..director.segment_outputs import checked_segments


class MiniMaxH3SegmentFrames:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"segments": ("MMX_DIR_SEGMENTS",),
                             "index": ("INT", {"default": 0, "min": 0}),
                             "saved_video": ("VIDEO",)}}

    # SaveVideo may emit a VIDEO list in segmented-export mode. Consume the whole
    # list as a barrier once; do not run this selector once per saved clip.
    INPUT_IS_LIST = True
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "select"
    CATEGORY = "MiniMax H3/Outputs"

    def select(self, segments, index, saved_video):
        if len(segments) != 1 or len(index) != 1 or not saved_video:
            raise ValueError("Segment selector requires one execution packet and saved originals")
        rows = checked_segments(segments[0])
        row = next((row for row in rows if row["index"] == int(index[0])), None)
        if row is None:
            raise ValueError(f"Segment {int(index[0]) + 1} has no actual output in this run")
        return (row["frames"],)


class MiniMaxH3SegmentAssemble:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"segments": ("MMX_DIR_SEGMENTS",), "images": ("IMAGE",)}}

    RETURN_TYPES = ("IMAGE",)
    OUTPUT_IS_LIST = (True,)
    FUNCTION = "assemble"
    CATEGORY = "MiniMax H3/Outputs"

    def assemble(self, segments, images):
        rows = checked_segments(segments)
        if int(images.shape[0]) != sum(row["frame_count"] for row in rows):
            raise ValueError("Enhanced output changed the actual segment frame count")
        if segments["mode"] == "all":
            return ([images],)
        if segments["mode"] != "segments":
            raise ValueError("Unsupported segment output mode")
        start, chunks = 0, []
        for row in rows:
            count = row["frame_count"]
            chunks.append(images[start:start + count])
            start += count
        return (chunks,)
