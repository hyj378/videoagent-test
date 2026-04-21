"""
Global Sampling and Timestamp Retrieval tools.
"""
from typing import Any

from .base import BaseTool, ToolOutput
from .video_utils import load_video_frames, sample_clip_frames


class GlobalSamplingTool(BaseTool):
    """Uniformly samples N frames across the entire video."""
    name = "Global Sampling"

    def __init__(self, num_frames: int = 16) -> None:
        self.num_frames = num_frames

    def run(
        self,
        video_path: str,
        key_info: str,
        question: str,
        options: str = "",
        **kwargs: Any,
    ) -> ToolOutput:
        frames, indices, _ = load_video_frames(
            video_path, max_frames=self.num_frames
        )
        text = (
            f"Uniform Sampling {len(indices)} frames of the video. "
            f"The frame index list is {indices}"
        )
        return ToolOutput(
            tool_name=self.name,
            frame_indices=indices,
            frames=frames,
            text_output=text,
        )


class TimestampRetrievalTool(BaseTool):
    """Extracts a 1-minute segment centred at a mentioned timestamp."""
    name = "Time Stamp Retrieval"

    def __init__(self, window_sec: float = 30.0, num_frames: int = 16) -> None:
        self.window_sec = window_sec
        self.num_frames = num_frames

    def run(
        self,
        video_path: str,
        key_info: str,
        question: str,
        options: str = "",
        timestamp_sec: float = 0.0,
        **kwargs: Any,
    ) -> ToolOutput:
        start = max(0.0, timestamp_sec - self.window_sec)
        end = timestamp_sec + self.window_sec
        frames, indices = sample_clip_frames(
            video_path, start, end, self.num_frames
        )
        text = (
            f"Extracted {len(indices)} frames around timestamp {timestamp_sec:.1f}s "
            f"[{start:.1f}s – {end:.1f}s]. Frame index list is {indices}"
        )
        return ToolOutput(
            tool_name=self.name,
            frame_indices=indices,
            frames=frames,
            text_output=text,
        )
