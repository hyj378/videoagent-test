"""
Utility functions for loading and sampling video frames.
"""
from typing import List, Optional, Tuple

import numpy as np


def load_video_frames(
    video_path: str,
    frame_indices: Optional[List[int]] = None,
    fps: float = 1.0,
    max_frames: Optional[int] = None,
) -> Tuple[List[np.ndarray], List[int], float]:
    """
    Returns (frames, indices, video_fps).
    Falls back to a stub when decord is not available.
    """
    try:
        from decord import VideoReader, cpu
        vr = VideoReader(video_path, ctx=cpu(0))
        total = len(vr)
        native_fps = vr.get_avg_fps()

        if frame_indices is not None:
            indices = [min(i, total - 1) for i in frame_indices]
        elif max_frames is not None:
            step = max(1, total // max_frames)
            indices = list(range(0, total, step))[:max_frames]
        else:
            step = max(1, int(native_fps / fps))
            indices = list(range(0, total, step))

        frames = [vr[i].asnumpy() for i in indices]
        return frames, indices, native_fps

    except ImportError:
        # Stub: return blank frames so the pipeline can run without decord
        total = 300
        native_fps = 30.0
        if frame_indices is not None:
            indices = frame_indices
        elif max_frames is not None:
            step = max(1, total // max_frames)
            indices = list(range(0, total, step))[:max_frames]
        else:
            step = max(1, int(native_fps / fps))
            indices = list(range(0, total, step))
        frames = [np.zeros((224, 224, 3), dtype=np.uint8) for _ in indices]
        return frames, indices, native_fps


def get_video_duration(video_path: str) -> float:
    try:
        from decord import VideoReader, cpu
        vr = VideoReader(video_path, ctx=cpu(0))
        return len(vr) / vr.get_avg_fps()
    except Exception:
        return 60.0


def split_video_into_clips(
    video_path: str, num_clips: int = 6
) -> List[Tuple[float, float]]:
    """Returns list of (start_sec, end_sec) for each clip."""
    duration = get_video_duration(video_path)
    clip_len = duration / num_clips
    return [(i * clip_len, (i + 1) * clip_len) for i in range(num_clips)]


def sample_clip_frames(
    video_path: str,
    start_sec: float,
    end_sec: float,
    num_frames: int = 16,
) -> Tuple[List[np.ndarray], List[int]]:
    try:
        from decord import VideoReader, cpu
        vr = VideoReader(video_path, ctx=cpu(0))
        fps = vr.get_avg_fps()
        start_idx = int(start_sec * fps)
        end_idx = min(int(end_sec * fps), len(vr) - 1)
        step = max(1, (end_idx - start_idx) // num_frames)
        indices = list(range(start_idx, end_idx, step))[:num_frames]
        frames = [vr[i].asnumpy() for i in indices]
        return frames, indices
    except ImportError:
        indices = list(range(num_frames))
        frames = [np.zeros((224, 224, 3), dtype=np.uint8) for _ in indices]
        return frames, indices
