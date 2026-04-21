"""
Video Retrieval (ASP-CLIP) and Image Retrieval (CLIP) tools.
"""
from typing import Any, List, Optional, Tuple

import numpy as np

from .base import BaseTool, ToolOutput
from .video_utils import (
    load_video_frames,
    sample_clip_frames,
    split_video_into_clips,
)


class CLIPEncoder:
    """Lazy-loaded CLIP encoder. Falls back to random scores if unavailable."""

    def __init__(self, model_name: str = "ViT-B-16", pretrained: str = "openai") -> None:
        self._model = None
        self._preprocess = None
        self._tokenize = None
        self.model_name = model_name
        self.pretrained = pretrained

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import open_clip
            import torch
            model, _, preprocess = open_clip.create_model_and_transforms(
                self.model_name, pretrained=self.pretrained
            )
            model.eval()
            self._model = model
            self._preprocess = preprocess
            self._tokenize = open_clip.get_tokenizer(self.model_name)
        except ImportError:
            pass

    def encode_text(self, text: str) -> np.ndarray:
        self._load()
        if self._model is None:
            return np.random.randn(512).astype(np.float32)
        import torch
        tokens = self._tokenize([text])
        with torch.no_grad():
            feats = self._model.encode_text(tokens)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats[0].cpu().numpy()

    def encode_image(self, frame: np.ndarray) -> np.ndarray:
        self._load()
        if self._model is None:
            return np.random.randn(512).astype(np.float32)
        import torch
        from PIL import Image
        pil = Image.fromarray(frame)
        tensor = self._preprocess(pil).unsqueeze(0)
        with torch.no_grad():
            feats = self._model.encode_image(tensor)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats[0].cpu().numpy()

    def similarity(self, text_feat: np.ndarray, image_feat: np.ndarray) -> float:
        return float(np.dot(text_feat, image_feat))


_clip_encoder: Optional[CLIPEncoder] = None


def _get_clip() -> CLIPEncoder:
    global _clip_encoder
    if _clip_encoder is None:
        _clip_encoder = CLIPEncoder()
    return _clip_encoder


class VideoRetrievalTool(BaseTool):
    """
    Splits video into num_clips equal clips, scores each with CLIP against
    the key_info query, and returns frames from the highest-scoring clip.
    """
    name = "Video Retrieval"

    def __init__(self, num_clips: int = 6, num_frames: int = 16) -> None:
        self.num_clips = num_clips
        self.num_frames = num_frames

    def run(
        self,
        video_path: str,
        key_info: str,
        question: str,
        options: str = "",
        **kwargs: Any,
    ) -> ToolOutput:
        clip_enc = _get_clip()
        text_feat = clip_enc.encode_text(key_info)
        clips = split_video_into_clips(video_path, self.num_clips)

        best_clip_idx = 0
        best_score = -1.0
        clip_scores: List[float] = []

        for idx, (start, end) in enumerate(clips):
            # Sample a few frames per clip for scoring
            frames, _ = sample_clip_frames(video_path, start, end, num_frames=4)
            if frames:
                img_feat = np.mean(
                    [clip_enc.encode_image(f) for f in frames], axis=0
                )
                img_feat /= np.linalg.norm(img_feat) + 1e-8
                score = clip_enc.similarity(text_feat, img_feat)
            else:
                score = 0.0
            clip_scores.append(score)
            if score > best_score:
                best_score = score
                best_clip_idx = idx

        start, end = clips[best_clip_idx]
        frames, indices = sample_clip_frames(
            video_path, start, end, self.num_frames
        )
        text = (
            f"Sample {len(indices)} frames on clip {best_clip_idx + 1} of the video "
            f"based on key info. The frame index list is {indices}"
        )
        return ToolOutput(
            tool_name=self.name,
            frame_indices=indices,
            frames=frames,
            text_output=text,
        )


class ImageRetrievalTool(BaseTool):
    """
    Samples video at 2 FPS, scores every frame with CLIP against key_info,
    returns top-K frames.
    """
    name = "Image Retrieval"

    def __init__(self, fps: float = 2.0, top_k: int = 16) -> None:
        self.fps = fps
        self.top_k = top_k

    def run(
        self,
        video_path: str,
        key_info: str,
        question: str,
        options: str = "",
        **kwargs: Any,
    ) -> ToolOutput:
        clip_enc = _get_clip()
        text_feat = clip_enc.encode_text(key_info)

        frames, indices, _ = load_video_frames(video_path, fps=self.fps)

        if not frames:
            return ToolOutput(
                tool_name=self.name,
                frame_indices=[],
                frames=[],
                text_output="No frames retrieved.",
            )

        scores = [clip_enc.similarity(text_feat, clip_enc.encode_image(f)) for f in frames]
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        top = sorted(ranked[: self.top_k])

        sel_frames = [frames[i] for i in top]
        sel_indices = [indices[i] for i in top]

        text = (
            f"Retrieve the top {len(sel_indices)} frames with the highest similarity. "
            f"The frame index list is {sel_indices}"
        )
        return ToolOutput(
            tool_name=self.name,
            frame_indices=sel_indices,
            frames=sel_frames,
            text_output=text,
        )
