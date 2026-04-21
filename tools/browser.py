"""
Browser tools: Rough Browser, Fine Browser, Spatial Tool, Grounding Tool.
All invoke a VLM (Vision-Language Model) on selected frames.
"""
from typing import Any, Dict, List, Optional

import numpy as np

from .base import BaseTool, ToolOutput
from .video_utils import load_video_frames, sample_clip_frames
from prompts import PromptTemplates


class VLMBackend:
    """
    Thin wrapper around a Vision-Language Model.
    Supports local HuggingFace models and OpenAI API.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        dtype: str = "bfloat16",
        use_flash_attention: bool = True,
        max_new_tokens: int = 512,
    ) -> None:
        self.model_path = model_path
        self.device = device
        self.dtype = dtype
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._processor = None

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

            dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
            torch_dtype = dtype_map.get(self.dtype, torch.bfloat16)

            self._processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
            self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_path,
                torch_dtype=torch_dtype,
                device_map=self.device,
                trust_remote_code=True,
            )
        except Exception as e:
            print(f"[VLMBackend] Could not load {self.model_path}: {e}")
            print("[VLMBackend] Falling back to stub responses.")

    def generate(self, prompt: str, frames: List[np.ndarray]) -> str:
        self._load()
        if self._model is None:
            # Stub response for testing without GPU
            return "##Answer: A\n##Summary: The scene shows relevant content for the query."

        try:
            from PIL import Image
            import torch

            pil_frames = [Image.fromarray(f) for f in frames]
            messages = [
                {
                    "role": "user",
                    "content": [
                        *[{"type": "image", "image": img} for img in pil_frames],
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            text = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self._processor(
                text=[text],
                images=pil_frames,
                return_tensors="pt",
                padding=True,
            ).to(self.device)

            with torch.no_grad():
                output_ids = self._model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                )
            generated = output_ids[:, inputs["input_ids"].shape[1]:]
            return self._processor.batch_decode(generated, skip_special_tokens=True)[0]

        except Exception as e:
            return f"##Answer: None\n##Summary: Error during inference: {e}"


# ------------------------------------------------------------------ #
# Browser Tools
# ------------------------------------------------------------------ #

class RoughBrowserTool(BaseTool):
    """Processes 16 frames with a VLM for rapid overview."""
    name = "Rough Browser"

    def __init__(self, vlm: VLMBackend, num_frames: int = 16) -> None:
        self.vlm = vlm
        self.num_frames = num_frames

    def run(
        self,
        video_path: str,
        key_info: str,
        question: str,
        options: str = "",
        frames: Optional[List[np.ndarray]] = None,
        frame_indices: Optional[List[int]] = None,
        **kwargs: Any,
    ) -> ToolOutput:
        if frames is None:
            frames, frame_indices, _ = load_video_frames(
                video_path, max_frames=self.num_frames
            )

        prompt = PromptTemplates.ROUGH_BROWSER.format(
            question=question,
            options=options or "None",
            key_info=key_info,
        )
        response = self.vlm.generate(prompt, frames)
        answer = self._parse_answer(response)
        return ToolOutput(
            tool_name=self.name,
            frame_indices=frame_indices or [],
            frames=frames,
            text_output=response,
            answer=answer,
        )


class FineBrowserTool(BaseTool):
    """Processes 32 frames with a VLM for fine-grained analysis."""
    name = "Fine Browser"

    def __init__(self, vlm: VLMBackend, num_frames: int = 32) -> None:
        self.vlm = vlm
        self.num_frames = num_frames

    def run(
        self,
        video_path: str,
        key_info: str,
        question: str,
        options: str = "",
        frames: Optional[List[np.ndarray]] = None,
        frame_indices: Optional[List[int]] = None,
        **kwargs: Any,
    ) -> ToolOutput:
        if frames is None:
            frames, frame_indices, _ = load_video_frames(
                video_path, max_frames=self.num_frames
            )

        prompt = PromptTemplates.FINE_BROWSER.format(
            question=question,
            options=options or "None",
            key_info=key_info,
        )
        response = self.vlm.generate(prompt, frames)
        answer = self._parse_answer(response)
        return ToolOutput(
            tool_name=self.name,
            frame_indices=frame_indices or [],
            frames=frames,
            text_output=response,
            answer=answer,
        )


class SpatialTool(BaseTool):
    """Specialized tool for spatial reasoning (VSIBench)."""
    name = "Spatial Tool"

    def __init__(self, vlm: VLMBackend, num_frames: int = 16) -> None:
        self.vlm = vlm
        self.num_frames = num_frames

    def run(
        self,
        video_path: str,
        key_info: str,
        question: str,
        options: str = "",
        frames: Optional[List[np.ndarray]] = None,
        frame_indices: Optional[List[int]] = None,
        **kwargs: Any,
    ) -> ToolOutput:
        if frames is None:
            frames, frame_indices, _ = load_video_frames(
                video_path, max_frames=self.num_frames
            )

        prompt = PromptTemplates.SPATIAL_TOOL.format(
            question=question,
            options=options or "None",
            key_info=key_info,
        )
        response = self.vlm.generate(prompt, frames)
        answer = self._parse_answer(response)
        return ToolOutput(
            tool_name=self.name,
            frame_indices=frame_indices or [],
            frames=frames,
            text_output=response,
            answer=answer,
        )


class GroundingTool(BaseTool):
    """Specialized tool for temporal grounding (Charades-STA)."""
    name = "Grounding Tool"

    def __init__(self, vlm: VLMBackend) -> None:
        self.vlm = vlm

    def run(
        self,
        video_path: str,
        key_info: str,
        question: str,
        options: str = "",
        frames: Optional[List[np.ndarray]] = None,
        frame_indices: Optional[List[int]] = None,
        **kwargs: Any,
    ) -> ToolOutput:
        if frames is None:
            frames, frame_indices, _ = load_video_frames(
                video_path, fps=2.0, max_frames=64
            )

        prompt = PromptTemplates.GROUNDING_TOOL.format(key_info=key_info)
        response = self.vlm.generate(prompt, frames)
        timestamp = self._parse_timestamp(response)
        return ToolOutput(
            tool_name=self.name,
            frame_indices=frame_indices or [],
            frames=frames,
            text_output=response,
            timestamp=timestamp,
        )
