"""
ToolFactory: registers all tools and dispatches by name.
"""
from typing import Any, Dict, List, Optional

from config import ToolConfig
from .base import BaseTool, ToolOutput
from .sampling import GlobalSamplingTool, TimestampRetrievalTool
from .retrieval import VideoRetrievalTool, ImageRetrievalTool
from .browser import (
    VLMBackend,
    RoughBrowserTool,
    FineBrowserTool,
    SpatialTool,
    GroundingTool,
)

# Canonical tool names (used in plans)
TOOL_NAMES = [
    "Global Sampling",
    "Video Retrieval",
    "Image Retrieval",
    "Time Stamp Retrieval",
    "Rough Browser",
    "Fine Browser",
    "Spatial Tool",
    "Grounding Tool",
]


class ToolFactory:
    def __init__(self, cfg: ToolConfig, device: str = "cuda") -> None:
        self.cfg = cfg
        self.device = device
        self._tools: Dict[str, BaseTool] = {}
        self._vlm_cache: Dict[str, VLMBackend] = {}
        self._build()

    # ------------------------------------------------------------------ #
    def _get_vlm(self, model_path: str) -> VLMBackend:
        if model_path not in self._vlm_cache:
            self._vlm_cache[model_path] = VLMBackend(
                model_path=model_path,
                device=self.device,
            )
        return self._vlm_cache[model_path]

    def _build(self) -> None:
        cfg = self.cfg
        rough_vlm = self._get_vlm(cfg.rough_browser_model)
        fine_vlm = self._get_vlm(cfg.fine_browser_model)
        spatial_vlm = self._get_vlm(cfg.spatial_tool_model)
        grounding_vlm = self._get_vlm(cfg.grounding_tool_model)

        self._tools = {
            "Global Sampling": GlobalSamplingTool(num_frames=cfg.rough_browser_frames),
            "Time Stamp Retrieval": TimestampRetrievalTool(num_frames=cfg.rough_browser_frames),
            "Video Retrieval": VideoRetrievalTool(
                num_clips=cfg.num_video_clips,
                num_frames=cfg.rough_browser_frames,
            ),
            "Image Retrieval": ImageRetrievalTool(
                fps=cfg.video_fps_for_retrieval,
                top_k=cfg.rough_browser_frames,
            ),
            "Rough Browser": RoughBrowserTool(rough_vlm, cfg.rough_browser_frames),
            "Fine Browser": FineBrowserTool(fine_vlm, cfg.fine_browser_frames),
            "Spatial Tool": SpatialTool(spatial_vlm, cfg.spatial_tool_frames),
            "Grounding Tool": GroundingTool(grounding_vlm),
        }

    # ------------------------------------------------------------------ #
    def run(
        self,
        tool_name: str,
        video_path: str,
        key_info: str,
        question: str,
        options: str = "",
        prev_output: Optional[ToolOutput] = None,
        **kwargs: Any,
    ) -> ToolOutput:
        tool = self._tools.get(tool_name)
        if tool is None:
            raise ValueError(f"Unknown tool: {tool_name!r}. Available: {list(self._tools)}")

        # Pass previous frames to browser tools when retrieval already ran
        if prev_output is not None and prev_output.frames:
            kwargs.setdefault("frames", prev_output.frames)
            kwargs.setdefault("frame_indices", prev_output.frame_indices)

        return tool.run(
            video_path=video_path,
            key_info=key_info,
            question=question,
            options=options,
            **kwargs,
        )

    def available_tools(self) -> List[str]:
        return list(self._tools.keys())
