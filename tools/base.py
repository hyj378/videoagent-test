from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class ToolOutput:
    tool_name: str
    frame_indices: List[int]
    frames: Optional[List[np.ndarray]]  # HxWx3 uint8
    text_output: str                    # LLM response or retrieval summary
    answer: Optional[str] = None        # extracted answer letter if present
    timestamp: Optional[str] = None     # for grounding tool


class BaseTool(ABC):
    name: str = "base"

    @abstractmethod
    def run(
        self,
        video_path: str,
        key_info: str,
        question: str,
        options: str = "",
        **kwargs: Any,
    ) -> ToolOutput:
        ...

    # ------------------------------------------------------------------ #
    @staticmethod
    def _parse_answer(text: str) -> Optional[str]:
        """Extract ##Answer value from model output."""
        for line in text.splitlines():
            if line.strip().startswith("##Answer:"):
                val = line.split("##Answer:", 1)[1].strip()
                return val if val.lower() != "xx" else None
        return None

    @staticmethod
    def _parse_timestamp(text: str) -> Optional[str]:
        """Extract ##Timestamp value from model output."""
        for line in text.splitlines():
            if line.strip().startswith("##Timestamp:"):
                return line.split("##Timestamp:", 1)[1].strip()
        return None
