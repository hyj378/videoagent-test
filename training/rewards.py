"""
Three reward types from the MARL paper:
  R_res    : result reward (correct / incorrect final answer)
  R_format : format reward (parsable plan, valid tool calls)
  R_col    : collaboration reward (GPT-4o evaluator, binary)
"""
import re
from typing import Dict, List, Optional

from config import TrainingConfig


class RewardCalculator:

    def __init__(self, cfg: TrainingConfig, openai_api_key: Optional[str] = None) -> None:
        self.cfg = cfg
        self._openai_key = openai_api_key

    # ------------------------------------------------------------------ #
    # R_res
    # ------------------------------------------------------------------ #
    def result_reward(self, predicted: Optional[str], ground_truth: str) -> float:
        if not predicted:
            return self.cfg.reward_incorrect
        pred = predicted.strip().upper().split()[0] if predicted else ""
        gt = ground_truth.strip().upper().split()[0]
        return self.cfg.reward_correct if pred == gt else self.cfg.reward_incorrect

    # ------------------------------------------------------------------ #
    # R_format
    # ------------------------------------------------------------------ #
    def format_reward(self, plan_text: str, tool_outputs: List[str]) -> float:
        """Check that plan has ##key info and ##tool use, and each tool call is valid."""
        VALID_TOOLS = {
            "Global Sampling", "Video Retrieval", "Image Retrieval",
            "Time Stamp Retrieval", "Rough Browser", "Fine Browser",
            "Spatial Tool", "Grounding Tool",
        }
        has_key_info = "##key info:" in plan_text.lower()
        has_tool_use = "##tool use:" in plan_text.lower()

        tools_found = re.findall(r"<([^>]+)>", plan_text)
        valid_tools = all(t in VALID_TOOLS for t in tools_found) and len(tools_found) > 0

        if has_key_info and has_tool_use and valid_tools:
            return self.cfg.reward_format_ok
        return self.cfg.reward_format_bad

    # ------------------------------------------------------------------ #
    # R_col (binary, GPT-4o evaluator)
    # ------------------------------------------------------------------ #
    def collaboration_reward(self, trajectory: str, question: str, task_type: str) -> float:
        """
        Uses GPT-4o to evaluate trajectory quality.
        Returns 1.0 if coherent, 0.0 otherwise.
        Falls back to heuristic if no API key.
        """
        # Long plan penalty (> 5 tool calls per agent)
        tool_call_count = trajectory.count("Executing Tool:")
        num_agents = max(1, trajectory.count("Agent Name:"))
        avg_calls = tool_call_count / num_agents
        if avg_calls > self.cfg.max_tool_calls:
            return self.cfg.reward_col_bad

        if self._openai_key:
            return self._gpt4o_evaluate(trajectory, question, task_type)
        return self._heuristic_evaluate(trajectory)

    def _gpt4o_evaluate(self, trajectory: str, question: str, task_type: str) -> float:
        try:
            from openai import OpenAI
            from prompts import PromptTemplates

            client = OpenAI(api_key=self._openai_key)
            prompt = PromptTemplates.COLLABORATION_REWARD.format(
                question=question,
                task_type=task_type,
                trajectory=trajectory[:4000],  # truncate to avoid token limits
            )
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=5,
                temperature=0.0,
            )
            val = response.choices[0].message.content.strip()
            return self.cfg.reward_col_good if val == "1" else self.cfg.reward_col_bad
        except Exception as e:
            print(f"[RewardCalculator] GPT-4o error: {e}")
            return self._heuristic_evaluate(trajectory)

    def _heuristic_evaluate(self, trajectory: str) -> float:
        """Simple heuristic when no GPT-4o access."""
        has_tool_calls = "Executing Tool:" in trajectory
        has_answer = "Answer:" in trajectory
        has_plan = "initial plan" in trajectory.lower()
        if has_tool_calls and has_answer and has_plan:
            return self.cfg.reward_col_good
        return self.cfg.reward_col_bad

    # ------------------------------------------------------------------ #
    # Combined reward
    # ------------------------------------------------------------------ #
    def compute(
        self,
        predicted: Optional[str],
        ground_truth: str,
        plan_text: str,
        tool_outputs: List[str],
        trajectory: str,
        question: str,
        task_type: str,
    ) -> Dict[str, float]:
        r_res = self.result_reward(predicted, ground_truth)
        r_fmt = self.format_reward(plan_text, tool_outputs)
        r_col = self.collaboration_reward(trajectory, question, task_type)
        return {
            "R_res": r_res,
            "R_format": r_fmt,
            "R_col": r_col,
            "total": r_res + r_fmt + r_col,
        }
