"""
PolicyAgent: wraps a language model and handles
  - policy generation
  - policy communication (decide continue vs. add_tool)
  - final answer generation
"""
import re
from typing import Any, Dict, List, Optional, Tuple

from config import AgentConfig
from prompts import PromptTemplates


class LLMBackend:
    """
    Text-only LLM backend (for policy planning).
    Supports local HuggingFace models.
    """

    def __init__(self, cfg: AgentConfig) -> None:
        self.cfg = cfg
        self._model = None
        self._tokenizer = None

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            dtype_map = {
                "bfloat16": torch.bfloat16,
                "float16": torch.float16,
                "float32": torch.float32,
            }
            torch_dtype = dtype_map.get(self.cfg.dtype, torch.bfloat16)

            self._tokenizer = AutoTokenizer.from_pretrained(
                self.cfg.model_path, trust_remote_code=True
            )
            self._model = AutoModelForCausalLM.from_pretrained(
                self.cfg.model_path,
                torch_dtype=torch_dtype,
                device_map=self.cfg.device,
                trust_remote_code=True,
            )
        except Exception as e:
            print(f"[LLMBackend:{self.cfg.model_name}] Load failed: {e}")
            print(f"[LLMBackend:{self.cfg.model_name}] Using stub responses.")

    def generate(self, prompt: str, temperature: Optional[float] = None) -> str:
        self._load()
        temp = temperature if temperature is not None else self.cfg.temperature

        if self._model is None:
            return self._stub_response(prompt)

        try:
            import torch
            messages = [{"role": "user", "content": prompt}]
            text = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self._tokenizer(text, return_tensors="pt").to(self.cfg.device)
            with torch.no_grad():
                output_ids = self._model.generate(
                    **inputs,
                    max_new_tokens=self.cfg.max_new_tokens,
                    temperature=temp if temp > 0 else None,
                    do_sample=temp > 0,
                )
            generated = output_ids[:, inputs["input_ids"].shape[1]:]
            return self._tokenizer.decode(generated[0], skip_special_tokens=True)
        except Exception as e:
            return f"##key info: query content.\n##tool use: <Video Retrieval>, <Rough Browser>"

    @staticmethod
    def _stub_response(prompt: str) -> str:
        """Deterministic stub for development without GPU."""
        if "##tool call" in prompt.lower() or "DECISION PROTOCOL" in prompt:
            return "##tool call: continue()"
        if "##Answer" in prompt or "synthesizing a final answer" in prompt:
            return "##Answer: A\n##Reason: Based on the video content, option A is correct."
        return "##key info: the relevant content.\n##tool use: <Video Retrieval>, <Rough Browser>"


# ------------------------------------------------------------------ #

class PolicyAgent:
    """
    Single policy agent in the VideoChat-M1 framework.
    """

    def __init__(self, cfg: AgentConfig) -> None:
        self.cfg = cfg
        self.name = cfg.model_name
        self._llm = LLMBackend(cfg)

    # ------------------------------------------------------------------ #
    # Phase 1: Policy Generation
    # ------------------------------------------------------------------ #
    def generate_policy(
        self, task: str, question: str, options: str = ""
    ) -> Tuple[List[str], str]:
        """
        Returns (plan: List[tool_name], key_info: str).
        """
        prompt = PromptTemplates.format_policy_generation(task, question, options)
        response = self._llm.generate(prompt)
        return self._parse_policy(response)

    # ------------------------------------------------------------------ #
    # Phase 3: Policy Communication
    # ------------------------------------------------------------------ #
    def communicate(
        self,
        question: str,
        my_memory: str,
        other_memories: str,
        current_plan: List[str],
        executed_tools: List[str],
    ) -> Tuple[str, Optional[str], Optional[str]]:
        """
        Returns (decision, new_tool_name, new_key_info).
        decision is "continue" or "add_tool".
        """
        remaining = [t for t in current_plan if t not in executed_tools]
        next_tool = remaining[0] if remaining else "None"
        plan_str = " -> ".join(f"<{t}>" for t in remaining)

        prompt = PromptTemplates.format_policy_communication(
            question=question,
            memory=my_memory,
            other_agents_output=other_memories,
            plan=plan_str,
            next_tool=next_tool,
        )
        response = self._llm.generate(prompt)
        return self._parse_communication(response)

    # ------------------------------------------------------------------ #
    # Final Answer Generation
    # ------------------------------------------------------------------ #
    def generate_answer(
        self,
        question: str,
        options: str,
        task: str,
        agent_memory: str,
    ) -> Tuple[str, str]:
        """Returns (answer, reason)."""
        prompt = PromptTemplates.format_answer_question(
            question=question,
            option=options,
            task=task,
            agent_memory=agent_memory,
        )
        response = self._llm.generate(prompt, temperature=0.0)
        return self._parse_answer(response)

    # ------------------------------------------------------------------ #
    # Parsers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _parse_policy(text: str) -> Tuple[List[str], str]:
        """Parse ##key info and ##tool use from policy generation output."""
        key_info = ""
        tools: List[str] = []

        for line in text.splitlines():
            line = line.strip()
            if line.startswith("##key info:"):
                key_info = line.split("##key info:", 1)[1].strip()
            elif line.startswith("##tool use:"):
                tool_str = line.split("##tool use:", 1)[1].strip()
                # Extract <ToolName> patterns
                tools = re.findall(r"<([^>]+)>", tool_str)

        if not tools:
            tools = ["Video Retrieval", "Rough Browser"]
        if not key_info:
            key_info = "relevant content"
        return tools, key_info

    @staticmethod
    def _parse_communication(text: str) -> Tuple[str, Optional[str], Optional[str]]:
        """Parse ##tool call from communication output."""
        decision = "continue"
        new_tool = None
        new_key_info = None

        for line in text.splitlines():
            line = line.strip()
            if line.startswith("##tool call:"):
                val = line.split("##tool call:", 1)[1].strip()
                if val.startswith("continue"):
                    decision = "continue"
                elif "add_tool" in val or "add tool" in val:
                    decision = "add_tool"
                    match = re.search(r"<([^>]+)>", val)
                    if match:
                        new_tool = match.group(1)
            elif line.startswith("##key info:"):
                new_key_info = line.split("##key info:", 1)[1].strip()

        return decision, new_tool, new_key_info

    @staticmethod
    def _parse_answer(text: str) -> Tuple[str, str]:
        """Parse ##Answer and ##Reason."""
        answer = ""
        reason = ""
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("##Answer:"):
                answer = line.split("##Answer:", 1)[1].strip()
            elif line.startswith("##Reason:"):
                reason = line.split("##Reason:", 1)[1].strip()
        return answer or "None", reason or text
