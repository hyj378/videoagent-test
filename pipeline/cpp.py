"""
Collaborative Policy Planning (CPP) Pipeline — the core of VideoChat-M1.

Flow per query:
  1. Policy Generation  — each agent independently creates a plan
  2. (repeat up to max_turns)
       a. Policy Execution   — each agent runs its next tool
       b. Policy Communication — each agent sees peers' outputs
                                 and decides continue / add_tool
  3. Final Answer Generation — vote (MC) or summarize (open-ended)
"""
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from config import CPPConfig
from memory import MemoryBuffer, TurnRecord
from tools import ToolFactory
from tools.base import ToolOutput
from agents import AgentGroup
from prompts import PromptTemplates

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
@dataclass
class CPPResult:
    final_answer: str
    reason_summary: str
    agent_answers: Dict[str, Optional[str]] = field(default_factory=dict)
    agent_reasons: Dict[str, str] = field(default_factory=dict)
    memory: Optional[MemoryBuffer] = None
    trajectory: str = ""            # serialised for reward model


# ------------------------------------------------------------------ #
class CPPPipeline:
    """
    Orchestrates the full Collaborative Policy Planning pipeline.
    """

    TASK_TYPES = {
        "mc": "multiple-choice",
        "open": "open-ended",
        "grounding": "temporal-grounding",
    }

    def __init__(
        self,
        agent_group: AgentGroup,
        tool_factory: ToolFactory,
        cpp_cfg: CPPConfig,
    ) -> None:
        self.group = agent_group
        self.tools = tool_factory
        self.cfg = cpp_cfg

    # ------------------------------------------------------------------ #
    def run(
        self,
        video_path: str,
        question: str,
        options: str = "",
        task_type: str = "mc",
        training: bool = False,
    ) -> CPPResult:
        """
        Main entry point.
        Args:
            video_path  : path to the video file
            question    : the user query
            options     : answer choices string (empty for open-ended)
            task_type   : "mc" | "open" | "grounding"
            training    : if True, samples a random topology (agent dropout)
        """
        agents = self.group.agents
        names = self.group.names
        mem = MemoryBuffer(names)

        # Sample communication topology (agent dropout during training)
        if training and self.cfg.agent_dropout:
            self.group.sample_topology()

        # -------------------------------------------------------------- #
        # Phase 1: Policy Generation
        # -------------------------------------------------------------- #
        for agent in agents:
            plan, key_info = agent.generate_policy(
                task=task_type, question=question, options=options
            )
            mem.set_plan(agent.name, plan, key_info)
            logger.debug("[%s] Initial plan: %s | key_info: %s", agent.name, plan, key_info)

        # -------------------------------------------------------------- #
        # Phase 2 & 3: Interleaved Execution + Communication
        # -------------------------------------------------------------- #
        prev_tool_outputs: Dict[str, Optional[ToolOutput]] = {n: None for n in names}

        for turn in range(1, self.cfg.max_turns + 1):
            all_done = all(
                len(mem.get(n).get_remaining_plan()) == 0 for n in names
            )
            if all_done:
                break

            # ---- Execution ------------------------------------------- #
            for agent in agents:
                agent_mem = mem.get(agent.name)
                remaining = agent_mem.get_remaining_plan()
                if not remaining:
                    continue

                tool_name = remaining[0]
                key_info = agent_mem.key_info
                prev_out = prev_tool_outputs[agent.name]

                try:
                    tool_out = self.tools.run(
                        tool_name=tool_name,
                        video_path=video_path,
                        key_info=key_info,
                        question=question,
                        options=options,
                        prev_output=prev_out,
                    )
                except Exception as e:
                    logger.warning("[%s] Tool %s error: %s", agent.name, tool_name, e)
                    tool_out = ToolOutput(
                        tool_name=tool_name,
                        frame_indices=[],
                        frames=None,
                        text_output=f"Tool error: {e}",
                    )

                prev_tool_outputs[agent.name] = tool_out
                record = TurnRecord(
                    turn=turn,
                    tool_name=tool_name,
                    tool_output=tool_out.text_output,
                    comm_decision="pending",
                    intermediate_answer=tool_out.answer,
                )
                mem.record_turn(agent.name, record)
                logger.debug("[%s] Turn %d | Tool: %s | Answer: %s",
                             agent.name, turn, tool_name, tool_out.answer)

            # ---- Communication --------------------------------------- #
            for agent in agents:
                agent_mem = mem.get(agent.name)
                remaining = agent_mem.get_remaining_plan()
                if not remaining:
                    continue

                peer_names = self.group.get_peers(agent.name)
                other_mem_text = "\n\n".join(
                    mem.get(p).to_text() for p in peer_names if p != agent.name
                )

                decision, new_tool, new_key_info = agent.communicate(
                    question=question,
                    my_memory=agent_mem.to_text(),
                    other_memories=other_mem_text,
                    current_plan=agent_mem.current_plan,
                    executed_tools=agent_mem.get_executed_tools(),
                )

                # Update the turn record's comm_decision
                if agent_mem.turns:
                    agent_mem.turns[-1].comm_decision = decision

                if decision == "add_tool" and new_tool:
                    new_plan = list(agent_mem.current_plan)
                    executed = agent_mem.get_executed_tools()
                    next_idx = len(executed)
                    new_plan.insert(next_idx, new_tool)
                    mem.update_plan(
                        agent.name, new_plan, new_key_info or agent_mem.key_info
                    )
                    logger.debug("[%s] Modified plan → inserted %s", agent.name, new_tool)

            # Enforce max tool call penalty (> 5 calls → stop)
            for n in names:
                if mem.get(n).count_tool_calls() >= self.cfg.max_tool_calls:
                    mem.update_plan(n, [])  # clear remaining plan

        # -------------------------------------------------------------- #
        # Phase 4: Generate Final Answers
        # -------------------------------------------------------------- #
        for agent in agents:
            agent_mem = mem.get(agent.name)
            answer, reason = agent.generate_answer(
                question=question,
                options=options,
                task=task_type,
                agent_memory=agent_mem.to_text(),
            )
            mem.set_final(agent.name, answer, reason)
            logger.debug("[%s] Final answer: %s", agent.name, answer)

        # -------------------------------------------------------------- #
        # Phase 5: Aggregate
        # -------------------------------------------------------------- #
        all_answers = mem.get_all_final_answers()
        all_reasons = {n: mem.get(n).final_reason or "" for n in names}

        if task_type == "mc":
            final_answer = self.group.majority_vote(all_answers)
            reason_summary = self._build_summary(
                question, options, task_type, all_answers, all_reasons, final_answer, mem
            )
        else:
            summarizer = self.group.designate_summarizer()
            reason_summary = self._build_summary(
                question, options, task_type, all_answers, all_reasons, None, mem
            )
            final_answer = all_answers.get(summarizer.name) or "None"

        trajectory = self._serialize_trajectory(mem, question, task_type)

        return CPPResult(
            final_answer=final_answer,
            reason_summary=reason_summary,
            agent_answers=all_answers,
            agent_reasons=all_reasons,
            memory=mem,
            trajectory=trajectory,
        )

    # ------------------------------------------------------------------ #
    def _build_summary(
        self,
        question: str,
        options: str,
        task_type: str,
        answers: Dict[str, Optional[str]],
        reasons: Dict[str, str],
        consensus: Optional[str],
        mem: MemoryBuffer,
    ) -> str:
        names = list(answers.keys())
        if len(names) < 4:
            names += names * 4
        agents_info = [
            {"name": names[i], "reason": reasons.get(names[i], "")}
            for i in range(4)
        ]
        try:
            return PromptTemplates.format_reason_summary(agents_info)
        except Exception:
            return " | ".join(f"{n}: {a}" for n, a in answers.items())

    def _serialize_trajectory(self, mem: MemoryBuffer, question: str, task_type: str) -> str:
        lines = [f"Question: {question}", f"Task: {task_type}", ""]
        for name, text in mem.to_dict().items():
            lines.append(f"=== {name} ===")
            lines.append(text)
            lines.append("")
        return "\n".join(lines)
