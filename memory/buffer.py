"""
Shared memory buffer for the CPP pipeline.
Stores each agent's plan history and intermediate results.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class TurnRecord:
    turn: int
    tool_name: str
    tool_output: str
    comm_decision: str          # "continue" | "add_tool:<name>"
    intermediate_answer: Optional[str] = None


@dataclass
class AgentMemory:
    agent_name: str
    initial_plan: List[str] = field(default_factory=list)   # ordered tool names
    current_plan: List[str] = field(default_factory=list)
    key_info: str = ""
    turns: List[TurnRecord] = field(default_factory=list)
    final_answer: Optional[str] = None
    final_reason: Optional[str] = None

    # ------------------------------------------------------------------ #
    def add_turn(self, record: TurnRecord) -> None:
        self.turns.append(record)

    def get_executed_tools(self) -> List[str]:
        return [t.tool_name for t in self.turns]

    def get_remaining_plan(self) -> List[str]:
        executed = self.get_executed_tools()
        return [p for p in self.current_plan if p not in executed]

    def to_text(self) -> str:
        lines = [
            f"Agent Name: {self.agent_name}",
            f"The initial plan is: {', '.join(f'<{t}>' for t in self.initial_plan)}",
            f"Key info: {self.key_info}",
        ]
        for rec in self.turns:
            lines.append(f"\nTurn {rec.turn}:")
            lines.append(f"Executing Tool: {rec.tool_name}")
            lines.append(f"Tool Output: {rec.tool_output}")
            if rec.intermediate_answer:
                lines.append(f"Answer: {rec.intermediate_answer}")
            lines.append(f"Communication Decision: {rec.comm_decision}")
        if self.final_answer:
            lines.append(f"\nAnswer: {self.final_answer}")
            lines.append(f"Summary: {self.final_reason}")
            lines.append("Plan Finished")
        return "\n".join(lines)

    def count_tool_calls(self) -> int:
        return len(self.turns)


class MemoryBuffer:
    """
    Shared buffer across all agents (key = agent_name).
    Also tracks group-level communication state.
    """

    def __init__(self, agent_names: List[str]) -> None:
        self._store: Dict[str, AgentMemory] = {
            name: AgentMemory(agent_name=name) for name in agent_names
        }

    # ------------------------------------------------------------------ #
    def get(self, agent_name: str) -> AgentMemory:
        return self._store[agent_name]

    def set_plan(
        self,
        agent_name: str,
        plan: List[str],
        key_info: str,
    ) -> None:
        mem = self._store[agent_name]
        mem.initial_plan = list(plan)
        mem.current_plan = list(plan)
        mem.key_info = key_info

    def update_plan(self, agent_name: str, new_plan: List[str], new_key_info: str = "") -> None:
        mem = self._store[agent_name]
        mem.current_plan = new_plan
        if new_key_info:
            mem.key_info = new_key_info

    def record_turn(self, agent_name: str, record: TurnRecord) -> None:
        self._store[agent_name].add_turn(record)

    def set_final(self, agent_name: str, answer: str, reason: str) -> None:
        mem = self._store[agent_name]
        mem.final_answer = answer
        mem.final_reason = reason

    # ------------------------------------------------------------------ #
    def get_all_memories_text(self, exclude: Optional[str] = None) -> str:
        parts = []
        for name, mem in self._store.items():
            if exclude and name == exclude:
                continue
            parts.append(mem.to_text())
        return "\n\n---\n\n".join(parts)

    def get_all_final_answers(self) -> Dict[str, Optional[str]]:
        return {name: mem.final_answer for name, mem in self._store.items()}

    def reset(self) -> None:
        for mem in self._store.values():
            mem.initial_plan = []
            mem.current_plan = []
            mem.key_info = ""
            mem.turns = []
            mem.final_answer = None
            mem.final_reason = None

    def to_dict(self) -> Dict[str, Any]:
        return {name: mem.to_text() for name, mem in self._store.items()}
