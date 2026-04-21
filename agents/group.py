"""
AgentGroup: manages multiple PolicyAgents with agent dropout.
"""
import random
from typing import Dict, List, Optional, Set, Tuple

from config import AgentConfig, CPPConfig
from .policy_agent import PolicyAgent


class AgentGroup:
    """
    Holds all policy agents and manages the communication topology
    (agent dropout during training).
    """

    def __init__(
        self,
        agent_configs: List[AgentConfig],
        cpp_cfg: CPPConfig,
    ) -> None:
        self.agents: List[PolicyAgent] = [PolicyAgent(cfg) for cfg in agent_configs]
        self.cfg = cpp_cfg
        self._topology: Optional[Dict[str, Set[str]]] = None  # who talks to whom

    # ------------------------------------------------------------------ #
    @property
    def names(self) -> List[str]:
        return [a.name for a in self.agents]

    def get_agent(self, name: str) -> PolicyAgent:
        for a in self.agents:
            if a.name == name:
                return a
        raise KeyError(f"Agent {name!r} not found")

    # ------------------------------------------------------------------ #
    # Agent Dropout
    # ------------------------------------------------------------------ #
    def sample_topology(self) -> Dict[str, Set[str]]:
        """
        Sample a random DAG from the fully connected agent graph.
        Each edge (i -> j) is kept with probability (1 - dropout_prob).
        """
        names = self.names
        topology: Dict[str, Set[str]] = {n: set() for n in names}
        if not self.cfg.agent_dropout:
            for i, n in enumerate(names):
                topology[n] = set(names[:i] + names[i + 1:])
            return topology

        for i, src in enumerate(names):
            for j, dst in enumerate(names):
                if i != j and random.random() > self.cfg.dropout_prob:
                    topology[src].add(dst)
        self._topology = topology
        return topology

    def get_peers(self, agent_name: str) -> List[str]:
        """Return the list of agents that send info to this agent."""
        if self._topology is None:
            return [n for n in self.names if n != agent_name]
        return list(self._topology.get(agent_name, set()))

    # ------------------------------------------------------------------ #
    # Voting
    # ------------------------------------------------------------------ #
    def majority_vote(self, answers: Dict[str, Optional[str]]) -> str:
        """
        Simple majority vote over agent answers.
        Falls back to first non-None answer on tie.
        """
        from collections import Counter
        valid = [a for a in answers.values() if a]
        if not valid:
            return "None"
        counts = Counter(valid)
        return counts.most_common(1)[0][0]

    def designate_summarizer(self) -> PolicyAgent:
        """
        Return the best-performing agent (Qwen3-8B by default).
        Falls back to first agent if not found.
        """
        preferred = ["Qwen3-8B", "qwen3-8b"]
        for name in preferred:
            try:
                return self.get_agent(name)
            except KeyError:
                continue
        return self.agents[0]
