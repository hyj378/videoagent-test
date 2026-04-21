"""
Multi-Agent Reinforcement Learning (MARL) via GRPO.

For each training step:
  1. Each agent generates K policy plans (rollouts)
  2. Execute full CPP pipeline for each rollout
  3. Compute R = R_res + R_format + R_col
  4. Compute advantage A_R(k) via group standardization  (Eq. 4)
  5. Update each agent with GRPO objective             (Eq. 5)
"""
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from config import AgentConfig, TrainingConfig, VideochatM1Config
from training.rewards import RewardCalculator

logger = logging.getLogger(__name__)


def compute_grpo_loss(
    log_probs: torch.Tensor,       # (K,) current policy log-probs
    old_log_probs: torch.Tensor,   # (K,) old policy log-probs
    advantages: torch.Tensor,      # (K,) standardised rewards
    ref_log_probs: torch.Tensor,   # (K,) reference policy log-probs
    beta: float = 1e-5,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    GRPO objective (Eq. 5):
        max  E[ (π_θ / π_old) * A - β * KL(π_θ || π_ref) ]
    """
    ratio = torch.exp(log_probs - old_log_probs)
    policy_loss = -(ratio * advantages).mean()
    kl_div = (log_probs - ref_log_probs).mean()
    return policy_loss + beta * kl_div


def standardize(rewards: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Compute group-relative advantage (Eq. 4)."""
    mean = rewards.mean()
    std = rewards.std() + eps
    return (rewards - mean) / std


class MARLTrainer:
    """
    Joint GRPO training for the full agent group.
    """

    def __init__(
        self,
        cfg: VideochatM1Config,
        reward_calculator: RewardCalculator,
    ) -> None:
        self.cfg = cfg
        self.train_cfg = cfg.training
        self.reward_calc = reward_calculator
        self._models: Dict[str, Any] = {}
        self._tokenizers: Dict[str, Any] = {}
        self._ref_models: Dict[str, Any] = {}

    # ------------------------------------------------------------------ #
    def _load_agents(self) -> None:
        """Load all agent LLMs into memory."""
        for agent_cfg in self.cfg.agents:
            if agent_cfg.model_name in self._models:
                continue
            logger.info("Loading %s from %s", agent_cfg.model_name, agent_cfg.model_path)
            dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16}
            dtype = dtype_map.get(agent_cfg.dtype, torch.bfloat16)
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                agent_cfg.model_path, trust_remote_code=True
            )
            model = AutoModelForCausalLM.from_pretrained(
                agent_cfg.model_path,
                torch_dtype=dtype,
                device_map=agent_cfg.device,
                trust_remote_code=True,
            )
            model.train()

            # Frozen reference model (same weights, no gradient)
            ref_model = AutoModelForCausalLM.from_pretrained(
                agent_cfg.model_path,
                torch_dtype=dtype,
                device_map=agent_cfg.device,
                trust_remote_code=True,
            )
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)

            self._models[agent_cfg.model_name] = model
            self._tokenizers[agent_cfg.model_name] = tokenizer
            self._ref_models[agent_cfg.model_name] = ref_model

    # ------------------------------------------------------------------ #
    def _get_log_probs(
        self,
        model: Any,
        tokenizer: Any,
        prompt: str,
        response: str,
        device: str,
    ) -> torch.Tensor:
        """Compute log-prob of response tokens under model."""
        full_text = prompt + response
        enc = tokenizer(full_text, return_tensors="pt").to(device)
        prompt_enc = tokenizer(prompt, return_tensors="pt")
        prompt_len = prompt_enc["input_ids"].shape[1]

        with torch.no_grad() if not model.training else torch.enable_grad():
            out = model(**enc)
            logits = out.logits[:, :-1]                    # (1, L-1, V)
            labels = enc["input_ids"][:, 1:]               # (1, L-1)

        # Only score the response tokens
        response_logits = logits[:, prompt_len - 1:]
        response_labels = labels[:, prompt_len - 1:]

        log_probs = F.log_softmax(response_logits, dim=-1)
        token_lp = log_probs.gather(2, response_labels.unsqueeze(-1)).squeeze(-1)
        return token_lp.sum()

    # ------------------------------------------------------------------ #
    def train_step(
        self,
        batch: List[Dict[str, Any]],
        pipeline_runner: Any,           # CPPPipeline instance
    ) -> Dict[str, float]:
        """
        One MARL training step.
        batch: list of {video_path, question, options, task_type, ground_truth}
        """
        self._load_agents()
        K = self.train_cfg.marl_rollouts
        optimizers = {
            name: torch.optim.AdamW(model.parameters(), lr=self.train_cfg.marl_lr)
            for name, model in self._models.items()
        }

        step_losses: Dict[str, float] = {n: 0.0 for n in self._models}

        for sample in batch:
            video_path = sample["video_path"]
            question = sample["question"]
            options = sample.get("options", "")
            task_type = sample.get("task_type", "mc")
            ground_truth = sample["ground_truth"]

            # ---- Generate K rollouts per agent ----------------------- #
            agent_rollouts: Dict[str, List[Dict]] = {n: [] for n in self._models}

            for k in range(K):
                result = pipeline_runner.run(
                    video_path=video_path,
                    question=question,
                    options=options,
                    task_type=task_type,
                    training=True,
                )
                for agent_name in self._models:
                    answer = result.agent_answers.get(agent_name)
                    mem = result.memory.get(agent_name) if result.memory else None
                    plan_text = mem.to_text() if mem else ""
                    rewards = self.reward_calc.compute(
                        predicted=answer,
                        ground_truth=ground_truth,
                        plan_text=plan_text,
                        tool_outputs=[],
                        trajectory=result.trajectory,
                        question=question,
                        task_type=task_type,
                    )
                    agent_rollouts[agent_name].append({
                        "plan_text": plan_text,
                        "answer": answer,
                        "reward": rewards["total"],
                    })

            # ---- GRPO update per agent ------------------------------- #
            for agent_name, rollouts in agent_rollouts.items():
                agent_cfg = next(c for c in self.cfg.agents if c.model_name == agent_name)
                model = self._models[agent_name]
                ref_model = self._ref_models[agent_name]
                tokenizer = self._tokenizers[agent_name]
                opt = optimizers[agent_name]

                rewards_tensor = torch.tensor(
                    [r["reward"] for r in rollouts], dtype=torch.float32
                )
                advantages = standardize(rewards_tensor)

                total_loss = torch.tensor(0.0, requires_grad=True)

                for k, (rollout, adv) in enumerate(zip(rollouts, advantages)):
                    prompt = f"Task: {task_type}\nQuestion: {question}\nOptions: {options}"
                    response = rollout["plan_text"]

                    lp = self._get_log_probs(model, tokenizer, prompt, response, agent_cfg.device)
                    with torch.no_grad():
                        old_lp = lp.detach()
                        ref_lp = self._get_log_probs(
                            ref_model, tokenizer, prompt, response, agent_cfg.device
                        )

                    loss = compute_grpo_loss(
                        log_probs=lp.unsqueeze(0),
                        old_log_probs=old_lp.unsqueeze(0),
                        advantages=adv.unsqueeze(0),
                        ref_log_probs=ref_lp.unsqueeze(0),
                        beta=self.train_cfg.kl_beta,
                    )
                    total_loss = total_loss + loss

                total_loss = total_loss / K
                opt.zero_grad()
                total_loss.backward()
                opt.step()
                step_losses[agent_name] += total_loss.item()

        return {n: v / len(batch) for n, v in step_losses.items()}

    # ------------------------------------------------------------------ #
    def train(
        self,
        train_data: List[Dict[str, Any]],
        pipeline_runner: Any,
    ) -> None:
        """Full MARL training loop."""
        cfg = self.train_cfg
        batch_size = cfg.marl_batch_size

        for step in range(cfg.marl_steps):
            # Sample a batch
            import random
            batch = random.sample(train_data, min(batch_size, len(train_data)))
            losses = self.train_step(batch, pipeline_runner)

            if step % cfg.logging_steps == 0:
                loss_str = " | ".join(f"{n}: {v:.4f}" for n, v in losses.items())
                logger.info("[MARL] Step %d | %s", step, loss_str)

        # Save checkpoints
        out_dir = Path(cfg.output_dir) / "marl"
        for name, model in self._models.items():
            save_path = out_dir / name
            save_path.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(save_path))
            self._tokenizers[name].save_pretrained(str(save_path))
            logger.info("MARL checkpoint saved: %s", save_path)
