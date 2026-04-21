"""
SFT (Supervised Fine-Tuning) for each policy agent.

Data format (JSONL):
  {
    "task": "mc",
    "question": "...",
    "options": "A: ... B: ...",
    "plan": "##key info: ...\n##tool use: <...>, <...>",
    "answer": "A"
  }

Filtering criteria (from paper):
  1. Plan yields correct answer
  2. Initial plan executed without modification
"""
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import AgentConfig, TrainingConfig

logger = logging.getLogger(__name__)


class PolicySFTDataset:
    """Simple dataset wrapper for policy SFT."""

    def __init__(self, data: List[Dict[str, Any]], tokenizer: Any, max_length: int = 1024) -> None:
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.data[idx]
        # Format as conversation: user asks, assistant replies with plan
        user_msg = f"Task: {item['task']}\nQuestion: {item['question']}\nOptions: {item.get('options', '')}"
        assistant_msg = item["plan"]

        messages = [
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": assistant_msg},
        ]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        enc = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        labels = enc["input_ids"].clone()
        # Mask user tokens: only supervise on assistant output
        # Find the assistant turn start (simple heuristic)
        assistant_enc = self.tokenizer(assistant_msg, return_tensors="pt")["input_ids"]
        labels[:, : -assistant_enc.shape[1]] = -100

        return {
            "input_ids": enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "labels": labels.squeeze(),
        }


class SFTTrainer:
    """
    Fine-tunes each agent on policy plans using cross-entropy loss.
    """

    def __init__(
        self,
        agent_cfg: AgentConfig,
        train_cfg: TrainingConfig,
        data_path: str,
    ) -> None:
        self.agent_cfg = agent_cfg
        self.cfg = train_cfg
        self.data_path = data_path

    def load_data(self) -> List[Dict[str, Any]]:
        data = []
        with open(self.data_path, "r") as f:
            for line in f:
                item = json.loads(line.strip())
                data.append(item)
        logger.info("Loaded %d SFT examples from %s", len(data), self.data_path)
        return data

    def train(self) -> None:
        import torch
        from torch.utils.data import DataLoader
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from torch.optim import AdamW

        logger.info("Starting SFT for %s", self.agent_cfg.model_name)

        # Load model
        dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
        dtype = dtype_map.get(self.agent_cfg.dtype, torch.bfloat16)

        tokenizer = AutoTokenizer.from_pretrained(
            self.agent_cfg.model_path, trust_remote_code=True
        )
        model = AutoModelForCausalLM.from_pretrained(
            self.agent_cfg.model_path,
            torch_dtype=dtype,
            device_map=self.agent_cfg.device,
            trust_remote_code=True,
        )

        # LoRA (optional)
        if self.cfg.use_lora:
            from peft import LoraConfig, get_peft_model
            lora_cfg = LoraConfig(
                r=self.cfg.lora_r,
                lora_alpha=self.cfg.lora_alpha,
                lora_dropout=self.cfg.lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, lora_cfg)
            logger.info("LoRA enabled: r=%d, alpha=%d", self.cfg.lora_r, self.cfg.lora_alpha)

        data = self.load_data()
        dataset = PolicySFTDataset(data, tokenizer, self.cfg.max_prompt_length)
        loader = DataLoader(
            dataset,
            batch_size=self.cfg.sft_batch_size,
            shuffle=True,
            num_workers=2,
        )

        optimizer = AdamW(model.parameters(), lr=self.cfg.sft_lr)
        model.train()

        for epoch in range(self.cfg.sft_epochs):
            total_loss = 0.0
            for step, batch in enumerate(loader):
                batch = {k: v.to(self.agent_cfg.device) for k, v in batch.items()}
                outputs = model(**batch)
                loss = outputs.loss / self.cfg.grad_accumulation
                loss.backward()

                if (step + 1) % self.cfg.grad_accumulation == 0:
                    optimizer.step()
                    optimizer.zero_grad()

                total_loss += loss.item() * self.cfg.grad_accumulation
                if step % self.cfg.logging_steps == 0:
                    logger.info(
                        "[SFT %s] Epoch %d Step %d | Loss: %.4f",
                        self.agent_cfg.model_name, epoch, step, loss.item()
                    )

            logger.info(
                "[SFT %s] Epoch %d complete | Avg Loss: %.4f",
                self.agent_cfg.model_name, epoch, total_loss / len(loader)
            )

        # Save
        out_dir = Path(self.cfg.output_dir) / "sft" / self.agent_cfg.model_name
        out_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(out_dir))
        tokenizer.save_pretrained(str(out_dir))
        logger.info("SFT checkpoint saved to %s", out_dir)
