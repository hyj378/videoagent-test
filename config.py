from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class AgentConfig:
    model_name: str
    model_path: str
    device: str = "cuda"
    max_new_tokens: int = 1024
    temperature: float = 1.0          # 1.0 during training, 0.0 during eval
    use_flash_attention: bool = True
    dtype: str = "bfloat16"


@dataclass
class ToolConfig:
    clip_model: str = "ViT-B/16"
    clip_model_path: Optional[str] = None
    asp_clip_path: Optional[str] = None
    rough_browser_model: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    fine_browser_model: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    spatial_tool_model: str = "OpenGVLab/InternVL3-8B"
    grounding_tool_model: str = "nvidia/Eagle2.5-8B"
    rough_browser_frames: int = 16
    fine_browser_frames: int = 32
    spatial_tool_frames: int = 16
    video_fps_for_retrieval: float = 2.0
    num_video_clips: int = 6


@dataclass
class CPPConfig:
    num_agents: int = 4
    max_turns: int = 5
    max_tool_calls: int = 5
    agent_dropout: bool = True
    dropout_prob: float = 0.3


@dataclass
class TrainingConfig:
    # SFT
    sft_lr: float = 1e-6
    sft_batch_size: int = 32
    sft_epochs: int = 1
    sft_data_per_task: int = 2000

    # MARL
    marl_lr: float = 1e-7
    marl_batch_size: int = 8
    marl_steps: int = 200
    marl_rollouts: int = 4           # K rollouts per agent
    kl_beta: float = 1e-5
    grad_accumulation: int = 2
    max_prompt_length: int = 1024
    max_gen_length: int = 1024

    # Reward
    reward_correct: float = 1.0
    reward_incorrect: float = -1.0
    reward_format_ok: float = 0.5
    reward_format_bad: float = -0.5
    reward_col_good: float = 1.0
    reward_col_bad: float = 0.0
    long_plan_penalty: float = -2.0  # > 5 tool calls

    # LoRA (optional)
    use_lora: bool = False
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05

    output_dir: str = "outputs/"
    logging_steps: int = 10


@dataclass
class EvalConfig:
    benchmarks: List[str] = field(default_factory=lambda: [
        "longvideobench", "video_mme", "mlvu",
        "video_holmes", "video_mmmu", "mmr_v",
        "vsibench", "charades_sta"
    ])
    temperature: float = 0.0
    batch_size: int = 1


@dataclass
class VideochatM1Config:
    agents: List[AgentConfig] = field(default_factory=lambda: [
        AgentConfig(
            model_name="Qwen3-8B",
            model_path="Qwen/Qwen3-8B",
        ),
        AgentConfig(
            model_name="Qwen3-4B",
            model_path="Qwen/Qwen3-4B",
        ),
        AgentConfig(
            model_name="Qwen2.5-7B",
            model_path="Qwen/Qwen2.5-7B-Instruct",
        ),
        AgentConfig(
            model_name="Qwen2.5-3B",
            model_path="Qwen/Qwen2.5-3B-Instruct",
        ),
    ])
    tools: ToolConfig = field(default_factory=ToolConfig)
    cpp: CPPConfig = field(default_factory=CPPConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)

    reward_model: str = "gpt-4o"     # external evaluator for R_col
    openai_api_key: Optional[str] = None
    seed: int = 42
