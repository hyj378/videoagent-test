"""
VideoChat-M1 — main entry point.

Modes:
  inference   : run CPP pipeline on a single video + question
  sft         : supervised fine-tuning of policy agents
  marl        : multi-agent RL training (GRPO)
  eval        : benchmark evaluation

Examples:
  # Inference (no GPU needed with stub models)
  python main.py inference \
      --video path/to/video.mp4 \
      --question "What happens at the end?" \
      --options "A: ... B: ... C: ..." \
      --task mc

  # SFT (one agent at a time)
  python main.py sft \
      --agent Qwen3-8B \
      --data data/sft/mc_plans.jsonl

  # MARL
  python main.py marl \
      --data data/sft/all_plans.jsonl

  # Evaluation
  python main.py eval \
      --benchmark longvideobench \
      --data data/eval/longvideobench.jsonl \
      --output outputs/results/longvideobench.json
"""
import argparse
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("videochat_m1")


# ------------------------------------------------------------------ #
def build_pipeline(cfg):
    from agents import AgentGroup
    from tools import ToolFactory
    from pipeline import CPPPipeline

    group = AgentGroup(cfg.agents, cfg.cpp)
    tools = ToolFactory(cfg.tools)
    return CPPPipeline(group, tools, cfg.cpp)


# ------------------------------------------------------------------ #
def cmd_inference(args) -> None:
    from config import VideochatM1Config
    cfg = VideochatM1Config()
    pipeline = build_pipeline(cfg)

    result = pipeline.run(
        video_path=args.video,
        question=args.question,
        options=args.options or "",
        task_type=args.task,
        training=False,
    )
    print("\n" + "=" * 60)
    print(f"Final Answer : {result.final_answer}")
    print(f"Reason       : {result.reason_summary}")
    print("\nPer-agent answers:")
    for name, ans in result.agent_answers.items():
        print(f"  {name}: {ans}")
    print("=" * 60)


def cmd_sft(args) -> None:
    from config import VideochatM1Config
    from training import SFTTrainer

    cfg = VideochatM1Config()
    agent_cfg = next((a for a in cfg.agents if a.model_name == args.agent), None)
    if agent_cfg is None:
        logger.error("Agent %r not found. Available: %s", args.agent, [a.model_name for a in cfg.agents])
        sys.exit(1)

    trainer = SFTTrainer(agent_cfg, cfg.training, data_path=args.data)
    trainer.train()


def cmd_marl(args) -> None:
    import json
    from config import VideochatM1Config
    from training import RewardCalculator, MARLTrainer

    cfg = VideochatM1Config()
    pipeline = build_pipeline(cfg)
    reward_calc = RewardCalculator(cfg.training, cfg.openai_api_key)
    trainer = MARLTrainer(cfg, reward_calc)

    with open(args.data) as f:
        train_data = [json.loads(l) for l in f]

    trainer.train(train_data, pipeline)


def cmd_eval(args) -> None:
    from config import VideochatM1Config
    from evaluation import Evaluator

    cfg = VideochatM1Config()
    pipeline = build_pipeline(cfg)
    evaluator = Evaluator(pipeline)
    metrics = evaluator.evaluate_file(
        data_path=args.data,
        benchmark=args.benchmark,
        output_path=args.output,
    )
    print(f"\n[{args.benchmark}] Accuracy: {metrics['accuracy']:.1f}%")


# ------------------------------------------------------------------ #
def main() -> None:
    parser = argparse.ArgumentParser(description="VideoChat-M1")
    sub = parser.add_subparsers(dest="cmd")

    # ---- inference -------------------------------------------------- #
    p_inf = sub.add_parser("inference")
    p_inf.add_argument("--video", required=True)
    p_inf.add_argument("--question", required=True)
    p_inf.add_argument("--options", default="")
    p_inf.add_argument("--task", default="mc", choices=["mc", "open", "grounding"])

    # ---- sft --------------------------------------------------------- #
    p_sft = sub.add_parser("sft")
    p_sft.add_argument("--agent", required=True, help="Agent model name e.g. Qwen3-8B")
    p_sft.add_argument("--data", required=True, help="Path to JSONL SFT data")

    # ---- marl -------------------------------------------------------- #
    p_marl = sub.add_parser("marl")
    p_marl.add_argument("--data", required=True, help="Path to JSONL training data")

    # ---- eval -------------------------------------------------------- #
    p_eval = sub.add_parser("eval")
    p_eval.add_argument("--benchmark", required=True)
    p_eval.add_argument("--data", required=True)
    p_eval.add_argument("--output", default=None)

    args = parser.parse_args()
    if args.cmd == "inference":
        cmd_inference(args)
    elif args.cmd == "sft":
        cmd_sft(args)
    elif args.cmd == "marl":
        cmd_marl(args)
    elif args.cmd == "eval":
        cmd_eval(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
