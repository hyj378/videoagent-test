"""
SFT Data Generation Pipeline (Appendix A.1, A.6 of the paper).

Uses GPT-4o + DeepSeek-R1 via CPP to annotate policy plans.
Filters: correct answer AND initial plan unchanged.

Usage:
    python scripts/generate_sft_data.py \
        --input_dir data/raw/ \
        --output_dir data/sft/ \
        --per_task 2000
"""
import argparse
import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import VideochatM1Config, AgentConfig, ToolConfig, CPPConfig
from agents import AgentGroup
from tools import ToolFactory
from pipeline import CPPPipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def build_annotation_pipeline(openai_key: str) -> CPPPipeline:
    """Build a CPP pipeline using GPT-4o and DeepSeek-R1 as annotators."""
    # For annotation we use strong proprietary models via API
    # Here we use stub configs; replace model_path with actual API wrappers
    agent_configs = [
        AgentConfig(model_name="GPT-4o", model_path="gpt-4o"),
        AgentConfig(model_name="DeepSeek-R1", model_path="deepseek-r1"),
    ]
    tool_cfg = ToolConfig()
    cpp_cfg = CPPConfig(num_agents=2, agent_dropout=False)

    group = AgentGroup(agent_configs, cpp_cfg)
    tools = ToolFactory(tool_cfg)
    return CPPPipeline(group, tools, cpp_cfg)


def generate_for_dataset(
    pipeline: CPPPipeline,
    input_path: str,
    output_path: str,
    per_task: int,
    task_type: str,
) -> int:
    samples = []
    with open(input_path) as f:
        for line in f:
            samples.append(json.loads(line.strip()))

    collected = 0
    out_f = open(output_path, "w")

    for sample in samples:
        if collected >= per_task:
            break

        video_path = sample["video_path"]
        question = sample["question"]
        options = sample.get("options", "")
        ground_truth = sample["ground_truth"]

        try:
            result = pipeline.run(
                video_path=video_path,
                question=question,
                options=options,
                task_type=task_type,
                training=False,
            )
        except Exception as e:
            logger.warning("Skip sample due to error: %s", e)
            continue

        # Filter criterion 1: correct answer
        from evaluation.eval import normalize_answer
        if normalize_answer(result.final_answer) != normalize_answer(ground_truth):
            continue

        # Filter criterion 2: no plan modification (check comm decisions)
        all_modified = False
        if result.memory:
            for name in result.memory._store:
                mem = result.memory.get(name)
                for turn in mem.turns:
                    if "add_tool" in turn.comm_decision:
                        all_modified = True
                        break
        if all_modified:
            continue

        # Save the initial plan as SFT target
        if result.memory:
            for name in result.memory._store:
                mem = result.memory.get(name)
                if mem.initial_plan:
                    plan_text = (
                        f"##key info: {mem.key_info}\n"
                        f"##tool use: {', '.join(f'<{t}>' for t in mem.initial_plan)}"
                    )
                    record = {
                        "task": task_type,
                        "question": question,
                        "options": options,
                        "plan": plan_text,
                        "answer": ground_truth,
                        "agent": name,
                    }
                    out_f.write(json.dumps(record) + "\n")
                    collected += 1
                    if collected >= per_task:
                        break

        logger.info("Collected %d / %d", collected, per_task)

    out_f.close()
    return collected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", default="data/raw/")
    parser.add_argument("--output_dir", default="data/sft/")
    parser.add_argument("--per_task", type=int, default=2000)
    parser.add_argument("--openai_api_key", default=os.environ.get("OPENAI_API_KEY", ""))
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    pipeline = build_annotation_pipeline(args.openai_api_key)

    task_files = {
        "mc": "mc_samples.jsonl",
        "open": "open_samples.jsonl",
        "grounding": "grounding_samples.jsonl",
    }

    for task_type, fname in task_files.items():
        input_path = os.path.join(args.input_dir, fname)
        output_path = os.path.join(args.output_dir, f"{task_type}_plans.jsonl")
        if not os.path.exists(input_path):
            logger.warning("Missing: %s", input_path)
            continue
        n = generate_for_dataset(pipeline, input_path, output_path, args.per_task, task_type)
        logger.info("Task %s: %d plans saved to %s", task_type, n, output_path)


if __name__ == "__main__":
    main()
