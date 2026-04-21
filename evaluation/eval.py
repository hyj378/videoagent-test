"""
Evaluation on 8 benchmarks.
"""
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm

logger = logging.getLogger(__name__)


def normalize_answer(answer: str) -> str:
    return answer.strip().upper().split()[0] if answer else ""


def compute_miou(pred_str: str, gt_str: str) -> float:
    """Parse [start - end] timestamps and compute IoU."""
    import re
    def parse(s: str) -> Optional[Tuple[float, float]]:
        m = re.search(r"\[?\s*(\d+\.?\d*)\s*[s\-–]+\s*(\d+\.?\d*)\s*s?\]?", s)
        if m:
            return float(m.group(1)), float(m.group(2))
        return None

    pred = parse(pred_str)
    gt = parse(gt_str)
    if pred is None or gt is None:
        return 0.0
    p_start, p_end = pred
    g_start, g_end = gt
    inter = max(0.0, min(p_end, g_end) - max(p_start, g_start))
    union = max(p_end, g_end) - min(p_start, g_start)
    return inter / union if union > 0 else 0.0


class Evaluator:
    """
    Runs a CPPPipeline on a benchmark dataset and computes metrics.
    """

    def __init__(self, pipeline: Any) -> None:
        self.pipeline = pipeline

    def evaluate_file(
        self,
        data_path: str,
        benchmark: str,
        output_path: Optional[str] = None,
    ) -> Dict[str, float]:
        """
        data_path: JSONL with fields:
          {video_path, question, options, ground_truth, task_type}
        """
        samples = []
        with open(data_path, "r") as f:
            for line in f:
                samples.append(json.loads(line.strip()))

        return self.evaluate(samples, benchmark, output_path)

    def evaluate(
        self,
        samples: List[Dict[str, Any]],
        benchmark: str,
        output_path: Optional[str] = None,
    ) -> Dict[str, float]:
        results = []
        correct = 0
        total = 0

        for sample in tqdm(samples, desc=f"Evaluating {benchmark}"):
            video_path = sample["video_path"]
            question = sample["question"]
            options = sample.get("options", "")
            ground_truth = sample["ground_truth"]
            task_type = sample.get("task_type", "mc")

            try:
                result = self.pipeline.run(
                    video_path=video_path,
                    question=question,
                    options=options,
                    task_type=task_type,
                    training=False,
                )
                predicted = result.final_answer
            except Exception as e:
                logger.warning("Error on sample: %s", e)
                predicted = "None"

            if task_type == "grounding":
                score = compute_miou(predicted or "", ground_truth)
                is_correct = score >= 0.5
            else:
                pred_norm = normalize_answer(predicted or "")
                gt_norm = normalize_answer(ground_truth)
                is_correct = pred_norm == gt_norm
                score = 1.0 if is_correct else 0.0

            if is_correct:
                correct += 1
            total += 1

            results.append({
                "question": question,
                "ground_truth": ground_truth,
                "predicted": predicted,
                "correct": is_correct,
                "score": score,
            })

        accuracy = correct / total if total > 0 else 0.0
        metrics = {"accuracy": accuracy * 100, "correct": correct, "total": total}

        logger.info("[%s] Accuracy: %.1f%% (%d/%d)", benchmark, accuracy * 100, correct, total)

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                json.dump({"metrics": metrics, "results": results}, f, indent=2)

        return metrics
