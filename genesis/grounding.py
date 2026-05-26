from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from genesis.agent import GenesisAgent, Episode


@dataclass
class GroundingConfig:
    correction_learning_rate: float = 1e-3
    max_corrections_stored: int = 1000
    device: str = "cuda"


class GroundingInterface:
    def __init__(self, config: Optional[GroundingConfig] = None):
        self.config = config or GroundingConfig()
        self.device = torch.device(self.config.device if torch.cuda.is_available() else "cpu")
        self.corrections: List[Dict] = []
        self.anchor_truths: Dict[str, List[str]] = {}
        self.feedback_stats: Dict[str, int] = {"corrections_received": 0, "corrections_integrated": 0, "anchor_truths_checked": 0, "anchor_truths_violated": 0}

    def add_correction(self, input_text: str, predicted: str, correct: str, error_type: str = "unknown", correction_trace: Optional[str] = None):
        self.corrections.append({
            "input": input_text, "predicted": predicted, "correct": correct,
            "error_type": error_type, "trace": correction_trace, "timestamp": len(self.corrections),
        })
        if len(self.corrections) > self.config.max_corrections_stored:
            self.corrections = self.corrections[-self.config.max_corrections_stored:]
        self.feedback_stats["corrections_received"] += 1

    def add_anchor_truth(self, domain: str, truth: str):
        if domain not in self.anchor_truths:
            self.anchor_truths[domain] = []
        self.anchor_truths[domain].append(truth)

    def check_against_anchors(self, agent: GenesisAgent, output: str, domain: str) -> bool:
        self.feedback_stats["anchor_truths_checked"] += 1
        if domain not in self.anchor_truths:
            return True
        for truth in self.anchor_truths[domain]:
            if truth.lower() in output.lower():
                return True
        self.feedback_stats["anchor_truths_violated"] += 1
        return False

    def integrate_corrections(self, agent: GenesisAgent) -> Dict:
        if not self.corrections:
            return {"corrections_processed": 0, "corrections_integrated": 0}

        recent = self.corrections[-50:]
        integrated = 0

        for correction in recent:
            losses = []
            for _ in range(3):
                episode = agent.episodic_memory[-1] if agent.episodic_memory else None
                if episode:
                    loss = agent.train_on_divergence(episode)
                    losses.append(loss)
            integrated += 1

        self.feedback_stats["corrections_integrated"] += integrated

        return {
            "corrections_processed": len(recent),
            "corrections_integrated": integrated,
            "avg_loss": sum(losses) / len(losses) if integrated > 0 else 0.0,
        }

    def environment_feedback(self, prediction: str, ground_truth: str) -> Dict:
        pred_clean = prediction.strip().lower().replace(" ", "")
        truth_clean = ground_truth.strip().lower().replace(" ", "")
        correct = pred_clean == truth_clean or truth_clean in pred_clean

        return {"correct": correct, "prediction": prediction, "ground_truth": ground_truth, "match_score": 1.0 if correct else 0.0}

    def get_grounding_report(self) -> Dict:
        return {
            "corrections_received": self.feedback_stats["corrections_received"],
            "corrections_integrated": self.feedback_stats["corrections_integrated"],
            "correction_uptake_rate": self.feedback_stats["corrections_integrated"] / max(1, self.feedback_stats["corrections_received"]),
            "anchor_truths_checked": self.feedback_stats["anchor_truths_checked"],
            "anchor_truths_violated": self.feedback_stats["anchor_truths_violated"],
            "anchor_truths_total": sum(len(v) for v in self.anchor_truths.values()),
        }
