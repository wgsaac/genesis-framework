from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from genesis.agent import GenesisAgent, Episode


@dataclass
class MentorStudentConfig:
    max_iterations: int = 3
    divergence_threshold: float = 0.3
    success_threshold: float = 0.8
    use_targeted_correction: bool = True
    divergence_weight: float = 0.5
    device: str = "cuda"


class DivergenceModel(nn.Module):
    def __init__(self, hidden_size: int, num_layers: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.layer_scorers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size * 2, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, 1),
                nn.Sigmoid(),
            )
            for _ in range(num_layers)
        ])
        self.aggregator = nn.Sequential(
            nn.Linear(num_layers, num_layers // 2),
            nn.ReLU(),
            nn.Linear(num_layers // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, mentor_hs: List[torch.Tensor], student_hs: List[torch.Tensor]) -> Tuple[torch.Tensor, List[float]]:
        layer_scores = []
        for i, (mh, sh) in enumerate(zip(mentor_hs, student_hs)):
            if i >= self.num_layers:
                break
            mh_mean = mh.mean(dim=1)
            sh_mean = sh.mean(dim=1)
            combined = torch.cat([mh_mean, sh_mean], dim=-1)
            score = self.layer_scorers[i](combined)
            layer_scores.append(score.mean().item())

        scores_tensor = torch.stack([torch.tensor(s) for s in layer_scores]).unsqueeze(0)
        overall = self.aggregator(scores_tensor)
        return overall.squeeze(), layer_scores


class MentorStudentLoop:
    def __init__(self, config: Optional[MentorStudentConfig] = None):
        self.config = config or MentorStudentConfig()
        self.device = torch.device(self.config.device if torch.cuda.is_available() else "cpu")
        self.iteration_history: List[Dict] = []
        self.total_sessions = 0
        self.successful_sessions = 0

    def run(
        self,
        mentor: GenesisAgent,
        student: GenesisAgent,
        problems: List[Dict],
        divergence_model: Optional[DivergenceModel] = None,
    ) -> Dict:
        self.total_sessions += 1
        results = {
            "problems_solved": 0,
            "total_problems": len(problems),
            "iterations": [],
            "student_accuracy_before": student.get_accuracy(),
            "student_accuracy_after": 0.0,
        }

        for prob in problems:
            iteration_result = self._train_on_problem(mentor, student, prob, divergence_model)
            results["iterations"].append(iteration_result)
            if iteration_result.get("final_success", False):
                results["problems_solved"] += 1

        results["student_accuracy_after"] = student.get_accuracy()
        if results["student_accuracy_after"] > results["student_accuracy_before"]:
            self.successful_sessions += 1

        self.iteration_history.append(results)
        return results

    def _train_on_problem(
        self,
        mentor: GenesisAgent,
        student: GenesisAgent,
        problem: Dict,
        divergence_model: Optional[DivergenceModel] = None,
    ) -> Dict:
        input_ids = problem["input_ids"].to(self.device)
        target_ids = problem["target_ids"].to(self.device)

        mentor_hs = mentor.get_hidden_states(input_ids)

        episode = student.solve(problem, mentor_hidden_states=mentor_hs)
        iteration_result = {"iterations": 1, "final_success": episode.success, "final_loss": episode.loss}

        if episode.success:
            return iteration_result

        for iteration in range(self.config.max_iterations):
            student.train_on_divergence(episode)

            new_episode = student.solve(problem, mentor_hidden_states=mentor_hs)
            iteration_result["iterations"] = iteration + 2
            iteration_result["final_success"] = new_episode.success
            iteration_result["final_loss"] = new_episode.loss

            if new_episode.success:
                break

        return iteration_result

    def eval_mentor_student(
        self,
        mentor: GenesisAgent,
        student: GenesisAgent,
        problems: List[Dict],
    ) -> Dict:
        mentor_correct = 0
        student_correct = 0
        student_correct_after = 0

        for prob in problems:
            mentor_ep = mentor.solve(prob)
            student_ep = student.solve(prob)
            if mentor_ep.success:
                mentor_correct += 1
            if student_ep.success:
                student_correct += 1

            if not student_ep.success:
                for _ in range(self.config.max_iterations):
                    student.train_on_divergence(student_ep)
                    new_ep = student.solve(prob)
                    if new_ep.success:
                        student_correct_after += 1
                        break

        n = len(problems)
        return {
            "mentor_accuracy": mentor_correct / n if n > 0 else 0,
            "student_accuracy_before": student_correct / n if n > 0 else 0,
            "student_accuracy_after": (student_correct + student_correct_after) / n if n > 0 else 0,
            "improvement_delta": student_correct_after / n if n > 0 else 0,
        }

    def get_statistics(self) -> Dict:
        if not self.iteration_history:
            return {}
        avg_delta = sum(
            h.get("student_accuracy_after", 0) - h.get("student_accuracy_before", 0)
            for h in self.iteration_history
        ) / len(self.iteration_history)
        return {
            "total_sessions": self.total_sessions,
            "successful_sessions": self.successful_sessions,
            "success_rate": self.successful_sessions / max(1, self.total_sessions),
            "avg_accuracy_delta": avg_delta,
            "avg_problems_per_session": sum(len(h.get("iterations", [])) for h in self.iteration_history) / max(1, len(self.iteration_history)),
        }
