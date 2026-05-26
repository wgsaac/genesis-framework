from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from genesis.agent import GenesisAgent
from genesis.mentor_student import DivergenceModel


@dataclass
class ContradictionConfig:
    hidden_size: int = 512
    threshold: float = 0.3
    device: str = "cuda"


class ContradictionDetector(nn.Module):
    def __init__(self, config: ContradictionConfig):
        super().__init__()
        self.config = config
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")

        self.encoder = nn.Sequential(
            nn.Linear(config.hidden_size * 2, config.hidden_size),
            nn.ReLU(),
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.ReLU(),
        )
        self.classifier = nn.Linear(config.hidden_size // 2, 1)

        self.training_data: List[Tuple[torch.Tensor, torch.Tensor, float]] = []
        self.to(self.device)

    def forward(self, h1: torch.Tensor, h2: torch.Tensor) -> torch.Tensor:
        h1_pooled = h1.mean(dim=1)
        h2_pooled = h2.mean(dim=1)
        combined = torch.cat([h1_pooled, h2_pooled], dim=-1)
        features = self.encoder(combined)
        score = torch.sigmoid(self.classifier(features))
        return score

    def detect(self, agent_a: GenesisAgent, agent_b: GenesisAgent, input_ids: torch.Tensor) -> Tuple[float, bool]:
        self.eval()
        with torch.no_grad():
            h_a = agent_a.get_hidden_states(input_ids.to(self.device))
            h_b = agent_b.get_hidden_states(input_ids.to(self.device))

            scores = []
            for ha, hb in zip(h_a, h_b):
                ha = ha.to(self.device)
                hb = hb.to(self.device)
                score = self(ha, hb)
                scores.append(score.mean().item())

            avg_score = sum(scores) / len(scores) if scores else 0.0
            is_contradiction = avg_score > self.config.threshold
            return avg_score, is_contradiction

    def collect_training_sample(
        self,
        agent_a: GenesisAgent,
        agent_b: GenesisAgent,
        same_problem: torch.Tensor,
        contradictory: bool,
    ):
        h_a = agent_a.get_hidden_states(same_problem.to(self.device))
        h_b = agent_b.get_hidden_states(same_problem.to(self.device))

        for ha, hb in zip(h_a, h_b):
            label = 1.0 if contradictory else 0.0
            self.training_data.append((ha.cpu(), hb.cpu(), label))

        if len(self.training_data) > 5000:
            self.training_data = self.training_data[-5000:]

    def train_detector(self, epochs: int = 5, batch_size: int = 32) -> float:
        if len(self.training_data) < batch_size:
            return 0.0

        self.train()
        optimizer = torch.optim.AdamW(self.parameters(), lr=1e-4)

        total_loss = 0.0
        n_batches = 0

        for epoch in range(epochs):
            indices = torch.randperm(len(self.training_data))
            for start in range(0, len(self.training_data), batch_size):
                batch_indices = indices[start:start + batch_size]
                batch = [self.training_data[i] for i in batch_indices]

                h_a_batch = torch.stack([b[0] for b in batch]).to(self.device)
                h_b_batch = torch.stack([b[1] for b in batch]).to(self.device)
                h_a_batch = h_a_batch.mean(dim=1)
                h_b_batch = h_b_batch.mean(dim=1)
                labels = torch.tensor([b[2] for b in batch], dtype=torch.float32).to(self.device)

                optimizer.zero_grad()
                combined = torch.cat([h_a_batch, h_b_batch], dim=-1)
                features = self.encoder(combined)
                preds = torch.sigmoid(self.classifier(features)).squeeze()
                loss = F.binary_cross_entropy(preds, labels)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                n_batches += 1

        return total_loss / max(1, n_batches)

    def check_cross_domain_consistency(
        self,
        agents: Dict[str, GenesisAgent],
        problems: List[Dict],
    ) -> Dict:
        contradictions_found = 0
        total_pairs = 0
        agent_pairs = list(agents.items())

        for prob in problems:
            input_ids = prob["input_ids"]
            for i in range(len(agent_pairs)):
                for j in range(i + 1, len(agent_pairs)):
                    if agent_pairs[i][0] == agent_pairs[j][0]:
                        continue
                    score, is_contradiction = self.detect(
                        agent_pairs[i][1], agent_pairs[j][1], input_ids
                    )
                    total_pairs += 1
                    if is_contradiction:
                        contradictions_found += 1

        return {
            "total_pairs_checked": total_pairs,
            "contradictions_found": contradictions_found,
            "contradiction_rate": contradictions_found / max(1, total_pairs),
        }
