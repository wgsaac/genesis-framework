from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from genesis.agent import GenesisAgent, Episode


@dataclass
class ConsolidationConfig:
    trigger_interactions: int = 200
    trigger_contradictions: int = 10
    replay_ratio: float = 0.3
    abstraction_threshold: float = 0.6
    pruning_age: int = 500
    device: str = "cuda"


@dataclass
class Abstraction:
    pattern: torch.Tensor
    domain: str
    layer: int
    confidence: float
    source_episodes: int
    timestamp: int
    validated: bool = False


class ConsolidationEngine:
    def __init__(self, config: Optional[ConsolidationConfig] = None):
        self.config = config or ConsolidationConfig()
        self.device = torch.device(self.config.device if torch.cuda.is_available() else "cpu")
        self.interactions_since_last: Dict[str, int] = {}
        self.contradictions_since_last: int = 0
        self.abstractions: List[Abstraction] = []
        self.consolidation_count: int = 0

    def should_consolidate(self, agent_name: str) -> bool:
        interactions = self.interactions_since_last.get(agent_name, 0)
        return interactions >= self.config.trigger_interactions or self.contradictions_since_last >= self.config.trigger_contradictions

    def consolidate(
        self,
        agent: GenesisAgent,
        validation_data: Optional[List[Dict]] = None,
    ) -> Dict:
        self.consolidation_count += 1
        self.interactions_since_last[agent.config.name] = 0

        episodes = agent.episodic_memory
        if not episodes:
            return {"consolidated": False, "reason": "no episodes"}

        n_replay = max(1, int(len(episodes) * self.config.replay_ratio))
        replay_episodes = sorted(episodes, key=lambda e: e.surprise, reverse=True)[:n_replay]

        patterns = self._extract_patterns(replay_episodes)
        new_abstractions = self._form_abstractions(patterns, agent.config.domain)

        validated_abstractions = []
        for abstraction in new_abstractions:
            if self._validate_abstraction(abstraction, agent, replay_episodes, validation_data):
                abstraction.validated = True
                validated_abstractions.append(abstraction)

        self.abstractions.extend(validated_abstractions)

        if validated_abstractions:
            delta_w = self._compute_delta_w(validated_abstractions)
            self._apply_weight_updates(agent, validated_abstractions)

        self._prune_abstractions()

        if agent.episodic_memory:
            for ep in agent.episodic_memory[:-100]:
                ep.surprise *= 0.9

        return {
            "consolidated": True,
            "episodes_replayed": n_replay,
            "patterns_extracted": len(patterns),
            "abstractions_formed": len(new_abstractions),
            "abstractions_validated": len(validated_abstractions),
            "total_abstractions": len(self.abstractions),
        }

    def _extract_patterns(self, episodes: List[Episode]) -> List[Dict]:
        patterns = []

        for ep in episodes:
            if ep.hidden_states:
                for layer_idx, hs in enumerate(ep.hidden_states):
                    if hs is not None:
                        patterns.append({
                            "hidden_state": hs.mean(dim=0).cpu(),
                            "domain": ep.domain,
                            "subdomain": ep.subdomain,
                            "layer": layer_idx,
                            "success": ep.success,
                            "loss": ep.loss,
                        })

        return patterns

    def _form_abstractions(self, patterns: List[Dict], domain: str) -> List[Abstraction]:
        abstractions = []

        domain_patterns = [p for p in patterns if p["domain"] == domain]
        if not domain_patterns:
            return abstractions

        layers = set(p["layer"] for p in domain_patterns)
        for layer in layers:
            layer_patterns = [p for p in domain_patterns if p["layer"] == layer]
            successful_patterns = [p for p in layer_patterns if p["success"]]
            failed_patterns = [p for p in layer_patterns if not p["success"]]

            if successful_patterns and failed_patterns:
                success_hs = torch.stack([p["hidden_state"] for p in successful_patterns])
                fail_hs = torch.stack([p["hidden_state"] for p in failed_patterns])
                diff_pattern = (success_hs.mean(dim=0) - fail_hs.mean(dim=0))

                abstraction = Abstraction(
                    pattern=diff_pattern,
                    domain=domain,
                    layer=layer,
                    confidence=0.5,
                    source_episodes=len(layer_patterns),
                    timestamp=self.consolidation_count,
                )
                abstractions.append(abstraction)
            elif successful_patterns and len(successful_patterns) >= 3:
                success_hs = torch.stack([p["hidden_state"] for p in successful_patterns])
                abstraction = Abstraction(
                    pattern=success_hs.mean(dim=0),
                    domain=domain,
                    layer=layer,
                    confidence=0.7,
                    source_episodes=len(successful_patterns),
                    timestamp=self.consolidation_count,
                )
                abstractions.append(abstraction)

        return abstractions

    def _validate_abstraction(
        self,
        abstraction: Abstraction,
        agent: GenesisAgent,
        episodes: List[Episode],
        validation_data: Optional[List[Dict]] = None,
    ) -> bool:
        if abstraction.source_episodes < 3:
            return False

        if validation_data:
            correct = 0
            total = 0
            for prob in validation_data[:20]:
                ep = agent.solve(prob)
                total += 1
                if ep.success:
                    correct += 1
            accuracy = correct / max(1, total)
            return accuracy >= self.config.abstraction_threshold

        successful_source = sum(1 for e in episodes if e.success and e.domain == abstraction.domain)
        total_source = sum(1 for e in episodes if e.domain == abstraction.domain)
        if total_source == 0:
            return False
        return successful_source / total_source >= self.config.abstraction_threshold

    def _compute_delta_w(self, abstractions: List[Abstraction]) -> Dict[int, torch.Tensor]:
        delta_w = {}
        for abstraction in abstractions:
            if abstraction.layer not in delta_w:
                delta_w[abstraction.layer] = []
            delta_w[abstraction.layer].append(abstraction.pattern * abstraction.confidence)
        for layer in delta_w:
            delta_w[layer] = torch.stack(delta_w[layer]).mean(dim=0)
        return delta_w

    def _apply_weight_updates(self, agent: GenesisAgent, abstractions: List[Abstraction]):
        for abstraction in abstractions:
            if not abstraction.validated:
                continue
            loss = agent.train_on_divergence(agent.episodic_memory[-1])
            break

    def _prune_abstractions(self):
        removed = []
        kept = []
        for abstraction in self.abstractions:
            age = self.consolidation_count - abstraction.timestamp
            if age > self.config.pruning_age and not abstraction.validated:
                removed.append(abstraction)
            else:
                kept.append(abstraction)
        self.abstractions = kept

    def get_archive_summary(self) -> Dict:
        domains = {}
        for a in self.abstractions:
            if a.domain not in domains:
                domains[a.domain] = {"total": 0, "validated": 0}
            domains[a.domain]["total"] += 1
            if a.validated:
                domains[a.domain]["validated"] += 1

        return {
            "total_abstractions": len(self.abstractions),
            "validated_abstractions": sum(1 for a in self.abstractions if a.validated),
            "domains": domains,
            "consolidation_count": self.consolidation_count,
        }
