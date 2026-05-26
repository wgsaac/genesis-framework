from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from genesis.agent import GenesisAgent


@dataclass
class CuriosityConfig:
    uncertainty_decay: float = 0.95
    uncertainty_boost: float = 0.2
    explore_threshold: float = 0.4
    device: str = "cuda"


class CuriosityEngine:
    def __init__(self, config: Optional[CuriosityConfig] = None):
        self.config = config or CuriosityConfig()
        self.device = torch.device(self.config.device if torch.cuda.is_available() else "cpu")

        self.uncertainty_map: Dict[str, Dict[str, Dict[str, float]]] = {}
        self.probe_history: List[Dict] = []
        self.total_probes = 0

    def initialize_domain(self, domain: str, subdomains: List[str]):
        if domain not in self.uncertainty_map:
            self.uncertainty_map[domain] = {}
        for subdomain in subdomains:
            self.uncertainty_map[domain][subdomain] = {
                "accuracy": 0.5,
                "uncertainty": 0.5,
                "encounters": 0,
            }

    def update(self, domain: str, subdomain: str, success: bool, confidence: float):
        if domain not in self.uncertainty_map:
            self.initialize_domain(domain, [subdomain])
        if subdomain not in self.uncertainty_map[domain]:
            self.uncertainty_map[domain][subdomain] = {"accuracy": 0.5, "uncertainty": 0.5, "encounters": 0}

        entry = self.uncertainty_map[domain][subdomain]
        entry["encounters"] += 1
        n = entry["encounters"]

        alpha = 2.0 / (n + 1.0)
        entry["accuracy"] = (1 - alpha) * entry["accuracy"] + alpha * float(success)

        predicted_error = 1.0 - confidence
        entry["uncertainty"] = self.config.uncertainty_decay * entry["uncertainty"] + (1 - self.config.uncertainty_decay) * predicted_error

        if not success:
            entry["uncertainty"] = min(1.0, entry["uncertainty"] + self.config.uncertainty_boost)

    def should_explore(self, domain: str, subdomain: str) -> bool:
        if domain not in self.uncertainty_map or subdomain not in self.uncertainty_map[domain]:
            return True
        return self.uncertainty_map[domain][subdomain]["uncertainty"] > self.config.explore_threshold

    def get_exploration_targets(self, n: int = 5) -> List[Tuple[str, str, float]]:
        targets = []
        for domain, subdomains in self.uncertainty_map.items():
            for subdomain, entry in subdomains.items():
                if entry["uncertainty"] > self.config.explore_threshold:
                    priority = entry["uncertainty"] * (1.0 - min(entry["accuracy"], 0.9))
                    targets.append((domain, subdomain, priority))

        targets.sort(key=lambda x: x[2], reverse=True)
        return targets[:n]

    def generate_probe(self, domain: str, subdomain: str, agent: GenesisAgent) -> Dict:
        self.total_probes += 1

        if domain not in self.uncertainty_map or subdomain not in self.uncertainty_map[domain]:
            return {"domain": domain, "subdomain": subdomain, "generated": False}

        entry = self.uncertainty_map[domain][subdomain]
        probe = {
            "domain": domain,
            "subdomain": subdomain,
            "generated": True,
            "current_accuracy": entry["accuracy"],
            "current_uncertainty": entry["uncertainty"],
            "encounters": entry["encounters"],
            "should_explore": self.should_explore(domain, subdomain),
            "exploration_priority": entry["uncertainty"] * (1.0 - entry["accuracy"]),
        }

        self.probe_history.append(probe)
        if len(self.probe_history) > 1000:
            self.probe_history = self.probe_history[-1000:]

        return probe

    def get_curiosity_report(self) -> Dict:
        total_domains = len(self.uncertainty_map)
        total_subdomains = sum(len(s) for s in self.uncertainty_map.values())
        high_uncertainty = sum(
            1 for domain in self.uncertainty_map.values()
            for entry in domain.values()
            if entry["uncertainty"] > self.config.explore_threshold
        )

        avg_accuracy = 0.0
        avg_uncertainty = 0.0
        count = 0
        for domain in self.uncertainty_map.values():
            for entry in domain.values():
                avg_accuracy += entry["accuracy"]
                avg_uncertainty += entry["uncertainty"]
                count += 1

        return {
            "domains_tracked": total_domains,
            "subdomains_tracked": total_subdomains,
            "high_uncertainty_regions": high_uncertainty,
            "avg_accuracy": avg_accuracy / max(1, count),
            "avg_uncertainty": avg_uncertainty / max(1, count),
            "total_probes": self.total_probes,
            "exploration_targets": self.get_exploration_targets(5),
        }
