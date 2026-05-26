import json
import os
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml
from tqdm import tqdm

from genesis.model import GenesisConfig, get_laptop4090_config, count_parameters
from genesis.dataset import create_domain_datasets, get_dataloader, GenesisTokenizer, DomainSplitDataset, MathProblem, DOMAINS
from genesis.agent import GenesisAgent, AgentConfig
from genesis.mentor_student import MentorStudentLoop, MentorStudentConfig, DivergenceModel
from genesis.contradiction import ContradictionDetector, ContradictionConfig
from genesis.consolidation import ConsolidationEngine, ConsolidationConfig
from genesis.curiosity import CuriosityEngine, CuriosityConfig
from genesis.grounding import GroundingInterface, GroundingConfig


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: str = "config/phase0.yaml") -> Dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def setup_agents(cfg: Dict, tokenizer: GenesisTokenizer, device: str) -> Tuple[Dict[str, GenesisAgent], GenesisAgent]:
    model_config = GenesisConfig(**cfg["model"])

    mentor_config = AgentConfig(
        name=cfg["agents"]["mentor"]["name"],
        domain=cfg["agents"]["mentor"]["domain"],
        model_config=model_config,
        lora_r=cfg["training"]["lora_r"],
        lora_alpha=cfg["training"]["lora_alpha"],
        learning_rate=cfg["training"]["learning_rate"],
        device=device,
    )

    agents: Dict[str, GenesisAgent] = {}

    print("\n  Creating mentor...")
    mentor = GenesisAgent(mentor_config, tokenizer)
    agents[mentor_config.name] = mentor

    print("\n  Creating specialists...")
    for spec_cfg in cfg["agents"]["specialists"]:
        agent_config = AgentConfig(
            name=spec_cfg["name"],
            domain=spec_cfg["domain"],
            model_config=model_config,
            lora_r=cfg["training"]["lora_r"],
            lora_alpha=cfg["training"]["lora_alpha"],
            learning_rate=cfg["training"]["learning_rate"],
            device=device,
        )
        agent = GenesisAgent(agent_config, tokenizer)
        agents[spec_cfg["name"]] = agent

    return agents, mentor


def warmup_specialists(
    agents: Dict[str, GenesisAgent],
    dataset: DomainSplitDataset,
    cfg: Dict,
    tokenizer: GenesisTokenizer,
) -> Dict:
    print("\n" + "=" * 60)
    print("  WARMUP: Training specialists on their domains")
    print("=" * 60)

    results = {}
    warmup_steps = cfg["training"]["warmup_steps"]

    for agent_name, agent in agents.items():
        if "mentor" in agent_name.lower():
            continue

        domain = agent.config.domain
        problems = dataset.get_domain(domain)
        if not problems:
            print(f"  [{agent_name}] No problems for domain {domain}, skipping")
            results[agent_name] = {"accuracy": 0.0}
            continue

        train_problems, val_problems, _ = dataset.split_domain(domain)

        print(f"\n  [{agent_name}] Starting warmup on {domain} ({len(train_problems)} train, {len(val_problems)} val)")
        start_accuracy = agent.get_accuracy()

        train_loader = get_dataloader(train_problems, tokenizer, batch_size=cfg["dataset"]["batch_size"], shuffle=True)

        pbar = tqdm(range(warmup_steps), desc=f"  [{agent_name}] Warmup")
        for step in pbar:
            try:
                batch = next(iter(train_loader))
            except StopIteration:
                train_loader = get_dataloader(train_problems, tokenizer, batch_size=cfg["dataset"]["batch_size"], shuffle=True)
                batch = next(iter(train_loader))

            episode = agent.solve(batch)
            agent.train_on_divergence(episode)

            if (step + 1) % cfg["experiment"]["log_interval"] == 0:
                pbar.set_postfix({"acc": f"{agent.get_accuracy():.3f}", "loss": f"{episode.loss:.3f}"})

        end_accuracy = agent.get_accuracy()
        print(f"  [{agent_name}] Warmup complete — accuracy: {start_accuracy:.3f} → {end_accuracy:.3f}")
        results[agent_name] = {
            "accuracy_before": start_accuracy,
            "accuracy_after": end_accuracy,
            "delta": end_accuracy - start_accuracy,
        }

    return results


def run_mentor_student_phase(
    mentor: GenesisAgent,
    agents: Dict[str, GenesisAgent],
    dataset: DomainSplitDataset,
    cfg: Dict,
    tokenizer: GenesisTokenizer,
) -> Dict:
    print("\n" + "=" * 60)
    print("  MENTOR-STUDENT: Teaching specialists via the learning loop")
    print("=" * 60)

    ms_config = MentorStudentConfig(**cfg["mentor_student"])
    ms_loop = MentorStudentLoop(ms_config)
    mentor_student_steps = cfg["training"]["mentor_student_steps"]

    results = {}

    for agent_name, agent in agents.items():
        if "mentor" in agent_name.lower():
            continue

        domain = agent.config.domain
        problems = dataset.get_domain(domain)
        _, val_problems, _ = dataset.split_domain(domain)

        if not val_problems:
            print(f"  [{agent_name}] No validation problems, skipping")
            results[agent_name] = {"accuracy_before": 0.0, "accuracy_after": 0.0}
            continue

        val_loader = get_dataloader(val_problems[:50], tokenizer, batch_size=cfg["dataset"]["batch_size"], shuffle=False)
        val_batches = list(val_loader)[:10]

        start_acc = agent.get_accuracy()

        print(f"\n  [{agent_name}] Mentor-student training on {domain}...")
        pbar = tqdm(range(mentor_student_steps), desc=f"  [{agent_name}] MS Loop")
        for step in pbar:
            for batch in val_batches:
                ms_loop.run(mentor, agent, [batch])

            if (step + 1) % cfg["experiment"]["log_interval"] == 0:
                pbar.set_postfix({"acc": f"{agent.get_accuracy():.3f}"})

        end_acc = agent.get_accuracy()
        print(f"  [{agent_name}] MS training complete — accuracy: {start_acc:.3f} → {end_acc:.3f}")
        results[agent_name] = {
            "accuracy_before": start_acc,
            "accuracy_after": end_acc,
            "delta": end_acc - start_acc,
        }

    stats = ms_loop.get_statistics()
    results["_loop_stats"] = stats

    return results


def run_consolidation_phase(
    agents: Dict[str, GenesisAgent],
    dataset: DomainSplitDataset,
    cfg: Dict,
    tokenizer: GenesisTokenizer,
) -> Dict:
    print("\n" + "=" * 60)
    print("  CONSOLIDATION: Extracting patterns, forming abstractions")
    print("=" * 60)

    consol_config = ConsolidationConfig(**cfg["consolidation"])
    engine = ConsolidationEngine(consol_config)

    results = {}

    for cycle in range(cfg["training"]["consolidation_cycles"]):
        print(f"\n  Consolidation cycle {cycle + 1}/{cfg['training']['consolidation_cycles']}")

        for agent_name, agent in agents.items():
            if "mentor" in agent_name.lower():
                continue

            domain = agent.config.domain
            _, val_problems, _ = dataset.split_domain(domain)
            val_data = [next(iter(get_dataloader(val_problems[:20], tokenizer, batch_size=4, shuffle=False))) for _ in range(5)]

            result = engine.consolidate(agent, validation_data=val_data)
            results[f"{agent_name}_cycle_{cycle}"] = result

            if result.get("consolidated"):
                print(f"    [{agent_name}] {result['abstractions_validated']} new abstractions validated")

    archive_summary = engine.get_archive_summary()
    results["_archive"] = archive_summary
    print(f"\n  Archive: {archive_summary['validated_abstractions']} validated abstractions across {len(archive_summary.get('domains', {}))} domains")

    return results


def run_contradiction_detection(
    agents: Dict[str, GenesisAgent],
    dataset: DomainSplitDataset,
    cfg: Dict,
    tokenizer: GenesisTokenizer,
) -> Dict:
    print("\n" + "=" * 60)
    print("  CONTRADICTION DETECTION: Checking cross-domain consistency")
    print("=" * 60)

    cont_config = ContradictionConfig(hidden_size=cfg["model"]["hidden_size"], threshold=cfg["contradiction"]["threshold"])
    detector = ContradictionDetector(cont_config)

    for agent_name_a, agent_a in agents.items():
        for agent_name_b, agent_b in agents.items():
            if agent_name_a >= agent_name_b:
                continue
            if "mentor" in agent_name_a.lower() or "mentor" in agent_name_b.lower():
                continue

            domain_a = agent_a.config.domain
            problems_a = dataset.get_domain(domain_a)

            domain_b = agent_b.config.domain
            problems_b = dataset.get_domain(domain_b)

            cross_problems = dataset.get_domain("cross_domain")[:20]
            if cross_problems:
                loader = get_dataloader(cross_problems, tokenizer, batch_size=4, shuffle=False)
                for batch in list(loader)[:5]:
                    detector.collect_training_sample(agent_a, agent_b, batch["input_ids"], contradictory=False)

            domain_loader = get_dataloader(problems_a[:10], tokenizer, batch_size=4, shuffle=False)
            for batch in list(domain_loader)[:3]:
                detector.collect_training_sample(agent_a, agent_b, batch["input_ids"], contradictory=True)

    loss = detector.train_detector(epochs=cfg["contradiction"]["train_epochs"], batch_size=cfg["contradiction"]["batch_size"])
    print(f"  Detector trained — loss: {loss:.4f}")

    cross_problems = dataset.get_domain("cross_domain")[:30]
    if not cross_problems:
        print("  No cross-domain problems found for evaluation")
        return {"contradiction_rate": 0.0, "total_pairs": 0, "contradictions": 0}

    loader = get_dataloader(cross_problems, tokenizer, batch_size=4, shuffle=False)
    batches = list(loader)[:8]

    active_agents = {name: agent for name, agent in agents.items() if "mentor" not in name.lower()}
    consistency_results = detector.check_cross_domain_consistency(active_agents, batches)
    print(f"  Cross-domain check: {consistency_results['contradictions_found']}/{consistency_results['total_pairs_checked']} contradictions ({consistency_results['contradiction_rate']:.3f})")

    return consistency_results


def run_curiosity_phase(
    agents: Dict[str, GenesisAgent],
    dataset: DomainSplitDataset,
    cfg: Dict,
    tokenizer: GenesisTokenizer,
) -> Dict:
    print("\n" + "=" * 60)
    print("  CURIOSITY: Mapping uncertainty, generating probes")
    print("=" * 60)

    curiosity_config = CuriosityConfig(**cfg["curiosity"])
    engine = CuriosityEngine(curiosity_config)

    for domain_name in DOMAINS:
        engine.initialize_domain(domain_name, DOMAINS[domain_name]["subdomains"])

    engine.initialize_domain("cross_domain", list(DOMAINS.keys()))

    for agent_name, agent in agents.items():
        if "mentor" in agent_name.lower():
            continue
        domain = agent.config.domain
        problems = dataset.get_domain(domain)
        loader = get_dataloader(problems[:100], tokenizer, batch_size=cfg["dataset"]["batch_size"], shuffle=True)

        for batch in list(loader)[:20]:
            episode = agent.solve(batch)
            subdomain = episode.subdomain
            engine.update(domain, subdomain, episode.success, episode.confidence)

    targets = engine.get_exploration_targets(10)
    print(f"\n  Top exploration targets:")
    for domain, subdomain, priority in targets[:5]:
        print(f"    {domain}/{subdomain}: priority={priority:.3f}")

    report = engine.get_curiosity_report()
    print(f"\n  Curiosity report: {report['high_uncertainty_regions']} high-uncertainty regions")
    print(f"  Avg accuracy: {report['avg_accuracy']:.3f}, Avg uncertainty: {report['avg_uncertainty']:.3f}")

    return report


def run_grounding_phase(
    agents: Dict[str, GenesisAgent],
    cfg: Dict,
    tokenizer: GenesisTokenizer,
) -> Dict:
    print("\n" + "=" * 60)
    print("  GROUNDING: Setting up external feedback channels")
    print("=" * 60)

    ground_config = GroundingConfig()
    interface = GroundingInterface(ground_config)

    if "grounding" in cfg and "anchor_truths" in cfg["grounding"]:
        for domain, truths in cfg["grounding"]["anchor_truths"].items():
            for truth in truths:
                interface.add_anchor_truth(domain, truth)
            print(f"    [{domain}] Added {len(truths)} anchor truths")

    for agent_name, agent in agents.items():
        if "mentor" in agent_name.lower():
            continue
        domain = agent.config.domain
        if domain not in interface.anchor_truths:
            continue
        interface.integrate_corrections(agent)

    report = interface.get_grounding_report()
    print(f"\n  Grounding: {report['anchor_truths_total']} anchor truths, {report['corrections_received']} corrections")
    return report


def run_benchmark(
    agents: Dict[str, GenesisAgent],
    dataset: DomainSplitDataset,
    cfg: Dict,
    tokenizer: GenesisTokenizer,
) -> Dict:
    print("\n" + "=" * 60)
    print("  BENCHMARK: Evaluating cross-domain reasoning")
    print("=" * 60)

    cross_problems = dataset.get_domain("cross_domain")
    if not cross_problems:
        print("  No cross-domain problems found")
        return {"cross_domain_accuracy": 0.0}

    loader = get_dataloader(cross_problems[:50], tokenizer, batch_size=1, shuffle=False)
    batches = list(loader)

    individual_results: Dict[str, float] = {}
    for agent_name, agent in agents.items():
        if "mentor" in agent_name.lower():
            continue
        correct = 0
        for batch in batches:
            episode = agent.solve(batch)
            if episode.success:
                correct += 1
        acc = correct / len(batches)
        individual_results[agent_name] = acc
        print(f"  [{agent_name}] Cross-domain accuracy: {acc:.3f}")

    ensemble_correct = 0
    for batch in batches:
        votes = []
        for agent_name, agent in agents.items():
            if "mentor" in agent_name.lower():
                continue
            episode = agent.solve(batch)
            if episode.success:
                votes.append(1)
            else:
                votes.append(0)
        if sum(votes) > len(votes) / 2:
            ensemble_correct += 1

    ensemble_acc = ensemble_correct / len(batches)
    print(f"\n  Ensemble (majority vote) accuracy: {ensemble_acc:.3f}")

    return {
        "individual_accuracies": individual_results,
        "ensemble_accuracy": ensemble_acc,
        "num_problems": len(batches),
    }


def save_results(results: Dict, cfg: Dict, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(output_dir, f"phase0_results_{timestamp}.json")

    serializable = {}
    for key, value in results.items():
        if isinstance(value, dict):
            clean = {}
            for k, v in value.items():
                if isinstance(v, (str, int, float, bool, list, dict)):
                    clean[k] = v
                elif isinstance(v, (np.integer,)):
                    clean[k] = int(v)
                elif isinstance(v, (np.floating,)):
                    clean[k] = float(v)
                elif hasattr(v, "tolist"):
                    clean[k] = str(type(v).__name__)
                else:
                    clean[k] = str(type(v).__name__)
            serializable[key] = clean
        else:
            serializable[key] = str(type(value).__name__)

    with open(output_path, "w") as f:
        json.dump(serializable, f, indent=2, default=str)

    print(f"\n  Results saved to {output_path}")
    return output_path


def run_phase0_experiment(config_path: str = "config/phase0.yaml") -> Dict:
    cfg = load_config(config_path)
    set_seed(cfg["experiment"]["seed"])

    device = cfg["experiment"]["device"]
    if device == "cuda" and not torch.cuda.is_available():
        print("  CUDA not available, falling back to CPU")
        device = "cpu"

    print("=" * 60)
    print("  GENESIS FRAMEWORK — Phase 0 Experiment")
    print("  Validating: mentor-student + contradiction + consolidation")
    print(f"  Device: {device}")
    print("=" * 60)

    if device == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB")

    tokenizer = GenesisTokenizer(vocab_size=GenesisConfig().vocab_size)

    print("\n  Generating domain-split datasets...")
    dataset = create_domain_datasets(
        problems_per_domain=cfg["dataset"]["problems_per_domain"],
        seed=cfg["experiment"]["seed"],
    )
    for domain in dataset.get_all_domains():
        problems = dataset.get_domain(domain)
        print(f"    {domain}: {len(problems)} problems")

    print("\n  Initializing agents...")
    agents, mentor = setup_agents(cfg, tokenizer, device)

    for name, agent in agents.items():
        n_params = count_parameters(agent.model)
        print(f"    {name}: {n_params:,} trainable params")

    all_results: Dict = {}

    all_results["warmup"] = warmup_specialists(agents, dataset, cfg, tokenizer)

    all_results["mentor_student"] = run_mentor_student_phase(mentor, agents, dataset, cfg, tokenizer)

    all_results["contradiction"] = run_contradiction_detection(agents, dataset, cfg, tokenizer)

    all_results["consolidation"] = run_consolidation_phase(agents, dataset, cfg, tokenizer)

    all_results["curiosity"] = run_curiosity_phase(agents, dataset, cfg, tokenizer)

    all_results["grounding"] = run_grounding_phase(agents, cfg, tokenizer)

    all_results["benchmark"] = run_benchmark(agents, dataset, cfg, tokenizer)

    output_path = save_results(all_results, cfg, cfg["experiment"]["output_dir"])

    print("\n" + "=" * 60)
    print("  EXPERIMENT COMPLETE")
    print("=" * 60)

    if "benchmark" in all_results:
        bm = all_results["benchmark"]
        print(f"\n  Cross-domain ensemble accuracy: {bm.get('ensemble_accuracy', 0):.3f}")

    if "consolidation" in all_results and "_archive" in all_results["consolidation"]:
        archive = all_results["consolidation"]["_archive"]
        print(f"  Validated abstractions: {archive.get('validated_abstractions', 0)}")

    if "contradiction" in all_results:
        cont = all_results["contradiction"]
        print(f"  Contradiction rate: {cont.get('contradiction_rate', 0):.3f}")

    print(f"\n  Full results: {output_path}")
    print("  To view detailed metrics, inspect the JSON output file.\n")

    return all_results


if __name__ == "__main__":
    import sys
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config/phase0.yaml"
    run_phase0_experiment(config_path)
