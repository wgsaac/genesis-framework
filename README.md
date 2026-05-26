# GENESIS Framework

A self-improving cognitive architecture for AI. Phase 0: validating the core hypothesis that mentor-student learning + contradiction detection + consolidation produces measurable improvement over static training.

**Target hardware:** Laptop RTX 4090 (16GB VRAM)

## Quick Start

```bash
# Install
pip install -e .

# Run Phase 0 experiment
python experiments/phase0.py

# Or with a custom config
python experiments/phase0.py config/phase0.yaml
```

## Architecture

The GENESIS framework centers on a learning loop:

```
MENTOR → STUDENT → DIFFERENCE MODEL → TARGETED CORRECTION → REPEAT
```

Supporting this loop are:
- **Contradiction detector** — finds cross-domain inconsistencies
- **Curiosity engine** — maps uncertainty, drives exploration
- **Consolidation engine** — replay → pattern extraction → weight updates
- **Grounding interface** — external correction channels

## Phase 0 Experiment

Validates three hypotheses:
1. A specialist ensemble with mentor-student learning outperforms static training
2. Contradiction detection reduces cross-domain inconsistency over time
3. Consolidation produces meaningful abstractions from experience

Output: cross-domain reasoning benchmark results + consolidation archive stats.

## Configuration

See `config/phase0.yaml` for all settings. Key options:

```yaml
model:
  hidden_size: 512  # try 384 for smaller/faster
  num_layers: 8     # try 6 for faster iteration

dataset:
  problems_per_domain: 2000  # scale up for better results
  batch_size: 8              # fits on laptop 4090 with 512-dim model

training:
  warmup_steps: 500
  mentor_student_steps: 1000
  consolidation_cycles: 5
```

## Project Structure

```
genesis/
├── __init__.py          # Package exports
├── model.py             # Transformer with adaptive depth, MoE, RoPE
├── dataset.py           # Domain-split math benchmark generation
├── agent.py             # Agent class (model + memory + training)
├── mentor_student.py    # Learning loop implementation
├── contradiction.py     # Cross-domain consistency checker
├── consolidation.py     # Pattern extraction + abstraction + weight updates
├── curiosity.py         # Uncertainty mapping + exploration guidance
├── grounding.py         # Human/environment feedback interface
experiments/
├── phase0.py            # Phase 0 experiment runner
config/
├── phase0.yaml          # Experiment configuration
genesis-framework.md     # Full architectural specification (v0.2)
```

## Requirements

- Python 3.10+
- PyTorch 2.1+
- CUDA-capable GPU (laptop RTX 4090 recommended, works with any CUDA GPU or CPU)
- ~10-12 GB VRAM for full experiment with 5 agents
- `pip install -e .` installs all dependencies

## License

MIT
