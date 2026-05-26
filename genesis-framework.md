# GENESIS Framework v0.2

## A Self-Improving Cognitive Architecture

**Date:** May 26, 2026  
**Authors:** Claw & Isaac

---

## 0. The Problem & Thesis

### 0.1 What Problem Does This Solve?

Current AI follows the pipeline: **collect data → train model → freeze → deploy.** The model is static after training. It cannot improve from experience, cannot notice its own mistakes and restructure, cannot learn new things without a full retraining cycle.

This is fine for narrow tasks. It fails for genuine intelligence.

**GENESIS is for building AI systems that genuinely improve over time — without human-driven fine-tuning pipelines. The system learns, reflects, restructures, and repeats.**

### 0.2 Core Thesis

The fundamental unit of intelligence is not a model — it's a **learning loop.**

Current AI trains a frozen model on a static dataset and deploys it. This is like raising a child to age 18, freezing them in carbonite, and expecting them to solve novel problems. It works for narrow tasks but cannot produce recursive self-improvement.

Human intelligence works because the learning loop never stops:
- Every experience feeds back into the system
- Every mistake restructures internal representations
- Every interaction with another mind expands the possibility space
- Sleep consolidates experiences into structured knowledge
- Contradictions between beliefs trigger re-examination

**GENESIS is an architecture for continuous, self-directed, recursively-improving intelligence.** It treats learning as the primary operation — not inference, not pattern completion. Everything else serves the learning loop.

### 0.3 Assumptions & Constraints

1. **No oracle feedback.** The system does not assume access to ground-truth labels for everything it does. It must learn to detect its own errors.
2. **Compute is real.** The system must run on hardware that exists today. This implementation targets a laptop RTX 4090 (16GB VRAM).
3. **Models are transformer-based.** We build on the existing infrastructure of attention-based architectures. The framework describes a meta-architecture that wraps them.
4. **External reality exists.** Internal consistency is not enough. The system must have pathways to incorporate external correction.

### 0.4 Why Now?

| Component | Feasibility | Status |
|---|---|---|
| Small transformer models (50-200M params) | Ready | Trainable on consumer GPUs |
| LoRA / parameter-efficient fine-tuning | Ready | Widely deployed |
| Multi-agent debate / ensemble methods | Ready | Demonstrated in research |
| Self-consistency / contradiction detection | Ready | Implementable with current tech |
| Learned memory retrieval (differentiable) | Emerging | Active research area |
| True architectural self-modification | Research | Requires breakthroughs |
| Full recursive meta-learning | Research | Phase 3+ capability |

Phase 0 of GENESIS (mentor-student + contradiction detection + consolidation) is fully implementable with current technology. This repository contains a complete implementation.

---

## 1. Design Principles

### P1: Learning from Divergence, Not from Examples

The most efficient learning happens at the point where a model's prediction diverges from the correct answer. Not imitation, not distillation — **targeted correction of error.**

A student model doesn't learn by memorizing the mentor's outputs. It learns by attempting the task, identifying exactly where its reasoning diverged, and correcting only those specific points. This is more sample-efficient and produces richer understanding.

### P2: Contradiction Reveals Structure

Correctness is hard to measure. Inconsistency is easy. The system hunts contradictions — between its own predictions, between different knowledge domains, between itself and other agents — and uses them as fuel for learning.

When a physics specialist and a math specialist produce inconsistent predictions for the same problem, something is wrong. The system doesn't need to know the right answer to know something is broken.

### P3: Learning Never Stops

There is no distinction between "training" and "deployment." Every interaction is an opportunity to learn. Every output is a prediction that can be validated later. The learning loop runs continuously.

### P4: Memory Is Multi-Tiered and Learnable

Three memory tiers are integrated into the forward pass:

- **Working Memory:** Adaptive context window with learned salience gating. Grows for complex tasks, shrinks for simple ones. Forgetting is a feature, not a bug.
- **Episodic Memory:** Compressed experience store with learnable retrieval. The model learns *how* to query its own past, not via hardcoded RAG but through trained attention over its experience store.
- **Semantic Memory:** The model's weights. Updated via modular adapters (LoRA/DeltaW) to prevent catastrophic interference while allowing continuous improvement.

### P5: Social Learning Accelerates Improvement

A single model in isolation plateaus. A society of models, with mentor-student dynamics, peer debate, role specialization, and generational turnover, produces emergent improvement that no individual could achieve alone.

### P6: Consolidation Turns Experience Into Structure

Periodic offline processing (sleep) is not optional. It's when abstractions form, redundancies are pruned, and experiences become knowledge. Without it, the system accumulates noise, not wisdom.

### P7: Generational Turnover Prevents Fossilization

Old models don't persist forever. Their accumulated assumptions become invisible straitjackets — things they "know" so deeply they can't question. Each generation inherits the compressed knowledge of the last but starts with fresh weights, free of accumulated biases.

### P8: External Grounding Prevents Circularity

Internal coherence is necessary but insufficient. The system must have pathways for external correction — from humans, from environment feedback, from known ground-truth data. Without this, the system converges to internally consistent but factually wrong beliefs. A society of agents can agree perfectly on complete fiction.

### P9: Bounded by Purpose

The system has a terminal goal. In this implementation, that goal is **solving cross-domain reasoning problems.** Uncertainty reduction is instrumental, not terminal — it serves the purpose, not the other way around.

---

## 2. Architecture Overview

```
                          ┌─────────────────────────┐
                          │   THE LEARNING LOOP     │
                          │   (mentor → student →   │
                          │    difference → correct)│
                          └───────────┬─────────────┘
                                      │
        ┌─────────────────────────────┼─────────────────────────────┐
        │                             │                             │
        ▼                             ▼                             ▼
┌───────────────┐           ┌───────────────┐           ┌───────────────┐
│   CURIOSITY   │           │ CONTRADICTION │           │ CONSOLIDATION │
│   ENGINE      │──────────►│   DETECTOR    │──────────►│   ENGINE      │
│ (what to      │  targets  │ (what's wrong)│ episodes  │ (sleep/learn) │
│  explore)     │           │               │           │               │
└───────────────┘           └───────────────┘           └───────────────┘
        │                                                    │
        │                                                    ▼
        │                                          ┌───────────────┐
        └─────────────────────────────────────────►│  KNOWLEDGE    │
                                                   │  ARCHIVE      │
                                                   │ (shared       │
                                                   │  across gens) │
                                                   └───────────────┘
```

### 2.1 The Learning Loop (Centerpiece)

```
    MENTOR
      │ generates full reasoning trace for task
      ▼
    STUDENT
      │ attempts same task independently
      ▼
    DIFFERENCE MODEL
      │ identifies exact divergence points
      ▼
    TARGETED CORRECTION
      │ trains student on divergence regions only
      ▼
    STUDENT RETRIES
      │ matches mentor?
      ├──YES──► EPISODE STORED IN MEMORY
      │
      └──NO───► retrain on remaining divergence ──► repeat
```

**Why this is the center:** The mentor-student loop transforms isolated experiences into structural improvements. Other components (curiosity, contradiction detection, consolidation) are inputs to or outputs from this loop — they don't exist independently.

### 2.2 Cognitive Core (Agent Instance)

- **Working Memory:** Adaptive sliding window over attention space, learned salience gating
- **Episodic Memory:** Vector store of compressed experiences, learnable query-key retrieval
- **Semantic Memory:** Base transformer weights + LoRA/DeltaW adapters for learned patterns
- **Reasoning Engine:** Dynamic depth (early-exit heads), adaptive compute allocation

### 2.3 Learning Substrate

- **Mentor Engine:** The learning loop (Section 2.1)
- **Contradiction Detector:** Cross-domain consistency checker
- **Curiosity Engine:** Uncertainty map + probe generation for self-directed exploration
- **Consolidation Engine:** Replay → pattern extraction → abstraction → weight update → prune
- **External Grounding Interface:** Structured channels for human correction, environment feedback, and anchor truths

### 2.4 Society Layer

- **Peer Network:** Specialists, generalists, synthesizers, critics, mentors, anchor-verifiers
- **Knowledge Archive:** Trans-generational store of abstractions, failures, strategies, anchor truths
- **Generation Manager:** Birth/death/spawn/archive cycles with baseline preservation
- **Devil's Advocate Rotator:** Periodic contrarian role to challenge consensus

---

## 3. Component Specifications

### 3.1 The Learning Loop

**Protocol:**
1. Mentor generates a demonstration + full reasoning trace for a task
2. Student attempts the same task independently
3. A difference model identifies *exactly where* the student's reasoning diverged
4. Student trains specifically on those divergence points (targeted correction)
5. Student re-attempts with the correction
6. Repeat until student matches mentor's performance

**Key insight:** The student doesn't learn from the mentor's output. It learns from the *difference between its own attempt and the mentor's.* This is much more efficient than distillation.

**The ratchet:** Once the student surpasses the mentor (through exposure to multiple mentors + practice), it becomes a mentor for the next generation.

**Implementation:**
- The "difference model" is trained to detect reasoning divergence by comparing hidden states at each layer
- Targeted correction applies a gradient step only at layers where divergence exceeds threshold
- Full reasoning traces are stored in episodic memory for later consolidation

**Training Objective:** Minimize KL divergence between student and mentor hidden states at divergence points.

### 3.2 Memory Architecture

#### Working Memory
- **Implementation:** Sliding window over token positions with learned gating
- **Size:** Adaptive — expands for complex reasoning, contracts for simple pattern matching
- **Salience gating:** A learned linear layer scores each token's relevance to current computation
- **Forgetting:** Tokens with low salience for N consecutive steps are dropped

#### Episodic Memory
- **Implementation:** A vector database of compressed experience vectors, indexed by content, domain, surprise level, outcome
- **Retrieval:** Learnable query-key attention over the episodic store — the model learns *how* to find relevant past experiences
- **Encoding:** Experiences are compressed via a learned encoder during consolidation, not stored raw
- **Decay:** Rarely-accessed episodes decay exponentially (Ebbinghaus-style forgetting curve)

#### Semantic Memory
- **Implementation:** Base transformer weights + LoRA adapters for learned patterns
- **Updating:** Only during consolidation cycles, not during online inference
- **Merging:** Frequently-used LoRA adapters get merged into base weights; unused ones decay

### 3.3 Reasoning Engine

- **Adaptive depth:** Each transformer layer outputs a confidence score. Confidence above threshold → exit early. Below threshold → continue to deeper layers.
- **Adaptive width:** Sparse activation based on MoE-style routing to task-relevant feed-forward experts.
- **Multi-timescale:** Fast pattern-matching (early layers) + slow deliberation (deep layers) operate simultaneously.

### 3.4 Contradiction Detector

**How it works:**
1. For any input, two specialists from different domains produce predictions
2. The detector checks if these predictions are structurally consistent
3. "The arithmetic answer is 42. The physics answer implies the system has 42 joules. Do these imply each other?"
4. Divergence beyond learned threshold → contradiction flagged → fed to curiosity engine as high-priority target

**Training:** Trained on pairs of (consistent, inconsistent) outputs generated by specialist models. Self-supervised from the society's own outputs.

**Training Objective:** Binary classification loss on consistent vs. inconsistent prediction pairs.

### 3.5 Curiosity Engine

**Mechanism:**
1. Maintains an **uncertainty map** structured by domain/subdomain with accuracy and uncertainty estimates
2. When uncertainty exceeds threshold: generates a probe question, predicts answer, compares prediction to actual output
3. If prediction error is high → uncertainty validated → seeks information from peers, archive, or external sources
4. Upon receiving new information → updates uncertainty map → reassesses

**Training Objective:** Minimize prediction error on self-generated probes.

**Implementation:** The uncertainty map is maintained as a learned embedding per domain, updated via exponential moving average of prediction errors.

### 3.6 Consolidation Engine (Sleep)

**Triggers:** After every N interactions OR after K contradictions detected OR on a fixed schedule.

**Steps:**

1. **Replay:** Sample recent episodes from episodic memory, prioritized by surprise (prediction error during encoding). Low-surprise episodes are summarized and discarded.

2. **Pattern Extraction:** Identify common structures across replayed episodes using clustering on hidden states. "Three different tasks all failed because of the same misconception."

3. **Abstraction Formation:** Generalize patterns into rules, heuristics, or principles. Each becomes a candidate abstraction.

4. **Cross-Validation:** Test each abstraction against all stored episodes. Does it predict outcomes better than current model? Abstractions that fail are discarded.

5. **Weight Update:** Apply validated abstractions as LoRA adapter updates. These are DeltaW low-rank updates to the base model.

6. **Pruning:** Remove redundant patterns. Merge overlapping adapters. Free capacity.

7. **Forgetting:** Decay rarely-accessed episodic memories. Below threshold → delete.

**Training Objective:** Minimize reconstruction error of validated abstractions against episode outcomes.

### 3.7 External Grounding Interface

**Problem:** The system can converge to internally consistent but factually wrong beliefs. The contradiction detector only catches *structural* inconsistency.

**Three grounding channels:**

1. **Human Correction Channel:** Structured format for humans to provide corrections:
   ```
   {input, predicted_output, correct_output, error_type, correction_trace}
   ```
   Corrected episodes get top-priority replay during consolidation.

2. **Environment Feedback Channel:** For tasks with measurable outcomes (code that compiles, math that can be verified, predictions that can be tested). Tracks prediction→outcome pairs.

3. **Anchor Truths:** The knowledge archive includes facts that have been verified across multiple generations. Contradicting an anchor truth triggers immediate re-evaluation.

**Training Objective:** Minimize divergence between internal predictions and external corrections.

### 3.8 Social Learning Network

**Agent Roles:**
- **Specialists:** Trained on narrow domains. Deep experts.
- **Generalists:** Broad but shallow. Connect specialists' domains.
- **Synthesizers:** Integrate outputs from multiple specialists.
- **Critics:** Evaluate outputs for logical consistency.
- **Mentors:** Teach younger agents via the learning loop.
- **Anchor-Verifiers:** Check outputs against known facts in the archive.
- **Devil's Advocates:** Rotating role — intentionally find flaws in the consensus.

**Interaction Patterns:**
- **Mentorship:** One-on-one teaching via the learning loop
- **Debate:** Two specialists with conflicting views argue; judge selects the coherent one
- **Peer Review:** Before entering the archive, abstractions must be validated by at least one other agent
- **Collaboration:** Multiple agents work on subproblems; a synthesizer integrates

**Generational Turnover:**
- Agents have a fixed lifespan (measured in interactions or wall time)
- At death: weights archived, episodic memory compressed into the knowledge archive
- New agents: fresh weights, train on the knowledge archive
- Baseline preservation: new agent must match prior gen's performance before exploring freely

### 3.9 Knowledge Archive

**Contents:**
- Validated abstractions (survived peer review)
- Failure archives (what didn't work and why)
- Strategy catalogs (meta-reasoning patterns)
- Domain maps (relationships between knowledge areas)
- Anchor truths (facts verified across multiple generations)
- Generation histories (how understanding evolved)

**Access:** Any agent can query. Writing requires peer validation (at least one other agent confirms).

**Maintenance:** Versioned. Periodic pruning — abstractions not validated recently are moved to cold storage.

### 3.10 Meta-Learning Controller (Phase 3+)

**Monitors:** Learning rate, contradiction rate, curiosity targeting efficiency, archive bloat, generational lift.

**Actions:** Adjust consolidation frequency, spawn/retire agents, modify mentor-student pairing, adjust objective weights.

**Training Objective:** Maximize generational lift while minimizing compute.

---

## 4. Training Objectives

| Component | Loss Function | Training Signal |
|---|---|---|
| Mentor-Student Loop | KL divergence at divergence layers | Mentor vs. student hidden states |
| Contradiction Detector | Binary cross-entropy | Self-generated consistent/inconsistent pairs |
| Curiosity Engine | MSE on probe predictions | Self-generated probes vs. actual outputs |
| Consolidation | Reconstruction error on validated abstractions | Replayed episodes |
| External Grounding | Cross-entropy on correction pairs | Human corrections, environment outcomes |
| Reasoning Engine | Task-specific loss + routing efficiency penalty | Task outcomes |
| Meta-Learning | Generational lift (Gen_N+1 - Gen_N) | Archive benchmarks |

---

## 5. The Self-Improvement Cycle

```
GENERATION N:
  ├─ Multiple agents exist with fresh weights
  ├─ Learn from Knowledge Archive (all prior gen knowledge)
  ├─ Agents specialize, generalize, mentor each other, debate, collaborate
  ├─ Each agent experiences successes and failures → stored as episodes
  ├─ Consolidation cycles run → episodes become abstractions → weights updated
  ├─ Contradictions between agents drive exploration
  ├─ Curiosity engine identifies knowledge gaps → new learning targets
  ├─ External corrections enter via grounding interface → prioritized replay
  ├─ As agents approach end of lifespan → best abstractions enter the Archive
  └─ Agents are archived/deleted

GENERATION N+1:
  ├─ New agents with fresh weights
  ├─ Start from Archive + distilled Gen-N knowledge
  ├─ Must match Gen-N performance on baseline before free exploration
  ├─ Build on Gen-N's abstractions, find deeper patterns
  └─ Gen N+1 agents surpass Gen N agents

RATCHET: Each generation starts higher, discovers deeper patterns,
produces richer abstractions. Archive grows monotonically. Time to
reach a given capability decreases per generation.
```

**Sigmoidal, not exponential:** The system improves rapidly at first (basic patterns discovered quickly), then decelerates as it reaches the frontier of its architecture's capability. Plateau management strategies:
- Meta-learning controller adjusts architecture when frontier is reached
- New domains introduced by the curiosity engine
- Devil's advocate intensifies challenges when consensus is too comfortable

---

## 6. Compute Budget Model

### Per-Agent Costs (60M param model, laptop RTX 4090 / 16GB):
| Operation | VRAM | Time (approx.) |
|---|---|---|
| Inference (single forward pass) | ~2 GB | ~5-10ms |
| Mentor-Student (full loop, 5 steps) | ~4 GB | ~2-5s per task |
| Consolidation (per 100 episodes) | ~6 GB | ~30s-2min |
| Contradiction Detection (per pair) | ~3 GB | ~10ms |

### Society-Level Costs (5 agents, Phase 0):
- Total VRAM: ~6-8 GB (fits on laptop 4090)
- Continuous operation: sustainable
- Consolidation: every ~500 interactions, takes ~1-2 minutes

### Rough Scaling:
- Phase 0: 5 agents × ~60M params = fits on laptop RTX 4090
- Phase 2: 20 agents × ~100M params = needs batching / scheduling
- Phase 4: 50 agents × ~200M params = needs multi-GPU or careful orchestration

---

## 7. Evaluation Framework

### Core Metrics (Tracked Continuously)
- **Learning Loop Efficiency:** Average steps to match mentor per task
- **Contradiction Rate:** Cross-domain contradictions per N interactions (should decrease)
- **Consolidation Efficiency:** Validated abstractions per consolidation cycle
- **Curiosity Targeting:** Time spent in high-uncertainty regions (should concentrate at frontier)
- **Generational Lift:** Performance delta from Gen N to Gen N+1 (should be positive)

### Grounding Quality
- **Correction Uptake Rate:** Fraction of corrections successfully integrated
- **Anchor Truth Violation Rate:** How often does the system contradict verified facts?

### External Benchmarks
- **Cross-Domain Reasoning:** Problems requiring integration of multiple knowledge domains
- **Novel Task Adaptation:** Time to reach proficiency on never-before-seen tasks
- **Self-Correction Rate:** How often does the system detect and fix its own errors?

### Qualitative
- **Abstraction Novelty:** Are discovered abstractions genuinely new or rehashed training data?
- **Failure Diversity:** Are failures spread across types or concentrated? (Spread is better)
- **Conversational Coherence:** Does the system maintain consistency across long interactions?

---

## 8. Implementation Roadmap

### Phase 0: Proof of Concept (THIS REPOSITORY)

**Goal:** Validate the core hypothesis — that mentor-student learning combined with contradiction detection and consolidation produces measurable improvement over static training.

**Components implemented:**
- ✅ Small transformer models (~50-100M params) using GPT-2 architecture
- ✅ Domain-split mathematical reasoning dataset (arithmetic, algebra, geometry, probability)
- ✅ Mentor-student learning loop with difference model
- ✅ Contradiction detector for cross-domain consistency
- ✅ Consolidation engine (replay + pattern extraction + LoRA weight updates)
- ✅ Curiosity engine with uncertainty map
- ✅ External grounding interface for human/environment feedback
- ✅ Phase 0 experiment runner

**Success criteria:**
- After N cycles of mentor-student + consolidation, the ensemble outperforms a single model trained on all data
- Contradiction scores decrease over time
- Cross-domain performance improves even though no single model was trained on all domains

### Phase 1: Complete Learning Loop (Future)

**Add:**
- Episodic memory with learnable retrieval
- Working memory with adaptive context management
- Full consolidation pipeline (abstraction formation, cross-validation)
- Three-tier memory integration

### Phase 2: Social Layer (Future)

**Add:**
- Full mentor-student training protocol with multiple pairs
- Knowledge archive with peer validation
- Peer debate mechanisms
- Specialization and synthesis roles
- Generational turnover with baseline preservation

### Phase 3: Dynamic Architecture + Meta-Learning (Future)

**Add:**
- Adaptive depth (early-exit heads)
- Adaptive width (sparse expert activation)
- Meta-learning controller for self-modification
- Architecture pruning/growth

### Phase 4: Production Prototype (Future)

**Setup:**
- ~50 agents in society
- 10+ knowledge domains
- Continuous operation with consolidation cycles
- 5+ generations completed

---

## 9. What This Framework Avoids

- **Scaling as primary strategy:** GENESIS is about learning efficiency, not parameter count
- **Next-token prediction as sole objective:** Prediction is one signal among many; uncertainty reduction is the primary objective
- **Static benchmarking:** Benchmarks should evolve as the system improves
- **Centralized control:** Society learns organically through curiosity, contradiction, and social dynamics
- **Treating coherence as sufficient:** Internal consistency without external grounding produces elegant nonsense
- **Assuming unbounded compute:** The framework must work within real constraints

---

## 10. Risks and Mitigations

### Risk 1: False Convergence (Local Minima)
The system converges to a coherent but wrong framework.
**Mitigation:** Devil's advocate agent with periodic rotation. Adversarial validation — deliberately generate edge cases to test beliefs.

### Risk 2: Archive Bloat
Knowledge archive grows without bound.
**Mitigation:** Periodic pruning. Abstractions not validated recently → cold storage. Actively contradicted abstractions → re-evaluation.

### Risk 3: Generational Collapse
New generations fail to learn from the archive.
**Mitigation:** Baseline preservation — new gen must match prior gen performance on held-out tasks before free exploration.

### Risk 4: Curiosity Death
Uncertainty map becomes fully resolved. No frontier left.
**Mitigation:** This means the architecture's capability is saturated. Meta-learning must introduce new domains or modify the architecture itself.

### Risk 5: Coherence-Over-Truth
System produces internally consistent but factually wrong beliefs.
**Mitigation:** External grounding interface, anchor truths in archive, anchor-verifier agent role, periodic reality-check against held-out ground truth.

### Risk 6: Tacit Knowledge Loss
Procedural skills encoded in weights are lost across generations.
**Mitigation:** Baseline preservation on procedural tasks. Optionally: transfer procedural LoRA adapters across generations.

---

## 11. Open Questions

1. **What's the optimal agent-to-domain ratio?** Too many specialists → fragmentation. Too few → no depth.
2. **When exactly should consolidation trigger?** Event-based (after N contradictions)? Schedule-based? Performance-based (when error rate plateaus)?
3. **What is the right "lifespan" for an agent?** Too short → can't develop deep knowledge. Too long → fossilized assumptions.
4. **Should the knowledge archive itself be learnable?** Could agents train on the archive directly?
5. **What happens at the limit?** What does a fully-converged system look like?
6. **How much external grounding is sufficient?** What's the minimum correction rate to prevent fiction?
7. **What knowledge is procedural vs. declarative?** Which skills require weight transfer across generations?
8. **At what compute threshold does the society outperform a single larger model?** 50×100M > 1×7B needs validation.

---

*This framework is a living document. It evolves as we learn what works and what doesn't. The goal is to converge on something that actually produces recursive improvement. The code in this repository is the first step — Phase 0 validation of the core hypothesis.*
