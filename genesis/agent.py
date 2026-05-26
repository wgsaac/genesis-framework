from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, PeftModel

from genesis.model import GenesisTransformer, GenesisConfig, GenesisOutput, count_parameters
from genesis.dataset import GenesisTokenizer


@dataclass
class AgentConfig:
    name: str
    domain: str
    model_config: Optional[GenesisConfig] = None
    lora_r: int = 16
    lora_alpha: int = 32
    learning_rate: float = 3e-4
    device: str = "cuda"
    lifespan: int = 10000


@dataclass
class Episode:
    input_ids: torch.Tensor
    input_mask: torch.Tensor
    target_ids: torch.Tensor
    target_mask: torch.Tensor
    domain: str
    subdomain: str
    answer: str
    success: bool
    confidence: float
    hidden_states: Optional[List[torch.Tensor]] = None
    mentor_hidden_states: Optional[List[torch.Tensor]] = None
    loss: float = 0.0
    surprise: float = 0.0


class GenesisAgent:
    def __init__(self, config: AgentConfig, tokenizer: Optional[GenesisTokenizer] = None):
        self.config = config
        self.tokenizer = tokenizer or GenesisTokenizer()
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")

        model_config = config.model_config or GenesisConfig()
        self.base_model = GenesisTransformer(model_config).to(self.device)

        self._setup_lora()

        self.optimizer = torch.optim.AdamW(
            [p for n, p in self.model.named_parameters() if p.requires_grad],
            lr=config.learning_rate,
            weight_decay=0.01,
        )

        self.episodic_memory: List[Episode] = []
        self.episode_counter = 0
        self.total_interactions = 0
        self.correct_count = 0

        self.confidence_history: List[float] = []

        print(f"  [{config.name}] Created agent for {config.domain} domain — {count_parameters(self.model):,} trainable params")

    def _setup_lora(self):
        lora_config = LoraConfig(
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "w1", "w2", "w3"],
            lora_dropout=0.1,
            bias="none",
        )
        self.model = get_peft_model(self.base_model, lora_config)

    def get_lora_state(self) -> Dict[str, torch.Tensor]:
        return {k: v.clone().detach() for k, v in self.model.state_dict().items() if "lora" in k}

    def load_lora_state(self, state: Dict[str, torch.Tensor]):
        current_state = self.model.state_dict()
        for k, v in state.items():
            if k in current_state:
                current_state[k].copy_(v)
        missing = len(state) - sum(1 for k in state if k in current_state)
        if missing:
            print(f"  [{self.config.name}] {missing} keys not found during LoRA state load")

    def merge_lora(self):
        if isinstance(self.model, PeftModel):
            self.base_model = self.model.merge_and_unload()
            self.base_model = self.base_model.to(self.device)
            self._setup_lora()

    def generate(self, input_text: str, max_new_tokens: int = 128, temperature: float = 0.7) -> Tuple[str, GenesisOutput]:
        self.model.eval()
        with torch.no_grad():
            encoded = self.tokenizer(input_text, max_length=self.base_model.config.max_seq_len - max_new_tokens)
            input_ids = encoded["input_ids"].to(self.device)
            attention_mask = encoded["attention_mask"].to(self.device) if "attention_mask" in encoded else None

            generated = input_ids.clone()
            prompt_len = input_ids.shape[1]

            for _ in range(max_new_tokens):
                if generated.shape[1] > self.base_model.config.max_seq_len:
                    generated = generated[:, -self.base_model.config.max_seq_len:]

                output: GenesisOutput = self.base_model(generated)

                if temperature > 0:
                    logits = output.logits[:, -1, :] / temperature
                    probs = F.softmax(logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                else:
                    next_token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)

                generated = torch.cat([generated, next_token], dim=-1)

                if next_token.item() == 0:
                    break

            full_text = self.tokenizer.decode(generated[0, prompt_len:].tolist())
            return full_text, output

    def check_answer(self, predicted: str, expected: str) -> Tuple[bool, float]:
        pred_clean = predicted.strip().lower().replace(" ", "")
        exp_clean = expected.strip().lower().replace(" ", "")
        if pred_clean == exp_clean or exp_clean in pred_clean:
            return True, 1.0
        exact_match = int(pred_clean == exp_clean)
        partial = 0.5 if len(set(pred_clean.split()) & set(exp_clean.split())) > 0 else 0.0
        confidence = max(exact_match, partial)
        return confidence >= 0.5, confidence

    def compute_surprise(self, loss: float, confidence_history: List[float]) -> float:
        if not confidence_history:
            return loss
        avg_confidence = sum(confidence_history[-20:]) / min(20, len(confidence_history))
        expected_loss = (1.0 - avg_confidence) * 3.0
        return max(0.0, loss - expected_loss)

    def solve(
        self,
        problem: Dict,
        mentor_hidden_states: Optional[List[torch.Tensor]] = None,
    ) -> Episode:
        self.model.eval()
        with torch.no_grad():
            input_ids = problem["input_ids"].to(self.device)
            target_ids = problem["target_ids"].to(self.device)

            output: GenesisOutput = self.base_model(input_ids, return_hidden_states=True)

            loss = F.cross_entropy(
                output.logits.view(-1, output.logits.size(-1)),
                target_ids.view(-1),
                ignore_index=0,
            ).item()

            generated, gen_output = self.generate(
                problem["metadata"]["domain"][0] if "metadata" in problem else "",
                max_new_tokens=64,
                temperature=0.3,
            )

            success, confidence = self.check_answer(generated, problem["metadata"]["answer"][0] if "metadata" in problem else "")
            surprise = self.compute_surprise(loss, self.confidence_history)

        episode = Episode(
            input_ids=input_ids.cpu(),
            input_mask=torch.ones_like(input_ids).cpu(),
            target_ids=target_ids.cpu(),
            target_mask=torch.ones_like(target_ids).cpu(),
            domain=problem["metadata"]["domain"][0] if "metadata" in problem else "unknown",
            subdomain=problem["metadata"]["subdomain"][0] if "metadata" in problem else "unknown",
            answer=problem["metadata"]["answer"][0] if "metadata" in problem else "",
            success=success,
            confidence=confidence,
            hidden_states=[h.cpu() for h in output.hidden_states] if output.hidden_states else None,
            mentor_hidden_states=[h.cpu() for h in mentor_hidden_states] if mentor_hidden_states else None,
            loss=loss,
            surprise=surprise,
        )

        self.episodic_memory.append(episode)
        self.episode_counter += 1
        self.total_interactions += 1
        self.confidence_history.append(confidence)
        if success:
            self.correct_count += 1

        self.episodic_memory = self.episodic_memory[-2000:]

        return episode

    def train_on_episode(self, episode: Episode, mentor_hidden_states: Optional[List[torch.Tensor]] = None) -> float:
        self.model.train()
        self.optimizer.zero_grad()

        input_ids = episode.input_ids.to(self.device)
        target_ids = episode.target_ids.to(self.device)

        output: GenesisOutput = self.base_model(input_ids, return_hidden_states=True)

        task_loss = F.cross_entropy(
            output.logits.view(-1, output.logits.size(-1)),
            target_ids.view(-1),
            ignore_index=0,
        )

        divergence_loss = torch.tensor(0.0, device=self.device)
        if mentor_hidden_states is not None and output.hidden_states:
            for student_h, mentor_h in zip(output.hidden_states, mentor_hidden_states):
                mentor_h = mentor_h.to(self.device)
                divergence_loss += F.mse_loss(student_h, mentor_h)

        total_loss = task_loss + 0.1 * divergence_loss
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in self.model.parameters() if p.requires_grad],
            max_norm=1.0,
        )
        self.optimizer.step()

        return task_loss.item()

    def train_on_divergence(self, episode: Episode) -> float:
        self.model.train()
        self.optimizer.zero_grad()

        input_ids = episode.input_ids.to(self.device)
        target_ids = episode.target_ids.to(self.device)

        output: GenesisOutput = self.base_model(input_ids, return_hidden_states=True)

        task_loss = F.cross_entropy(
            output.logits.view(-1, output.logits.size(-1)),
            target_ids.view(-1),
            ignore_index=0,
        )

        divergence_loss = torch.tensor(0.0, device=self.device)
        if episode.hidden_states and episode.mentor_hidden_states:
            for student_h, mentor_h in zip(output.hidden_states, episode.mentor_hidden_states):
                mentor_h = mentor_h.to(self.device)
                diff = student_h - mentor_h
                mask = (diff.abs() > 0.1).float()
                divergence_loss += (F.mse_loss(student_h, mentor_h, reduction='none') * mask).mean()

        total_loss = task_loss + 0.5 * divergence_loss
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in self.model.parameters() if p.requires_grad],
            max_norm=1.0,
        )
        self.optimizer.step()

        return task_loss.item()

    def get_accuracy(self) -> float:
        if self.total_interactions == 0:
            return 0.0
        return self.correct_count / self.total_interactions

    def get_recent_surprise(self, n: int = 50) -> float:
        recent = self.episodic_memory[-n:]
        if not recent:
            return 0.0
        return sum(e.surprise for e in recent) / len(recent)

    def get_hidden_states(self, input_ids: torch.Tensor) -> List[torch.Tensor]:
        self.model.eval()
        with torch.no_grad():
            output: GenesisOutput = self.base_model(input_ids.to(self.device), return_hidden_states=True)
            return [h.cpu() for h in output.hidden_states] if output.hidden_states else []

    def save(self, path: str):
        torch.save({
            "base_model": self.base_model.state_dict(),
            "lora_state": self.get_lora_state(),
            "optimizer": self.optimizer.state_dict(),
            "episodes": self.episodic_memory[-1000:],
            "config": self.config,
        }, path)

    def load(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        self.base_model.load_state_dict(checkpoint["base_model"])
        if "lora_state" in checkpoint:
            self.load_lora_state(checkpoint["lora_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.episodic_memory = checkpoint.get("episodes", [])


def create_agent(name: str, domain: str, device: str = "cuda") -> GenesisAgent:
    config = AgentConfig(
        name=name, domain=domain,
        model_config=GenesisConfig(),
        device=device,
    )
    return GenesisAgent(config)
