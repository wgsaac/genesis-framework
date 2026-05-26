import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


@dataclass
class GenesisConfig:
    vocab_size: int = 50257
    hidden_size: int = 512
    num_layers: int = 8
    num_heads: int = 8
    max_seq_len: int = 1024
    ff_multiplier: int = 4
    dropout: float = 0.1
    use_flash: bool = True
    num_experts: int = 1
    experts_per_token: int = 1
    early_exit_layers: Tuple[int, ...] = (4, 6)
    confidence_threshold: float = 0.9


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def precompute_rope_freqs(dim: int, seq_len: int, theta: float = 10000.0) -> torch.Tensor:
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    t = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def apply_rope(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    x_complex = torch.view_as_complex(x.reshape(*x.shape[:-1], -1, 2))
    freqs = freqs[: x_complex.shape[-2]].unsqueeze(0).unsqueeze(0)
    x_rotated = x_complex * freqs
    return torch.view_as_real(x_rotated).flatten(-2)


class Attention(nn.Module):
    def __init__(self, config: GenesisConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = config.hidden_size // config.num_heads
        self.dropout = config.dropout

        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

        if config.use_flash:
            try:
                from torch.nn.attention import SDPBackend, sdpa_kernel
                self._sdpa_kernel = sdpa_kernel
                self._sdpa_backend = [SDPBackend.FLASH_ATTENTION]
                self._use_sdpa = True
            except (ImportError, AttributeError):
                self._use_sdpa = False
        else:
            self._use_sdpa = False

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        rope_freqs: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, C = x.shape

        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(B, T, self.num_heads, self.head_dim)
        v = self.v_proj(x).view(B, T, self.num_heads, self.head_dim)

        if rope_freqs is not None:
            q = apply_rope(q, rope_freqs)
            k = apply_rope(k, rope_freqs)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self._use_sdpa and mask is None:
            with self._sdpa_kernel(self._sdpa_backend):
                attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True)
        else:
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0, is_causal=(mask is None))

        attn_out = attn_out.transpose(1, 2).reshape(B, T, C)
        return self.o_proj(attn_out)


class Router(nn.Module):
    def __init__(self, config: GenesisConfig):
        super().__init__()
        self.num_experts = config.num_experts
        self.experts_per_token = min(config.experts_per_token, config.num_experts)
        if config.num_experts == 1:
            return
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.num_experts == 1:
            return torch.ones(*x.shape[:-1], 1, device=x.device) / 1.0, torch.zeros(*x.shape[:-1], device=x.device, dtype=torch.long)
        logits = self.gate(x)
        scores = F.softmax(logits, dim=-1)
        top_k_scores, top_k_indices = torch.topk(scores, self.experts_per_token, dim=-1)
        weights = top_k_scores / top_k_scores.sum(dim=-1, keepdim=True)
        return weights, top_k_indices


class MoEFeedForward(nn.Module):
    def __init__(self, config: GenesisConfig):
        super().__init__()
        self.config = config
        self.num_experts = config.num_experts
        inner_dim = config.hidden_size * config.ff_multiplier

        if config.num_experts == 1:
            self.w1 = nn.Linear(config.hidden_size, inner_dim, bias=False)
            self.w2 = nn.Linear(inner_dim, config.hidden_size, bias=False)
            self.w3 = nn.Linear(config.hidden_size, inner_dim, bias=False)
        else:
            self.w1 = nn.ModuleList([nn.Linear(config.hidden_size, inner_dim, bias=False) for _ in range(config.num_experts)])
            self.w2 = nn.ModuleList([nn.Linear(inner_dim, config.hidden_size, bias=False) for _ in range(config.num_experts)])
            self.w3 = nn.ModuleList([nn.Linear(config.hidden_size, inner_dim, bias=False) for _ in range(config.num_experts)])

        self.router = Router(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.num_experts == 1:
            return self.w2(F.silu(self.w1(x)) * self.w3(x))

        B, T, C = x.shape
        weights, indices = self.router(x)
        out = torch.zeros_like(x)

        for expert_idx in range(self.num_experts):
            expert_mask = (indices == expert_idx).any(dim=-1)
            if not expert_mask.any():
                continue
            expert_tokens = x[expert_mask]
            expert_out = self.w2[expert_idx](F.silu(self.w1[expert_idx](expert_tokens)) * self.w3[expert_idx](expert_tokens))

            token_weights = weights[expert_mask]
            token_weight_for_expert = token_weights[(indices[expert_mask] == expert_idx)].view(-1, 1)
            out[expert_mask] += expert_out * token_weight_for_expert

        return out


class TransformerBlock(nn.Module):
    def __init__(self, config: GenesisConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.attn_norm = RMSNorm(config.hidden_size)
        self.attn = Attention(config)
        self.ffn_norm = RMSNorm(config.hidden_size)
        self.ffn = MoEFeedForward(config)
        self.confidence_head = nn.Linear(config.hidden_size, 1) if layer_idx in config.early_exit_layers else None

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        rope_freqs: Optional[torch.Tensor] = None,
        return_hidden: bool = False,
    ):
        x = x + self.attn(self.attn_norm(x), mask, rope_freqs)
        x = x + self.ffn(self.ffn_norm(x))

        confidence = None
        if self.confidence_head is not None:
            confidence = torch.sigmoid(self.confidence_head(self.attn_norm(x)).squeeze(-1).mean(dim=-1))

        if return_hidden:
            return x, confidence
        return x


class GenesisTransformer(nn.Module):
    def __init__(self, config: GenesisConfig):
        super().__init__()
        self.config = config

        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.blocks = nn.ModuleList([TransformerBlock(config, i) for i in range(config.num_layers)])
        self.final_norm = RMSNorm(config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        self.token_embedding.weight = self.lm_head.weight

        rope_freqs = precompute_rope_freqs(config.hidden_size // config.num_heads, config.max_seq_len * 2)
        self.register_buffer("rope_freqs", rope_freqs, persistent=False)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02 / math.sqrt(2 * self.config.num_layers))
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        early_exit: bool = False,
        return_hidden_states: bool = False,
        return_confidence: bool = False,
    ):
        B, T = input_ids.shape
        x = self.token_embedding(input_ids)

        if attention_mask is not None:
            causal_mask = attention_mask[:, None, None, :].expand(-1, 1, T, -1)
            causal_mask = causal_mask.masked_fill(causal_mask == 0, float("-inf"))
        else:
            causal_mask = None

        all_hidden_states = [] if return_hidden_states else None
        all_confidence = [] if return_confidence else None

        for block in self.blocks:
            x, confidence = block(x, causal_mask, self.rope_freqs, return_hidden=True)

            if all_hidden_states is not None:
                all_hidden_states.append(x)

            if all_confidence is not None and confidence is not None:
                all_confidence.append(confidence)

            if early_exit and confidence is not None and confidence.mean() > self.config.confidence_threshold:
                x = self.final_norm(x)
                logits = self.lm_head(x)
                return GenesisOutput(logits=logits, hidden_states=all_hidden_states, confidence=all_confidence, exit_layer=block.layer_idx)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        return GenesisOutput(logits=logits, hidden_states=all_hidden_states, confidence=all_confidence, exit_layer=self.config.num_layers - 1)


@dataclass
class GenesisOutput:
    logits: torch.Tensor
    hidden_states: Optional[list] = None
    confidence: Optional[list] = None
    exit_layer: Optional[int] = None

    @property
    def last_hidden_state(self) -> torch.Tensor:
        if self.hidden_states:
            return self.hidden_states[-1]
        return self.logits


def create_model(config: Optional[GenesisConfig] = None, **kwargs) -> GenesisTransformer:
    if config is None:
        config = GenesisConfig(**kwargs)
    return GenesisTransformer(config)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_laptop4090_config(small: bool = False) -> GenesisConfig:
    if small:
        return GenesisConfig(
            hidden_size=384,
            num_layers=6,
            num_heads=6,
            max_seq_len=512,
            ff_multiplier=4,
            dropout=0.1,
            early_exit_layers=(3, 5),
        )
    return GenesisConfig(
        hidden_size=512,
        num_layers=8,
        num_heads=8,
        max_seq_len=1024,
        ff_multiplier=4,
        dropout=0.1,
        early_exit_layers=(4, 6),
    )
