"""Text generation with multiple sampling strategies.

Supports greedy, temperature, top-k, top-p (nucleus), and repetition penalty.
"""

import logging
from typing import Optional

import torch
import torch.nn.functional as F

from model import MicroGPT
from tokenizer import BOS_TOKEN, BPETokenizer

logger = logging.getLogger(__name__)


def _apply_repetition_penalty(
    logits: torch.Tensor,
    generated_ids: list[int],
    penalty: float,
) -> torch.Tensor:
    """Penalize tokens that have already been generated."""
    if penalty == 1.0 or not generated_ids:
        return logits
    unique_ids = set(generated_ids)
    for token_id in unique_ids:
        if logits[token_id] > 0:
            logits[token_id] /= penalty
        else:
            logits[token_id] *= penalty
    return logits


def _top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Zero out all logits except the top-k."""
    if k <= 0 or k >= logits.size(-1):
        return logits
    values, _ = torch.topk(logits, k)
    min_val = values[-1]
    logits[logits < min_val] = float("-inf")
    return logits


def _top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Nucleus sampling: keep smallest set of tokens with cumulative prob >= p."""
    if p >= 1.0:
        return logits
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

    # Find cutoff index
    cutoff_mask = cumulative_probs - F.softmax(sorted_logits, dim=-1) >= p
    sorted_logits[cutoff_mask] = float("-inf")

    # Scatter back to original order
    logits.scatter_(0, sorted_indices, sorted_logits)
    return logits


@torch.no_grad()
def generate(
    model: MicroGPT,
    tokenizer: BPETokenizer,
    prompt: str = "",
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
    device: Optional[torch.device] = None,
) -> str:
    """Generate text from a prompt.

    Args:
        model: Trained MicroGPT model.
        tokenizer: Trained BPE tokenizer.
        prompt: Input text. If empty, starts with <BOS>.
        max_new_tokens: Maximum number of tokens to generate.
        temperature: Sampling temperature (0 = greedy, higher = more random).
        top_k: Top-k filtering (0 = disabled).
        top_p: Nucleus sampling threshold (1.0 = disabled).
        repetition_penalty: Penalty for repeated tokens (1.0 = disabled).
        device: Device to run on.

    Returns:
        Generated text string.
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    ctx_len = model.cfg.context_length

    # Encode prompt
    if prompt.strip():
        input_ids = tokenizer.encode(prompt, add_special=True)
    else:
        input_ids = [tokenizer.token_to_id[BOS_TOKEN]]

    # Truncate from left if prompt exceeds context length
    if len(input_ids) > ctx_len:
        input_ids = input_ids[-ctx_len:]
        logger.warning(
            "Prompt truncated to last %d tokens to fit context window.", ctx_len
        )

    generated = list(input_ids)
    ids_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)

    eos_id = tokenizer.token_to_id.get("<EOS>", None)

    for _ in range(max_new_tokens):
        # Crop to context length
        if ids_tensor.size(1) > ctx_len:
            ids_tensor = ids_tensor[:, -ctx_len:]

        logits, _ = model(ids_tensor)
        logits = logits[0, -1, :]  # Last position logits

        # Apply repetition penalty
        logits = _apply_repetition_penalty(logits, generated, repetition_penalty)

        if temperature <= 0:
            # Greedy
            next_id = logits.argmax().item()
        else:
            logits = logits / temperature
            logits = _top_k_filter(logits, top_k)
            logits = _top_p_filter(logits, top_p)
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1).item()

        # Stop on EOS
        if eos_id is not None and next_id == eos_id:
            break

        generated.append(next_id)
        next_tensor = torch.tensor([[next_id]], dtype=torch.long, device=device)
        ids_tensor = torch.cat([ids_tensor, next_tensor], dim=1)

    # Decode only the newly generated tokens
    new_tokens = generated[len(input_ids):]
    return tokenizer.decode(new_tokens)
