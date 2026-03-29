"""Instruction fine-tuning for MicroGPT.

Takes a pre-trained model and fine-tunes it on instruction/response pairs
so it learns to follow a question-answer format instead of just generating
text continuations.

Usage:
    python instruction_tune.py --data ./data/instructions.json
    python instruction_tune.py --data ./data/instructions.json --epochs 30 --lr 1e-5

The instruction data file should be a JSON file with this format:

    [
        {
            "instruction": "What is Python?",
            "response": "Python is a high-level programming language..."
        },
        {
            "instruction": "Explain gravity.",
            "response": "Gravity is a fundamental force..."
        }
    ]

Optionally, entries can include a "context" field for additional context:

    [
        {
            "instruction": "Summarize the following text.",
            "context": "The quick brown fox jumped over the lazy dog...",
            "response": "A fox jumped over a dog."
        }
    ]
"""

import argparse
import json
import logging
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from config import Config, InstructionTuningConfig, ModelConfig
from model import MicroGPT
from tokenizer import BPETokenizer
from generate import generate

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# Chat template formatting
# ----------------------------------------------------------------------


def format_instruction(
    instruction: str,
    response: str,
    context: Optional[str] = None,
    user_token: str = "<|user|>",
    assistant_token: str = "<|assistant|>",
    end_turn_token: str = "<|end|>",
) -> str:
    """Format an instruction/response pair using the chat template.

    Template:
        <|user|> {instruction} <|end|>
        <|assistant|> {response} <|end|>

    With context:
        <|user|> {instruction}
        Context: {context} <|end|>
        <|assistant|> {response} <|end|>
    """
    parts = [user_token, " "]
    parts.append(instruction.strip())
    if context:
        parts.append(f"\nContext: {context.strip()}")
    parts.append(f" {end_turn_token}\n")
    parts.append(f"{assistant_token} {response.strip()} {end_turn_token}")
    return "".join(parts)


def format_prompt(
    instruction: str,
    context: Optional[str] = None,
    user_token: str = "<|user|>",
    assistant_token: str = "<|assistant|>",
    end_turn_token: str = "<|end|>",
) -> str:
    """Format a user prompt for inference (no response yet)."""
    parts = [user_token, " "]
    parts.append(instruction.strip())
    if context:
        parts.append(f"\nContext: {context.strip()}")
    parts.append(f" {end_turn_token}\n")
    parts.append(f"{assistant_token} ")
    return "".join(parts)


# ----------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------


def load_instruction_data(path: str) -> List[Dict[str, str]]:
    """Load instruction data from a JSON file."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Instruction data not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Instruction data must be a JSON array of objects.")

    # Validate entries
    valid = []
    for i, entry in enumerate(data):
        if "instruction" not in entry or "response" not in entry:
            logger.warning(
                "Skipping entry %d: missing 'instruction' or 'response' field.", i
            )
            continue
        if not entry["instruction"].strip() or not entry["response"].strip():
            logger.warning("Skipping entry %d: empty instruction or response.", i)
            continue
        valid.append(entry)

    if not valid:
        raise ValueError("No valid instruction/response pairs found.")

    logger.info("Loaded %d instruction/response pairs from %s", len(valid), path)
    return valid


class InstructionDataset(Dataset):
    """Dataset for instruction fine-tuning.

    Each sample is a formatted instruction/response pair, tokenized and
    padded/truncated to a fixed length. The loss is computed on the full
    sequence (both instruction and response tokens).
    """

    def __init__(
        self,
        data: List[Dict[str, str]],
        tokenizer: BPETokenizer,
        max_length: int,
        instruct_cfg: InstructionTuningConfig,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.instruct_cfg = instruct_cfg
        self.samples: List[Tuple[torch.Tensor, torch.Tensor]] = []

        skipped = 0
        for entry in data:
            formatted = format_instruction(
                instruction=entry["instruction"],
                response=entry["response"],
                context=entry.get("context"),
                user_token=instruct_cfg.user_token,
                assistant_token=instruct_cfg.assistant_token,
                end_turn_token=instruct_cfg.end_turn_token,
            )

            token_ids = tokenizer.encode(formatted, add_special=True)

            # Truncate if too long
            if len(token_ids) > max_length + 1:
                token_ids = token_ids[: max_length + 1]
                skipped += 1

            # Pad if too short
            if len(token_ids) < max_length + 1:
                pad_len = max_length + 1 - len(token_ids)
                token_ids = token_ids + [0] * pad_len  # PAD = 0

            ids = torch.tensor(token_ids, dtype=torch.long)
            input_ids = ids[:-1]  # (max_length,)
            targets = ids[1:]  # (max_length,)
            self.samples.append((input_ids, targets))

        if skipped:
            logger.warning(
                "%d samples were truncated to max_length=%d", skipped, max_length
            )
        logger.info(
            "InstructionDataset: %d samples, max_length=%d",
            len(self.samples),
            max_length,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.samples[idx]


# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------


def get_device() -> torch.device:
    """Auto-detect the best available device."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info("Using CUDA: %s", torch.cuda.get_device_name(0))
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        logger.info("Using Apple MPS")
    else:
        device = torch.device("cpu")
        logger.info("Using CPU")
    return device


def get_lr(
    step: int,
    warmup_steps: int,
    total_steps: int,
    max_lr: float,
    min_lr: float = 1e-7,
) -> float:
    """Cosine annealing with linear warmup."""
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(
    model: MicroGPT,
    val_loader: DataLoader,
    device: torch.device,
) -> float:
    """Compute average validation loss."""
    model.eval()
    total_loss = 0.0
    count = 0
    for input_ids, targets in val_loader:
        input_ids = input_ids.to(device)
        targets = targets.to(device)
        _, loss = model(input_ids, targets)
        total_loss += loss.item()
        count += 1
    model.train()
    return total_loss / max(count, 1)


def instruction_tune(config: Config, data_path: str) -> None:
    """Fine-tune a pre-trained model on instruction data."""
    device = get_device()
    config.paths.ensure_dirs()
    icfg = config.instruction

    # ---- Load tokenizer ----
    if not os.path.exists(config.paths.tokenizer_path):
        logger.error(
            "Tokenizer not found at %s. Run ingest.py first.",
            config.paths.tokenizer_path,
        )
        sys.exit(1)

    tokenizer = BPETokenizer()
    tokenizer.load(config.paths.tokenizer_path)

    # ---- Load pre-trained model ----
    model_path = config.paths.best_model_path
    if not os.path.exists(model_path):
        model_path = config.paths.final_model_path
    if not os.path.exists(model_path):
        logger.error(
            "No pre-trained model found. Run train.py first.\n"
            "  python train.py --size small"
        )
        sys.exit(1)

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model_cfg_dict = checkpoint["model_config"]
    model_cfg = ModelConfig(**model_cfg_dict)
    config.model = model_cfg

    model = MicroGPT(model_cfg).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    logger.info("Pre-trained model loaded from %s", model_path)
    model.count_parameters(verbose=True)

    # ---- Load instruction data ----
    try:
        raw_data = load_instruction_data(data_path)
    except (FileNotFoundError, ValueError) as exc:
        logger.error(str(exc))
        sys.exit(1)

    # ---- Create datasets ----
    max_length = icfg.max_seq_length if icfg.max_seq_length > 0 else model_cfg.context_length

    # Train/val split
    split_idx = int(len(raw_data) * (1 - icfg.val_split))
    train_data = raw_data[:split_idx]
    val_data = raw_data[split_idx:] if split_idx < len(raw_data) else raw_data[-1:]

    logger.info(
        "Instruction data split: %d train, %d val",
        len(train_data),
        len(val_data),
    )

    train_ds = InstructionDataset(train_data, tokenizer, max_length, icfg)
    val_ds = InstructionDataset(val_data, tokenizer, max_length, icfg)

    train_loader = DataLoader(
        train_ds,
        batch_size=icfg.batch_size,
        shuffle=True,
        drop_last=True if len(train_ds) > icfg.batch_size else False,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=icfg.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )

    # ---- Optimizer ----
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            if param.dim() >= 2:
                decay_params.append(param)
            else:
                no_decay_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": icfg.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=icfg.learning_rate,
        betas=(0.9, 0.95),
    )

    # ---- LR schedule ----
    steps_per_epoch = max(len(train_loader), 1)
    total_steps = steps_per_epoch * icfg.epochs
    warmup_steps = int(total_steps * icfg.warmup_ratio)
    logger.info(
        "Steps/epoch: %d | Total steps: %d | Warmup steps: %d",
        steps_per_epoch,
        total_steps,
        warmup_steps,
    )

    # ---- Mixed precision ----
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    amp_dtype = torch.float16 if use_amp else torch.float32

    # ---- Training ----
    best_val_loss = float("inf")
    patience_counter = 0
    global_step = 0

    logger.info("Starting instruction fine-tuning...")
    for epoch in range(1, icfg.epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_tokens = 0
        t0 = time.time()

        for batch_idx, (input_ids, targets) in enumerate(train_loader):
            input_ids = input_ids.to(device)
            targets = targets.to(device)

            # Update learning rate
            lr = get_lr(
                global_step, warmup_steps, total_steps, icfg.learning_rate
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            # Forward + backward
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                _, loss = model(input_ids, targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), icfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

            epoch_loss += loss.item()
            epoch_tokens += input_ids.numel()
            global_step += 1

        # ---- Epoch stats ----
        dt = time.time() - t0
        avg_train_loss = epoch_loss / steps_per_epoch
        tokens_per_sec = epoch_tokens / dt if dt > 0 else 0
        val_loss = evaluate(model, val_loader, device)

        logger.info(
            "Epoch %3d/%d | train_loss=%.4f | val_loss=%.4f | "
            "lr=%.2e | %.0f tok/s | %.1fs",
            epoch,
            icfg.epochs,
            avg_train_loss,
            val_loss,
            lr,
            tokens_per_sec,
            dt,
        )

        # ---- Checkpointing ----
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            _save_instruct_checkpoint(
                model, optimizer, epoch, global_step,
                avg_train_loss, val_loss, config,
                config.paths.instruct_model_path,
            )
        else:
            patience_counter += 1

        if epoch % icfg.checkpoint_every == 0:
            ckpt_path = os.path.join(
                config.paths.model_dir, f"model_instruct_epoch{epoch}.pt"
            )
            _save_instruct_checkpoint(
                model, optimizer, epoch, global_step,
                avg_train_loss, val_loss, config, ckpt_path,
            )

        # ---- Early stopping ----
        if patience_counter >= icfg.early_stop_patience:
            logger.info(
                "Early stopping: val_loss did not improve for %d epochs.",
                icfg.early_stop_patience,
            )
            break

    # ---- Save final ----
    _save_instruct_checkpoint(
        model, optimizer, epoch, global_step,
        avg_train_loss, val_loss, config,
        config.paths.instruct_model_path,
    )

    # ---- Sanity check: generate from an instruction ----
    logger.info("Generating sample response...")
    model.eval()
    sample_prompt = format_prompt(
        "What can you tell me?",
        user_token=icfg.user_token,
        assistant_token=icfg.assistant_token,
        end_turn_token=icfg.end_turn_token,
    )
    sample = generate(
        model, tokenizer, prompt=sample_prompt, max_new_tokens=150,
        temperature=0.7, top_k=40, top_p=0.9, device=device,
    )
    # Clean up: stop at end_turn_token if present
    if icfg.end_turn_token in sample:
        sample = sample[: sample.index(icfg.end_turn_token)]

    print("\n" + "=" * 50)
    print("  SAMPLE (Instruction-Tuned)")
    print("=" * 50)
    print(f"  Prompt: What can you tell me?")
    print(f"  Response: {sample.strip()}")
    print("=" * 50 + "\n")

    logger.info(
        "Instruction tuning complete. Best val_loss: %.4f", best_val_loss
    )
    logger.info("Model saved to: %s", config.paths.instruct_model_path)


def _save_instruct_checkpoint(
    model: MicroGPT,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    step: int,
    train_loss: float,
    val_loss: float,
    config: Config,
    path: str,
) -> None:
    """Save an instruction-tuning checkpoint."""
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "step": step,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "is_instruct": True,
            "model_config": {
                "n_layers": config.model.n_layers,
                "n_heads": config.model.n_heads,
                "d_model": config.model.d_model,
                "d_ff": config.model.d_ff,
                "context_length": config.model.context_length,
                "dropout": config.model.dropout,
                "vocab_size": config.model.vocab_size,
                "bias": config.model.bias,
                "use_rope": config.model.use_rope,
                "rope_theta": config.model.rope_theta,
            },
            "instruct_config": {
                "user_token": config.instruction.user_token,
                "assistant_token": config.instruction.assistant_token,
                "end_turn_token": config.instruction.end_turn_token,
            },
        },
        path,
    )
    logger.info("Instruction checkpoint saved to %s", path)


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune MicroGPT on instruction/response pairs."
    )
    parser.add_argument(
        "--data",
        type=str,
        default="./data/instructions.json",
        help="Path to instruction data JSON file (default: ./data/instructions.json)",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    args = parser.parse_args()

    config = Config.small()

    # Override with CLI args
    if args.epochs is not None:
        config.instruction.epochs = args.epochs
    if args.batch_size is not None:
        config.instruction.batch_size = args.batch_size
    if args.lr is not None:
        config.instruction.learning_rate = args.lr

    instruction_tune(config, args.data)


if __name__ == "__main__":
    main()
