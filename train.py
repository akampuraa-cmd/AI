"""Training loop for MicroGPT with checkpointing, mixed precision, and LR scheduling.

Usage:
    python train.py --size small --epochs 50 --batch-size 32 --lr 3e-4
    python train.py --size medium --epochs 100 --batch-size 16 --lr 1e-4
"""

import argparse
import logging
import math
import os
import sys
import time
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import Config
from dataset import create_datasets
from generate import generate
from model import MicroGPT
from tokenizer import BPETokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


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
    min_lr: float = 1e-6,
) -> float:
    """Cosine annealing with linear warmup."""
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


def save_checkpoint(
    model: MicroGPT,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    step: int,
    train_loss: float,
    val_loss: float,
    config: Config,
    path: str,
) -> None:
    """Save a training checkpoint."""
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "step": step,
            "train_loss": train_loss,
            "val_loss": val_loss,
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
        },
        path,
    )
    logger.info("Checkpoint saved to %s", path)


def load_checkpoint(
    path: str, device: torch.device
) -> dict:
    """Load a training checkpoint."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    logger.info("Checkpoint loaded from %s (epoch %d)", path, checkpoint["epoch"])
    return checkpoint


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


def train(config: Config) -> None:
    """Main training loop."""
    device = get_device()
    config.paths.ensure_dirs()

    # ---- Load tokenizer ----
    if not os.path.exists(config.paths.tokenizer_path):
        logger.error(
            "Tokenizer not found at %s. Run ingest.py first.",
            config.paths.tokenizer_path,
        )
        sys.exit(1)

    tokenizer = BPETokenizer()
    tokenizer.load(config.paths.tokenizer_path)
    config.model.vocab_size = tokenizer.vocab_size

    # ---- Load corpus ----
    if not os.path.exists(config.paths.corpus_path):
        logger.error(
            "Corpus not found at %s. Run ingest.py first.",
            config.paths.corpus_path,
        )
        sys.exit(1)

    with open(config.paths.corpus_path, "r", encoding="utf-8") as f:
        corpus = f.read()

    token_ids = tokenizer.encode(corpus, add_special=False)
    logger.info("Corpus: %d tokens", len(token_ids))

    # ---- Create datasets ----
    train_ds, val_ds = create_datasets(
        token_ids,
        config.model.context_length,
        val_split=config.training.val_split,
        stride_divisor=config.training.stride_divisor,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=config.training.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.training.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )

    # ---- Build model ----
    model = MicroGPT.from_config(config).to(device)
    model.count_parameters(verbose=True)

    # ---- Optimizer ----
    # Separate weight-decay and no-decay parameter groups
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
            {"params": decay_params, "weight_decay": config.training.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=config.training.learning_rate,
        betas=(0.9, 0.95),
    )

    # ---- LR schedule ----
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * config.training.epochs
    warmup_steps = int(total_steps * config.training.warmup_ratio)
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

    logger.info("Starting training (RoPE=%s)...", config.model.use_rope)
    for epoch in range(1, config.training.epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_tokens = 0
        t0 = time.time()

        for batch_idx, (input_ids, targets) in enumerate(train_loader):
            input_ids = input_ids.to(device)
            targets = targets.to(device)

            # Update learning rate
            lr = get_lr(
                global_step, warmup_steps, total_steps,
                config.training.learning_rate,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            # Forward + backward
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                _, loss = model(input_ids, targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(
                model.parameters(), config.training.grad_clip
            )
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
            config.training.epochs,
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
            save_checkpoint(
                model, optimizer, epoch, global_step,
                avg_train_loss, val_loss, config,
                config.paths.best_model_path,
            )
        else:
            patience_counter += 1

        if epoch % config.training.checkpoint_every == 0:
            ckpt_path = os.path.join(
                config.paths.model_dir, f"model_epoch{epoch}.pt"
            )
            save_checkpoint(
                model, optimizer, epoch, global_step,
                avg_train_loss, val_loss, config, ckpt_path,
            )

        # ---- Early stopping ----
        if patience_counter >= config.training.early_stop_patience:
            logger.info(
                "Early stopping: val_loss did not improve for %d epochs.",
                config.training.early_stop_patience,
            )
            break

    # ---- Save final model ----
    save_checkpoint(
        model, optimizer, epoch, global_step,
        avg_train_loss, val_loss, config,
        config.paths.final_model_path,
    )

    # ---- Sanity check: generate sample ----
    logger.info("Generating sample text...")
    model.eval()
    sample = generate(
        model, tokenizer, prompt="The", max_new_tokens=200,
        temperature=0.8, top_k=40, top_p=0.9, device=device,
    )
    print("\n" + "=" * 50)
    print("  SAMPLE GENERATION")
    print("=" * 50)
    print(sample)
    print("=" * 50 + "\n")

    logger.info("Training complete. Best val_loss: %.4f", best_val_loss)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MicroGPT.")
    parser.add_argument(
        "--size",
        type=str,
        default="small",
        choices=["small", "medium", "large"],
        help="Model size preset (default: small)",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )
    args = parser.parse_args()

    # Build config from preset
    config_factory = {
        "small": Config.small,
        "medium": Config.medium,
        "large": Config.large,
    }
    config = config_factory[args.size]()

    # Override with CLI args
    if args.epochs is not None:
        config.training.epochs = args.epochs
    if args.batch_size is not None:
        config.training.batch_size = args.batch_size
    if args.lr is not None:
        config.training.learning_rate = args.lr

    train(config)


if __name__ == "__main__":
    main()
