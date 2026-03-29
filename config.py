"""Central configuration for micro-gpt.

All hyperparameters, paths, and model presets live here.
"""

import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    """Transformer model hyperparameters."""
    n_layers: int = 4
    n_heads: int = 4
    d_model: int = 256
    d_ff: int = 1024
    context_length: int = 256
    dropout: float = 0.1
    vocab_size: int = 4096
    bias: bool = False


@dataclass
class TrainingConfig:
    """Training loop hyperparameters."""
    batch_size: int = 32
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    epochs: int = 50
    warmup_ratio: float = 0.1
    grad_clip: float = 1.0
    checkpoint_every: int = 5
    early_stop_patience: int = 10
    val_split: float = 0.1
    stride_divisor: int = 2  # stride = context_length // stride_divisor


@dataclass
class GenerationConfig:
    """Text generation hyperparameters."""
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.9
    max_new_tokens: int = 200
    repetition_penalty: float = 1.1


@dataclass
class PathConfig:
    """File and directory paths."""
    data_dir: str = "./data"
    model_dir: str = "./trained_models"
    tokenizer_path: str = "./trained_models/tokenizer.json"
    corpus_path: str = "./trained_models/corpus.txt"
    best_model_path: str = "./trained_models/model_best.pt"
    final_model_path: str = "./trained_models/model_final.pt"

    def ensure_dirs(self) -> None:
        """Create directories if they don't exist."""
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.model_dir, exist_ok=True)


@dataclass
class Config:
    """Master configuration combining all sub-configs."""
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    paths: PathConfig = field(default_factory=PathConfig)

    # UI settings
    host: str = "127.0.0.1"
    port: int = 7860

    @classmethod
    def small(cls) -> "Config":
        """~5M params. Trainable on CPU in hours."""
        return cls(
            model=ModelConfig(
                n_layers=4,
                n_heads=4,
                d_model=256,
                d_ff=1024,
                context_length=256,
                dropout=0.1,
            )
        )

    @classmethod
    def medium(cls) -> "Config":
        """~30M params. Needs GPU, trains in hours."""
        return cls(
            model=ModelConfig(
                n_layers=6,
                n_heads=8,
                d_model=512,
                d_ff=2048,
                context_length=512,
                dropout=0.1,
            )
        )

    @classmethod
    def large(cls) -> "Config":
        """~85M params. Needs GPU, trains in hours."""
        return cls(
            model=ModelConfig(
                n_layers=8,
                n_heads=8,
                d_model=768,
                d_ff=3072,
                context_length=512,
                dropout=0.1,
            )
        )
