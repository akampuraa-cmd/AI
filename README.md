# MicroGPT

A GPT-style transformer language model built **entirely from scratch** in PyTorch. No pre-trained models, no HuggingFace transformers library. You feed it `.txt` files, it learns from them, and you chat with it through a browser UI.

## How It Works

MicroGPT implements a **decoder-only transformer** (the same architecture family as GPT-2/3/4):

1. **Tokenizer**: A Byte-Pair Encoding (BPE) tokenizer trained on your data
2. **Model**: Multi-head causal self-attention, feed-forward networks, layer normalization, residual connections, and Rotary Position Embeddings (RoPE)
3. **Training**: AdamW optimizer with cosine LR scheduling, gradient clipping, mixed precision, and early stopping
4. **Instruction Tuning**: Fine-tune on Q&A pairs so the model learns to follow instructions instead of just continuing text
5. **Generation**: Temperature sampling, top-k, top-p (nucleus), and repetition penalty
6. **Chat UI**: Gradio-based browser interface with adjustable generation parameters

## Prerequisites

- **Python** 3.10+
- **RAM**: 8 GB minimum (for SMALL model on CPU)
- **Disk**: ~500 MB for dependencies + model checkpoints
- **GPU** (optional): NVIDIA CUDA or Apple MPS for faster training

## Quick Start

Four commands to go from raw text to an instruction-following chatbot:

```bash
# 1. Set up environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate          # Windows
pip install -r requirements.txt

# 2. Ingest your text data
cp your_textfiles/*.txt ./data/
python ingest.py --source ./data/

# 3. Pre-train the model
python train.py --size small --epochs 50

# 4. Instruction-tune for Q&A (optional but recommended)
python instruction_tune.py --data ./data/instructions.json

# 5. Chat!
python app.py
# Open http://localhost:7860 in your browser
```

## Detailed Usage

### Ingesting Data

```bash
python ingest.py --source ./data/ --vocab-size 4096
```

| Flag | Default | Description |
|------|---------|-------------|
| `--source` | `./data` | Directory containing `.txt` files |
| `--vocab-size` | `4096` | BPE vocabulary size (use 8192+ for large corpora) |

The ingestion step reads all `.txt` files, cleans the text, trains a BPE tokenizer, and saves everything to `./trained_models/`.

### Pre-Training

```bash
python train.py --size small --epochs 50 --batch-size 32 --lr 3e-4
```

| Flag | Default | Description |
|------|---------|-------------|
| `--size` | `small` | Model preset: `small`, `medium`, or `large` |
| `--epochs` | `50` | Number of training epochs |
| `--batch-size` | `32` | Batch size (reduce if you run out of memory) |
| `--lr` | `3e-4` | Learning rate |
| `--resume` | None | Path to checkpoint to resume training |

### Instruction Tuning

Instruction tuning teaches the model to follow a question-answer format instead of just generating text continuations. This is what separates a base language model from a chatbot.

```bash
python instruction_tune.py --data ./data/instructions.json --epochs 20 --lr 1e-5
```

| Flag | Default | Description |
|------|---------|-------------|
| `--data` | `./data/instructions.json` | Path to instruction data JSON file |
| `--epochs` | `20` | Number of fine-tuning epochs |
| `--batch-size` | `8` | Batch size |
| `--lr` | `1e-5` | Learning rate (should be lower than pre-training) |

#### Instruction Data Format

Create a JSON file with instruction/response pairs:

```json
[
    {
        "instruction": "What is Python?",
        "response": "Python is a high-level programming language created by Guido van Rossum in 1991."
    },
    {
        "instruction": "Summarize the following text.",
        "context": "The transformer architecture was introduced in 2017...",
        "response": "The transformer uses self-attention instead of recurrence."
    }
]
```

See `data/instructions_example.json` for a working example.

The model uses a chat template internally:
```
<|user|> What is Python? <|end|>
<|assistant|> Python is a high-level programming language... <|end|>
```

### Model Sizes

| Preset | Parameters | Layers | Heads | d_model | Context | CPU Training | GPU Training |
|--------|-----------|--------|-------|---------|---------|-------------|-------------|
| SMALL | ~5M | 4 | 4 | 256 | 256 | Hours | Minutes |
| MEDIUM | ~30M | 6 | 8 | 512 | 512 | Days | Hours |
| LARGE | ~85M | 8 | 8 | 768 | 512 | Impractical | Hours |

All presets use **Rotary Position Embeddings (RoPE)** by default for better generalization to varying sequence lengths.

### Chat Interface

```bash
python app.py
```

Opens at `http://localhost:7860`. Features:
- Automatically detects instruction-tuned vs base model and formats prompts accordingly
- Adjustable temperature, top-k, top-p, max tokens, repetition penalty
- Upload new `.txt` files directly from the UI
- View system stats (parameter count, vocab size, device, model type, position encoding)
- Clear knowledge base

## Architecture Details

### Rotary Position Embeddings (RoPE)

MicroGPT uses RoPE instead of traditional learned positional embeddings. RoPE encodes position by rotating pairs of dimensions in the query and key vectors, so the attention score between two tokens depends on their **relative** distance rather than absolute position.

Benefits:
- **Better length generalization**: Can handle sequences somewhat longer than those seen during training
- **Relative position awareness**: Attention naturally decays with distance
- **No extra parameters**: Position information is encoded via rotation, not learned embeddings

To use learned positional embeddings instead, set `use_rope=False` in `config.py`.

### Two-Phase Training

1. **Pre-training** (`train.py`): The model learns language patterns, grammar, and knowledge from raw text. It becomes good at predicting the next token.

2. **Instruction tuning** (`instruction_tune.py`): The pre-trained model is fine-tuned on structured Q&A pairs with a lower learning rate. It learns the pattern of "question in, answer out" using chat template tokens.

This is the same approach used by ChatGPT, LLaMA-Chat, and other instruction-following models (at a much smaller scale).

## Configuration

All settings are in `config.py` as Python dataclasses. You can modify defaults there or override via CLI flags.

Key parameters:
- `use_rope` / `rope_theta`: Enable RoPE and set its base frequency
- `context_length`: How many tokens the model can see at once
- `dropout`: Regularization (increase for small datasets)
- `warmup_ratio`: Fraction of training spent warming up the learning rate
- `user_token` / `assistant_token` / `end_turn_token`: Chat template tokens for instruction tuning

## Tips for Better Results

1. **More data is better**: Aim for at least 1 MB of text. 10 MB+ gives noticeably better results
2. **Train longer**: The model keeps improving for many epochs. Watch val_loss
3. **Increase vocab size** for larger corpora: `--vocab-size 8192` or `16384`
4. **Use GPU** if available: Training is 10-50x faster
5. **Lower temperature** (0.3-0.5) for more focused/coherent output
6. **Increase repetition penalty** (1.2-1.5) if output gets repetitive
7. **Domain-specific data** works best: feed it all text from one topic
8. **Format training data as Q&A pairs** for better factual retention
9. **Always instruction-tune** if you want chat-style responses
10. **Use more instruction pairs**: 100+ pairs gives much better instruction following than 5-10

## Limitations

- This is a **small model** trained from scratch. It will not match ChatGPT or similar large models
- With small datasets, it learns patterns and style more than factual knowledge
- Responses may be repetitive or incoherent, especially with insufficient training data
- Context window is limited (256-512 tokens depending on model size), though RoPE helps with generalization
- Instruction tuning quality depends heavily on the quantity and quality of Q&A pairs

## Project Structure

```
micro-gpt/
├── app.py                      # Gradio chat UI (auto-detects instruct vs base)
├── config.py                   # All hyperparameters and paths
├── dataset.py                  # Data loading and sequence preparation
├── generate.py                 # Text generation with sampling strategies
├── ingest.py                   # CLI tool to ingest .txt files
├── instruction_tune.py         # Instruction fine-tuning script
├── model.py                    # GPT transformer with RoPE (from scratch)
├── tokenizer.py                # BPE tokenizer (from scratch)
├── train.py                    # Pre-training loop with checkpointing
├── requirements.txt            # Python dependencies
├── data/                       # Place .txt and .json files here
│   └── instructions_example.json  # Example instruction data format
└── trained_models/             # Saved tokenizer and model checkpoints
```

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `RuntimeError: out of memory` | Reduce `--batch-size` (try 8 or 4) |
| `No .txt files found` | Ensure files are in `./data/` and end with `.txt` |
| `Tokenizer not found` | Run `python ingest.py` before training |
| `Model not found` (in chat) | Run `python train.py` before `python app.py` |
| `No pre-trained model found` (instruction tuning) | Run `python train.py` before `python instruction_tune.py` |
| Repetitive output | Increase repetition penalty, lower temperature |
| Incoherent output | Train for more epochs, add more data |
| Model doesn't answer questions | Run instruction tuning with Q&A pairs |
| Slow training on CPU | Use `--size small`, or switch to a GPU machine |
