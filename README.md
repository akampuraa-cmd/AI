# MicroGPT

A GPT-style transformer language model built **entirely from scratch** in PyTorch. No pre-trained models, no HuggingFace transformers library. You feed it `.txt` files, it learns from them, and you chat with it through a browser UI.

## How It Works

MicroGPT implements a **decoder-only transformer** (the same architecture family as GPT-2/3/4):

1. **Tokenizer**: A Byte-Pair Encoding (BPE) tokenizer trained on your data
2. **Model**: Multi-head causal self-attention, feed-forward networks, layer normalization, residual connections, and learned positional embeddings, all written from scratch
3. **Training**: AdamW optimizer with cosine LR scheduling, gradient clipping, mixed precision, and early stopping
4. **Generation**: Temperature sampling, top-k, top-p (nucleus), and repetition penalty
5. **Chat UI**: Gradio-based browser interface with adjustable generation parameters

## Prerequisites

- **Python** 3.10+
- **RAM**: 8 GB minimum (for SMALL model on CPU)
- **Disk**: ~500 MB for dependencies + model checkpoints
- **GPU** (optional): NVIDIA CUDA or Apple MPS for faster training

## Quick Start

Three commands to go from raw text to a chatbot:

```bash
# 1. Set up environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate          # Windows
pip install -r requirements.txt

# 2. Ingest your text data
cp your_textfiles/*.txt ./data/
python ingest.py --source ./data/

# 3. Train the model
python train.py --size small --epochs 50

# 4. Chat!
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

### Training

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

### Model Sizes

| Preset | Parameters | Layers | Heads | d_model | Context | CPU Training | GPU Training |
|--------|-----------|--------|-------|---------|---------|-------------|-------------|
| SMALL | ~5M | 4 | 4 | 256 | 256 | Hours | Minutes |
| MEDIUM | ~30M | 6 | 8 | 512 | 512 | Days | Hours |
| LARGE | ~85M | 8 | 8 | 768 | 512 | Impractical | Hours |

### Chat Interface

```bash
python app.py
```

Opens at `http://localhost:7860`. Features:
- Adjustable temperature, top-k, top-p, max tokens, repetition penalty
- Upload new `.txt` files directly from the UI
- View system stats (parameter count, vocab size, device)
- Clear knowledge base

## Configuration

All settings are in `config.py` as Python dataclasses. You can modify defaults there or override via CLI flags.

Key parameters:
- `chunk_size` / `chunk_overlap`: How text is split into training sequences
- `dropout`: Regularization (increase for small datasets)
- `context_length`: How many tokens the model can see at once
- `warmup_ratio`: Fraction of training spent warming up the learning rate

## Tips for Better Results

1. **More data is better**: Aim for at least 1 MB of text. 10 MB+ gives noticeably better results
2. **Train longer**: The model keeps improving for many epochs. Watch val_loss
3. **Increase vocab size** for larger corpora: `--vocab-size 8192` or `16384`
4. **Use GPU** if available: Training is 10-50x faster
5. **Lower temperature** (0.3-0.5) for more focused/coherent output
6. **Increase repetition penalty** (1.2-1.5) if output gets repetitive
7. **Domain-specific data** works best: feed it all text from one topic

## Limitations

- This is a **small model** trained from scratch. It will not match ChatGPT or similar large models
- With small datasets, it learns patterns and style more than factual knowledge
- Responses may be repetitive or incoherent, especially with insufficient training
- No instruction tuning: the model generates text continuations, not structured Q&A
- Context window is limited (256-512 tokens depending on model size)

## Project Structure

```
micro-gpt/
├── app.py              # Gradio chat UI
├── config.py           # All hyperparameters and paths
├── dataset.py          # Data loading and sequence preparation
├── generate.py         # Text generation with sampling strategies
├── ingest.py           # CLI tool to ingest .txt files
├── model.py            # GPT transformer (from scratch)
├── tokenizer.py        # BPE tokenizer (from scratch)
├── train.py            # Training loop with checkpointing
├── requirements.txt    # Python dependencies
├── data/               # Place .txt files here
└── trained_models/     # Saved tokenizer and model checkpoints
```

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `RuntimeError: out of memory` | Reduce `--batch-size` (try 8 or 4) |
| `No .txt files found` | Ensure files are in `./data/` and end with `.txt` |
| `Tokenizer not found` | Run `python ingest.py` before training |
| `Model not found` (in chat) | Run `python train.py` before `python app.py` |
| Repetitive output | Increase repetition penalty, lower temperature |
| Incoherent output | Train for more epochs, add more data |
| Slow training on CPU | Use `--size small`, or switch to a GPU machine |
