"""CLI tool to ingest .txt files into a training corpus and train the tokenizer.

Usage:
    python ingest.py --source ./data/
    python ingest.py --source ./data/ --vocab-size 8192
"""

import argparse
import logging
import os
import sys

from config import Config
from dataset import clean_text, read_txt_files
from tokenizer import BPETokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest .txt files and train the BPE tokenizer."
    )
    parser.add_argument(
        "--source",
        type=str,
        default="./data",
        help="Directory containing .txt files (default: ./data)",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=4096,
        help="Target vocabulary size for BPE (default: 4096)",
    )
    args = parser.parse_args()

    cfg = Config.small()
    cfg.paths.ensure_dirs()

    # ---- Step 1: Read files ----
    logger.info("Reading .txt files from: %s", args.source)
    try:
        raw_text = read_txt_files(args.source)
    except (FileNotFoundError, ValueError) as exc:
        logger.error(str(exc))
        sys.exit(1)

    # ---- Step 2: Clean text ----
    logger.info("Cleaning text...")
    corpus = clean_text(raw_text)

    # ---- Step 3: Save corpus ----
    with open(cfg.paths.corpus_path, "w", encoding="utf-8") as f:
        f.write(corpus)
    logger.info("Corpus saved to %s", cfg.paths.corpus_path)

    # ---- Step 4: Train tokenizer ----
    logger.info("Training BPE tokenizer (vocab_size=%d)...", args.vocab_size)
    tokenizer = BPETokenizer()
    tokenizer.train(corpus, vocab_size=args.vocab_size)
    tokenizer.save(cfg.paths.tokenizer_path)

    # ---- Step 5: Print stats ----
    encoded = tokenizer.encode(corpus, add_special=False)
    total_chars = len(corpus)
    total_tokens = len(encoded)
    compression = total_chars / total_tokens if total_tokens > 0 else 0

    print("\n" + "=" * 50)
    print("  INGESTION COMPLETE")
    print("=" * 50)
    print(f"  Total characters : {total_chars:,}")
    print(f"  Total tokens     : {total_tokens:,}")
    print(f"  Vocabulary size  : {tokenizer.vocab_size:,}")
    print(f"  Compression ratio: {compression:.2f} chars/token")
    print(f"  Corpus saved to  : {cfg.paths.corpus_path}")
    print(f"  Tokenizer saved  : {cfg.paths.tokenizer_path}")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    main()
