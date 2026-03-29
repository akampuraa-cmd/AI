"""Byte-Pair Encoding tokenizer built from scratch.

Trains on a text corpus, supports encode/decode, and persists to JSON.
Falls back to character-level tokenization for very small corpora.
"""

import json
import logging
import re
from collections import Counter
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Special tokens
PAD_TOKEN = "<PAD>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"
UNK_TOKEN = "<UNK>"
SPECIAL_TOKENS = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN]

# Regex pattern to split text into words (similar to GPT-2 pre-tokenization)
PAT = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?\w+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+"""
)

SMALL_CORPUS_THRESHOLD = 10 * 1024  # 10 KB


class BPETokenizer:
    """Byte-Pair Encoding tokenizer."""

    def __init__(self) -> None:
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        self.merges: List[Tuple[str, str]] = []
        self.vocab_size: int = 0
        self.is_char_level: bool = False

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self, text: str, vocab_size: int = 4096) -> None:
        """Train the tokenizer on *text* to build a vocabulary of *vocab_size*."""
        if len(text.encode("utf-8")) < SMALL_CORPUS_THRESHOLD:
            logger.warning(
                "Corpus is very small (< 10 KB). "
                "Falling back to character-level tokenization."
            )
            self._train_char_level(text)
            return

        self.is_char_level = False
        logger.info("Pre-tokenizing corpus...")
        words = PAT.findall(text)
        word_freqs: Counter = Counter(words)

        # Build initial vocabulary from individual characters
        splits: Dict[str, List[str]] = {}
        char_set: set = set()
        for word in word_freqs:
            chars = list(word)
            splits[word] = chars
            char_set.update(chars)

        # Start vocabulary with special tokens + characters
        vocab: List[str] = list(SPECIAL_TOKENS) + sorted(char_set)
        self.merges = []

        target = vocab_size
        logger.info(
            "Training BPE: initial vocab %d, target %d", len(vocab), target
        )

        while len(vocab) < target:
            # Count pairs
            pair_counts: Counter = Counter()
            for word, freq in word_freqs.items():
                symbols = splits[word]
                for i in range(len(symbols) - 1):
                    pair_counts[(symbols[i], symbols[i + 1])] += freq

            if not pair_counts:
                break

            best_pair = pair_counts.most_common(1)[0][0]
            merged = best_pair[0] + best_pair[1]

            # Merge the best pair in every word
            for word in splits:
                symbols = splits[word]
                new_symbols: List[str] = []
                i = 0
                while i < len(symbols):
                    if (
                        i < len(symbols) - 1
                        and symbols[i] == best_pair[0]
                        and symbols[i + 1] == best_pair[1]
                    ):
                        new_symbols.append(merged)
                        i += 2
                    else:
                        new_symbols.append(symbols[i])
                        i += 1
                splits[word] = new_symbols

            vocab.append(merged)
            self.merges.append(best_pair)

            if len(vocab) % 500 == 0:
                logger.info("  vocab size: %d / %d", len(vocab), target)

        self._build_lookup(vocab)
        logger.info("BPE training complete. Vocabulary size: %d", self.vocab_size)

    def _train_char_level(self, text: str) -> None:
        """Fallback: character-level tokenizer."""
        self.is_char_level = True
        chars = sorted(set(text))
        vocab = list(SPECIAL_TOKENS) + chars
        self.merges = []
        self._build_lookup(vocab)
        logger.info(
            "Character-level tokenizer ready. Vocabulary size: %d",
            self.vocab_size,
        )

    def _build_lookup(self, vocab: List[str]) -> None:
        self.token_to_id = {tok: i for i, tok in enumerate(vocab)}
        self.id_to_token = {i: tok for i, tok in enumerate(vocab)}
        self.vocab_size = len(vocab)

    # ------------------------------------------------------------------
    # Encode / Decode
    # ------------------------------------------------------------------

    def encode(self, text: str, add_special: bool = True) -> List[int]:
        """Encode *text* into a list of token IDs."""
        if not self.token_to_id:
            raise RuntimeError("Tokenizer has not been trained yet.")

        ids: List[int] = []
        if add_special:
            ids.append(self.token_to_id[BOS_TOKEN])

        if self.is_char_level:
            unk_id = self.token_to_id[UNK_TOKEN]
            ids.extend(self.token_to_id.get(ch, unk_id) for ch in text)
        else:
            words = PAT.findall(text)
            unk_id = self.token_to_id[UNK_TOKEN]
            for word in words:
                symbols = list(word)
                # Apply learned merges in order
                for pair in self.merges:
                    new_symbols: List[str] = []
                    i = 0
                    while i < len(symbols):
                        if (
                            i < len(symbols) - 1
                            and symbols[i] == pair[0]
                            and symbols[i + 1] == pair[1]
                        ):
                            new_symbols.append(pair[0] + pair[1])
                            i += 2
                        else:
                            new_symbols.append(symbols[i])
                            i += 1
                    symbols = new_symbols
                ids.extend(self.token_to_id.get(s, unk_id) for s in symbols)

        if add_special:
            ids.append(self.token_to_id[EOS_TOKEN])
        return ids

    def decode(self, ids: List[int]) -> str:
        """Decode a list of token IDs back into text."""
        if not self.id_to_token:
            raise RuntimeError("Tokenizer has not been trained yet.")
        tokens = []
        skip = {self.token_to_id.get(t, -1) for t in SPECIAL_TOKENS}
        for tid in ids:
            if tid in skip:
                continue
            tokens.append(self.id_to_token.get(tid, UNK_TOKEN))
        return "".join(tokens)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Save tokenizer state to a JSON file."""
        data = {
            "vocab": self.token_to_id,
            "merges": self.merges,
            "is_char_level": self.is_char_level,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info("Tokenizer saved to %s", path)

    def load(self, path: str) -> None:
        """Load tokenizer state from a JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.token_to_id = data["vocab"]
        self.id_to_token = {int(i): tok for tok, i in self.token_to_id.items()}
        # Fix: token_to_id values are ints in the JSON
        self.id_to_token = {v: k for k, v in self.token_to_id.items()}
        self.merges = [tuple(p) for p in data["merges"]]
        self.is_char_level = data.get("is_char_level", False)
        self.vocab_size = len(self.token_to_id)
        logger.info(
            "Tokenizer loaded from %s (vocab_size=%d)", path, self.vocab_size
        )
