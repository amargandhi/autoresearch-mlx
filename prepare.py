"""
One-time data preparation for autoresearch-mlx experiments.
Downloads TinyStories dataset, trains a BPE tokenizer, and provides
runtime utilities (dataloader, evaluation).

Usage:
    python prepare.py                  # full prep (download + tokenizer)
    python prepare.py --vocab-size 4096

Data and tokenizer are stored in ~/.cache/autoresearch-mlx/.

This file is NOT modified by the experiment agent.
"""

import argparse
import math
import os
import sys
import time

import mlx.core as mx
import numpy as np
import requests

# ---------------------------------------------------------------------------
# Constants (fixed for M4 16GB — do not modify during experiments)
# ---------------------------------------------------------------------------

MAX_SEQ_LEN = 256
EVAL_TOKENS = 100_000
vocab_size = 4096

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "autoresearch-mlx")
DATA_DIR = os.path.join(CACHE_DIR, "data")
TOKENIZER_DIR = os.path.join(CACHE_DIR, "tokenizer")

# TinyStories dataset on HuggingFace
DATASET_REPO = "roneneldan/TinyStories"
DATASET_BASE_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main"
)
# The dataset has train and validation splits as parquet files
TRAIN_FILES = [
    "data/train-00000-of-00004-2d5a1467fff1081b.parquet",
    "data/train-00001-of-00004-5852b56a2bd28fd9.parquet",
    "data/train-00002-of-00004-a26307300439e943.parquet",
    "data/train-00003-of-00004-d243063613e5a057.parquet",
]
VAL_FILES = [
    "data/validation-00000-of-00001-869c898b519ad725.parquet",
]

TIME_BUDGET = 300  # 5 minutes

# Tokenizer split pattern (GPT-4 style)
SPLIT_PATTERN = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+"""
    r"""|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
)

# Special tokens
BOS_TOKEN = "<|bos|>"
EOS_TOKEN = "<|eos|>"
PAD_TOKEN = "<|pad|>"
SPECIAL_TOKENS = [BOS_TOKEN, EOS_TOKEN, PAD_TOKEN]


# ---------------------------------------------------------------------------
# Data download
# ---------------------------------------------------------------------------


def _download_file(url, filepath, desc=None):
    """Download a file with retries and progress indication."""
    if os.path.exists(filepath):
        return True
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    max_attempts = 5
    for attempt in range(1, max_attempts + 1):
        try:
            response = requests.get(url, stream=True, timeout=60)
            response.raise_for_status()
            total = int(response.headers.get("content-length", 0))
            temp_path = filepath + ".tmp"
            downloaded = 0
            with open(temp_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total > 0 and desc:
                            pct = downloaded / total * 100
                            print(
                                f"\r  {desc}: {pct:.1f}% "
                                f"({downloaded // (1024*1024)}/"
                                f"{total // (1024*1024)} MB)",
                                end="",
                                flush=True,
                            )
            if desc:
                print()
            os.rename(temp_path, filepath)
            return True
        except (requests.RequestException, IOError) as exc:
            print(f"  Attempt {attempt}/{max_attempts} failed: {exc}")
            for path in [filepath + ".tmp", filepath]:
                if os.path.exists(path):
                    try:
                        os.remove(path)
                    except OSError:
                        pass
            if attempt < max_attempts:
                time.sleep(2 ** attempt)
    return False


def download_data():
    """Download TinyStories train and validation parquet files."""
    os.makedirs(DATA_DIR, exist_ok=True)

    all_files = [(f, "train") for f in TRAIN_FILES] + [
        (f, "val") for f in VAL_FILES
    ]

    existing = 0
    for rel_path, _ in all_files:
        local_name = os.path.basename(rel_path)
        if os.path.exists(os.path.join(DATA_DIR, local_name)):
            existing += 1

    if existing == len(all_files):
        print(f"Data: all {len(all_files)} files already downloaded at {DATA_DIR}")
        return

    needed = len(all_files) - existing
    print(f"Data: downloading {needed} files ({existing} already exist)...")

    for rel_path, split in all_files:
        local_name = os.path.basename(rel_path)
        filepath = os.path.join(DATA_DIR, local_name)
        if os.path.exists(filepath):
            continue
        url = f"{DATASET_BASE_URL}/{rel_path}"
        desc = f"{split}/{local_name}"
        ok = _download_file(url, filepath, desc=desc)
        if not ok:
            print(f"  FAILED to download {desc}")
            sys.exit(1)

    print(f"Data: all files ready at {DATA_DIR}")


def _list_parquet_files(split):
    """Return sorted list of parquet file paths for the given split."""
    if split == "train":
        pattern_files = TRAIN_FILES
    elif split == "val":
        pattern_files = VAL_FILES
    else:
        raise ValueError(f"Unknown split: {split}")

    paths = []
    for rel_path in pattern_files:
        local_name = os.path.basename(rel_path)
        full_path = os.path.join(DATA_DIR, local_name)
        if os.path.exists(full_path):
            paths.append(full_path)
    return sorted(paths)


def _text_iterator(max_docs=50_000):
    """Yield text documents from training split for tokenizer training."""
    import pyarrow.parquet as pq

    train_paths = _list_parquet_files("train")
    n = 0
    for filepath in train_paths:
        parquet_file = pq.ParquetFile(filepath)
        for rg_idx in range(parquet_file.num_row_groups):
            row_group = parquet_file.read_row_group(rg_idx)
            for text in row_group.column("text").to_pylist():
                yield text
                n += 1
                if n >= max_docs:
                    return


# ---------------------------------------------------------------------------
# Tokenizer training (uses HuggingFace tokenizers library)
# ---------------------------------------------------------------------------


def train_tokenizer(target_vocab_size=None):
    """Train a BPE tokenizer on TinyStories data."""
    from tokenizers import Tokenizer as HFTokenizer
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel
    from tokenizers.trainers import BpeTrainer

    if target_vocab_size is None:
        target_vocab_size = vocab_size

    tokenizer_path = os.path.join(TOKENIZER_DIR, "tokenizer.json")
    token_bytes_path = os.path.join(TOKENIZER_DIR, "token_bytes.npy")

    if os.path.exists(tokenizer_path) and os.path.exists(token_bytes_path):
        print(f"Tokenizer: already trained at {TOKENIZER_DIR}")
        return

    os.makedirs(TOKENIZER_DIR, exist_ok=True)

    train_paths = _list_parquet_files("train")
    if not train_paths:
        print("Tokenizer: no training data found. Download data first.")
        sys.exit(1)

    print(f"Tokenizer: training BPE (vocab_size={target_vocab_size})...")
    t0 = time.time()

    # Build tokenizer
    tokenizer = HFTokenizer(BPE(unk_token=None))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)

    trainer = BpeTrainer(
        vocab_size=target_vocab_size - len(SPECIAL_TOKENS),
        special_tokens=SPECIAL_TOKENS,
        show_progress=True,
        min_frequency=2,
    )

    # Train from iterator
    tokenizer.train_from_iterator(_text_iterator(), trainer=trainer)

    # Add special tokens to the tokenizer
    tokenizer.add_special_tokens(SPECIAL_TOKENS)

    # Save
    tokenizer.save(tokenizer_path)

    t1 = time.time()
    actual_vocab = tokenizer.get_vocab_size()
    print(
        f"Tokenizer: trained in {t1 - t0:.1f}s "
        f"(vocab_size={actual_vocab}), saved to {tokenizer_path}"
    )

    # Build token_bytes lookup: number of UTF-8 bytes each token decodes to
    print("Tokenizer: building token_bytes lookup...")
    special_ids = set()
    for tok in SPECIAL_TOKENS:
        tid = tokenizer.token_to_id(tok)
        if tid is not None:
            special_ids.add(tid)

    token_bytes_list = []
    for token_id in range(actual_vocab):
        if token_id in special_ids:
            token_bytes_list.append(0)
        else:
            decoded = tokenizer.decode([token_id])
            token_bytes_list.append(len(decoded.encode("utf-8")))

    token_bytes_arr = np.array(token_bytes_list, dtype=np.int32)
    np.save(token_bytes_path, token_bytes_arr)
    print(f"Tokenizer: saved token_bytes to {token_bytes_path}")

    # Sanity check
    test = "Hello world! Once upon a time, there was a little cat."
    encoded = tokenizer.encode(test)
    decoded = tokenizer.decode(encoded.ids)
    # Byte-level BPE may not roundtrip perfectly on whitespace but should be close
    print(f"Tokenizer: test encode/decode (vocab_size={actual_vocab})")
    print(f"  Input:   {test!r}")
    print(f"  Encoded: {len(encoded.ids)} tokens")
    print(f"  Decoded: {decoded!r}")


# ---------------------------------------------------------------------------
# Tokenizer wrapper (runtime)
# ---------------------------------------------------------------------------


class Tokenizer:
    """Minimal tokenizer wrapper for runtime use."""

    def __init__(self, hf_tokenizer):
        self._tok = hf_tokenizer
        self.bos_token_id = hf_tokenizer.token_to_id(BOS_TOKEN)
        self.eos_token_id = hf_tokenizer.token_to_id(EOS_TOKEN)
        self.pad_token_id = hf_tokenizer.token_to_id(PAD_TOKEN)

    @classmethod
    def from_directory(cls, tokenizer_dir=None):
        from tokenizers import Tokenizer as HFTokenizer

        if tokenizer_dir is None:
            tokenizer_dir = TOKENIZER_DIR
        path = os.path.join(tokenizer_dir, "tokenizer.json")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"No tokenizer found at {path}. Run prepare.py first."
            )
        hf_tok = HFTokenizer.from_file(path)
        return cls(hf_tok)

    def get_vocab_size(self):
        return self._tok.get_vocab_size()

    def get_bos_token_id(self):
        return self.bos_token_id

    def encode(self, text, prepend=None):
        """Encode text (str or list of str) to token ids.

        Args:
            text: A string or list of strings.
            prepend: Optional token id to prepend (e.g. BOS).

        Returns:
            List of token ids (if text is str) or list of lists (if list).
        """
        if isinstance(text, str):
            ids = self._tok.encode(text).ids
            if prepend is not None:
                ids = [prepend] + ids
            return ids
        elif isinstance(text, list):
            results = []
            encoded = self._tok.encode_batch(text)
            for enc in encoded:
                ids = enc.ids
                if prepend is not None:
                    ids = [prepend] + ids
                results.append(ids)
            return results
        else:
            raise ValueError(f"Invalid input type: {type(text)}")

    def decode(self, ids):
        """Decode token ids to text."""
        return self._tok.decode(ids)


# ---------------------------------------------------------------------------
# Token bytes lookup
# ---------------------------------------------------------------------------


def get_token_bytes():
    """Load the token_bytes array (number of UTF-8 bytes per token)."""
    path = os.path.join(TOKENIZER_DIR, "token_bytes.npy")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing token_bytes lookup at {path}. Run prepare.py first."
        )
    token_bytes = np.load(path)
    return mx.array(token_bytes, dtype=mx.int32)


# ---------------------------------------------------------------------------
# Dataloader
# ---------------------------------------------------------------------------


def _document_batches(split, tokenizer_batch_size=128):
    """Infinite iterator over document batches from parquet files.

    Yields (list_of_text_strings, epoch_number) tuples.
    """
    import pyarrow.parquet as pq

    parquet_paths = _list_parquet_files(split)
    assert len(parquet_paths) > 0, (
        f"No parquet files found for split={split}. Run prepare.py first."
    )
    epoch = 1
    while True:
        for filepath in parquet_paths:
            parquet_file = pq.ParquetFile(filepath)
            for rg_idx in range(parquet_file.num_row_groups):
                row_group = parquet_file.read_row_group(rg_idx)
                batch = row_group.column("text").to_pylist()
                for i in range(0, len(batch), tokenizer_batch_size):
                    yield batch[i : i + tokenizer_batch_size], epoch
        epoch += 1


def make_dataloader(tokenizer, batch_size, seq_len, split, buffer_size=500):
    """BOS-aligned dataloader with best-fit packing.

    Every row starts with BOS. Documents are packed using best-fit to
    minimise cropping. When no document fits the remaining space, the
    shortest doc is cropped to fill exactly. 100% utilisation (no padding).

    Args:
        tokenizer: Tokenizer instance.
        batch_size: Number of rows per batch.
        seq_len: Sequence length (each row has seq_len+1 tokens for
                 input/target split).
        split: "train" or "val".
        buffer_size: Number of documents to buffer for best-fit packing.

    Yields:
        (inputs, targets, epoch) where inputs and targets are
        mx.array of shape (batch_size, seq_len) with dtype mx.int32.
    """
    assert split in ("train", "val")
    row_capacity = seq_len + 1  # +1 for targets
    batches = _document_batches(split)
    bos_token = tokenizer.get_bos_token_id()
    doc_buffer = []
    epoch = 1

    def refill_buffer():
        nonlocal epoch
        doc_batch, epoch = next(batches)
        token_lists = tokenizer.encode(doc_batch, prepend=bos_token)
        doc_buffer.extend(token_lists)

    while True:
        all_rows = []
        for _ in range(batch_size):
            row = []
            pos = 0
            while pos < row_capacity:
                # Ensure we have enough docs to pick from
                while len(doc_buffer) < buffer_size:
                    refill_buffer()

                remaining = row_capacity - pos

                # Best-fit: find largest doc that fits remaining space
                best_idx = -1
                best_len = 0
                for idx, doc in enumerate(doc_buffer):
                    doc_len = len(doc)
                    if doc_len <= remaining and doc_len > best_len:
                        best_idx = idx
                        best_len = doc_len

                if best_idx >= 0:
                    # Pack entire doc
                    doc = doc_buffer.pop(best_idx)
                    row.extend(doc)
                    pos += len(doc)
                else:
                    # No doc fits — crop the shortest one
                    shortest_idx = min(
                        range(len(doc_buffer)),
                        key=lambda i: len(doc_buffer[i]),
                    )
                    doc = doc_buffer.pop(shortest_idx)
                    row.extend(doc[:remaining])
                    pos += remaining

            all_rows.append(row[:row_capacity])

        row_array = mx.array(all_rows, dtype=mx.int32)
        inputs = row_array[:, :-1]
        targets = row_array[:, 1:]
        yield inputs, targets, epoch


# ---------------------------------------------------------------------------
# Evaluation (bits per byte)
# ---------------------------------------------------------------------------


def evaluate_bpb(model, tokenizer, batch_size):
    """Compute validation bits per byte (BPB).

    BPB is a vocabulary-size-independent metric. It sums per-token
    cross-entropy losses (in nats), sums the target byte lengths, and
    converts nats/byte to bits/byte. Special tokens (byte length 0)
    are excluded.

    Uses fixed MAX_SEQ_LEN so results are comparable across configs.

    Args:
        model: The language model. Must accept (x, y, reduction="none")
               and return per-token losses.
        tokenizer: Tokenizer instance.
        batch_size: Batch size for evaluation.

    Returns:
        val_bpb (float): Validation bits per byte.
    """
    token_bytes = get_token_bytes()
    val_loader = make_dataloader(tokenizer, batch_size, MAX_SEQ_LEN, "val")
    steps = max(1, EVAL_TOKENS // (batch_size * MAX_SEQ_LEN))
    total_nats = 0.0
    total_bytes = 0

    for _ in range(steps):
        x, y, _ = next(val_loader)
        loss_flat = model(x, y, reduction="none").reshape(-1)
        y_flat = y.reshape(-1)
        nbytes = mx.take(token_bytes, y_flat, axis=0)
        mask = nbytes > 0
        total_nats += mx.sum(loss_flat * mask).item()
        total_bytes += int(mx.sum(nbytes).item())

    if total_bytes == 0:
        return float("inf")
    return total_nats / (math.log(2) * total_bytes)


# ---------------------------------------------------------------------------
# Main: one-time preparation
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prepare data and tokenizer for autoresearch-mlx"
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=vocab_size,
        help=f"BPE vocabulary size (default: {vocab_size})",
    )
    args = parser.parse_args()

    print(f"Cache directory: {CACHE_DIR}")
    print(f"Vocab size: {args.vocab_size}")
    print()
    download_data()
    print()
    train_tokenizer(target_vocab_size=args.vocab_size)
    print()
    print("Done! Ready to train.")
