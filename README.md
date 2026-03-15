# autoresearch-mlx

Self-optimising ML training on Apple Silicon. A native MLX port of [Karpathy's autoresearch](https://github.com/karpathy/autoresearch) — an AI agent edits training code, runs 5-minute experiments, keeps improvements, reverts failures, and repeats. Over dozens of iterations the code accumulates genuine improvements, tuned to your specific Mac hardware.

## Why

The original autoresearch targets H100 GPUs. Mac forks exist but they're afterthoughts — PyTorch with MPS shims. This version uses Apple's [MLX framework](https://github.com/ml-explore/mlx) directly, designed for Apple Silicon's unified memory architecture. Then it uses the autoresearch pattern to optimise itself for your chip.

## Quick start

```bash
git clone https://github.com/amargandhi/autoresearch-mlx.git
cd autoresearch-mlx
uv sync                    # install dependencies
uv run prepare.py          # download data, train tokenizer (~2 min)
uv run train.py            # run baseline training (~5 min)
```

You should see output ending with `val_bpb: X.XXX`. That's your baseline.

## Connect an AI agent

The agent reads `program.md`, modifies `train.py`, runs experiments, and commits improvements.

### With Gemini CLI

```bash
gemini
# then type: Read program.md and follow the autoresearch protocol.
```

### With Claude Code

```bash
claude
# then type: Read program.md and follow the autoresearch protocol.
```

### Autonomous mode

```bash
./run_autoresearch.sh              # architecture experiments (default)
./run_autoresearch.sh infra        # infrastructure optimisation
AGENT=claude ./run_autoresearch.sh # use Claude Code instead of Gemini
```

Leave it running overnight. Check results in the morning.

## How it works

```
┌─────────────────────────────────────┐
│           AI Agent Loop             │
│                                     │
│  1. Read train.py + results.tsv     │
│  2. Form hypothesis                 │
│  3. Edit train.py (ONE change)      │
│  4. Run: uv run train.py           │
│  5. Check val_bpb                   │
│  6. Improved? → git commit          │
│     Worse?    → git checkout        │
│  7. Record in results.tsv           │
│  8. Repeat                          │
└─────────────────────────────────────┘
```

Two modes:
- **Architecture mode** (`program.md`): agent experiments with model design — depth, width, attention, activations, initialisation, optimiser settings
- **Infrastructure mode** (`program-infra.md`): agent optimises training throughput — MLX compilation, memory management, operation sequencing, batch assembly

Alternate between them. Better infrastructure means architecture experiments get more training per iteration.

## Hardware settings

| Mac | DEPTH | BATCH | SEQ_LEN | VOCAB | Notes |
|-----|-------|-------|---------|-------|-------|
| M4 16GB | 4 | 16384 | 256 | 4096 | Default. Conservative for 16GB |
| M1/M2 Pro 32GB | 6 | 32768 | 512 | 4096 | More headroom |
| M1/M2/M3 Max 64GB | 8 | 65536 | 1024 | 8192 | Closer to original |
| M3/M4 Ultra 128GB+ | 12 | 131072 | 2048 | 8192 | Near-original scale |

Adjust `DEPTH`, `TOTAL_BATCH_SIZE`, and `MAX_SEQ_LEN` in train.py. Adjust `MAX_SEQ_LEN` and `vocab_size` in prepare.py (then re-run `uv run prepare.py`).

## Files

| File | Purpose | Who edits it |
|------|---------|-------------|
| `prepare.py` | Data download, tokenizer, dataloader, eval | Nobody (fixed infrastructure) |
| `train.py` | Model, optimiser, training loop | The AI agent |
| `program.md` | Agent instructions (architecture mode) | You (to tune the protocol) |
| `program-infra.md` | Agent instructions (infra mode) | You |
| `run_autoresearch.sh` | Autonomous loop wrapper | You |
| `results.tsv` | Experiment log (untracked) | The AI agent |

## Metric

**val_bpb** — validation bits per byte. Lower is better. Vocabulary-size-independent so architectural changes are fairly compared.

## Limitations

- Small models on 16GB Macs produce noisy signals. Not every "improvement" is real.
- No Muon optimiser yet (Karpathy's original uses Muon for matrix params). AdamW only for now.
- TinyStories dataset is narrow — good for fast iteration but doesn't test general language modelling.
- 5-minute training budget means the model never fully converges. You're measuring learning speed, not final quality.
- This is ML on a Mac, not on an H100 cluster. Expect ~10-100x slower per step.

## Credits

- [Andrej Karpathy](https://github.com/karpathy/autoresearch) — original autoresearch concept and implementation
- [trevin-creator](https://github.com/trevin-creator/autoresearch-mlx) — initial MLX port (this project builds on their work)
- [Apple MLX team](https://github.com/ml-explore/mlx) — the framework that makes this possible

## Licence

MIT
