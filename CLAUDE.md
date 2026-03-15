# CLAUDE.md — Autoresearch-MLX

## Project overview

This is a port of Karpathy's autoresearch to Apple Silicon using MLX. The goal is a self-optimising ML training loop that runs natively on Mac hardware. An AI agent (Gemini CLI or Claude Code) edits a single training file, runs 5-minute experiments, keeps improvements via git commit, reverts failures via git reset, and repeats.

## Repository structure

```
autoresearch-mlx/
├── prepare.py          # Data prep, tokenizer, dataloader, eval (DO NOT MODIFY)
├── train.py            # Model, optimiser, training loop (AGENT MODIFIES THIS)
├── program.md          # Instructions for the experiment agent
├── program-infra.md    # Instructions for infrastructure optimisation mode
├── run_autoresearch.sh # Bash wrapper for autonomous Gemini loop
├── results.tsv         # Experiment log (untracked by git)
├── analysis.ipynb      # Optional results visualisation
├── pyproject.toml      # Dependencies (managed by uv)
├── uv.lock             # Lock file
└── README.md           # Project documentation
```

## Key files explained

**prepare.py** — Fixed infrastructure. Downloads TinyStories dataset, trains BPE tokenizer, provides dataloader and evaluation utilities. Constants here (MAX_SEQ_LEN, vocab_size, EVAL_TOKENS) set the data parameters. This file is NOT modified by the experiment agent but may be adjusted manually for hardware constraints.

**train.py** — The single file the agent modifies. Contains the full GPT model definition in MLX, optimiser (AdamW, potentially Muon), and training loop. Everything is fair game: architecture, hyperparameters, optimiser, batch size, compilation strategy, memory management. Target: ~630 lines, must stay under 800.

**program.md** — Agent instructions for model architecture/training experiments. Tells the agent the protocol: create branch, read files, edit train.py, run experiment, check results, commit or revert, repeat.

**program-infra.md** — Agent instructions for infrastructure optimisation. Same loop but the agent optimises training throughput (MLX compilation, memory management, operation sequencing) rather than model architecture.

## Reference implementations

When working on this project, reference these repos for correct patterns:

- **Karpathy's original:** https://github.com/karpathy/autoresearch (the canonical implementation, CUDA/PyTorch)
- **macOS MPS fork:** https://github.com/miolini/autoresearch-macos (PyTorch with MPS backend)
- **Existing MLX fork:** https://github.com/trevin-creator/autoresearch-mlx (starting point)
- **MLX framework:** https://github.com/ml-explore/mlx (API reference)
- **MLX examples:** https://github.com/ml-explore/mlx-examples (idiomatic MLX patterns)

## Hardware targets

Primary: M4 Mac Mini 16GB (constrained, common hardware)
Secondary: M1 Max MacBook Pro 32GB (more headroom)
Community: M3/M4 Ultra with 128-512GB (the high-end use case)

The code should auto-detect available memory and GPU cores, then set sensible defaults. Users can override.

## MLX-specific considerations

- MLX uses lazy evaluation — arrays aren't computed until needed. Call `mx.eval()` at strategic points to control memory usage and force computation.
- Use `mx.compile()` to JIT-compile functions for better performance. The decorator form `@mx.compile` works on pure functions.
- Tensors are in row-major format by default. No explicit device management needed — MLX handles Apple GPU automatically.
- For attention: use `mlx.nn.MultiHeadAttention` or implement scaled dot-product attention manually. No FlashAttention equivalent but MLX's fused attention is efficient.
- Memory: unified memory means no CPU↔GPU transfer overhead, but the total pool is shared with the OS. Leave 4-6GB headroom on 16GB machines.
- Mixed precision: MLX handles float16 natively on Apple Silicon. Use it by default for training.

## PyTorch → MLX translation guide

| PyTorch | MLX |
|---------|-----|
| `torch.nn.Module` | `mlx.nn.Module` |
| `torch.nn.Linear` | `mlx.nn.Linear` |
| `torch.nn.Embedding` | `mlx.nn.Embedding` |
| `torch.nn.LayerNorm` | `mlx.nn.LayerNorm` / `mlx.nn.RMSNorm` |
| `F.scaled_dot_product_attention` | Manual implementation or `mlx.nn.MultiHeadAttention` |
| `torch.compile` | `mx.compile` |
| `torch.cuda.amp` | Not needed (MLX handles precision natively) |
| `torch.optim.AdamW` | `mlx.optimizers.AdamW` |
| `device="cuda"` | Remove (MLX auto-targets Apple GPU) |
| `model.parameters()` | `model.parameters()` (similar API) |
| `loss.backward()` | Use `mlx.nn.value_and_grad()` |
| `optimizer.step()` | `optimizer.update(model, grads)` |

## Critical difference: gradient computation

PyTorch uses `.backward()` on the loss tensor. MLX uses functional gradient computation:

```python
# PyTorch pattern
loss = compute_loss(model, batch)
loss.backward()
optimizer.step()

# MLX pattern  
loss_fn = mlx.nn.value_and_grad(model, compute_loss)
loss, grads = loss_fn(model, batch)
optimizer.update(model, grads)
mx.eval(model.parameters(), optimizer.state)
```

## The experiment loop protocol

1. Agent reads current train.py, results.tsv, and recent git log
2. Agent forms a hypothesis about what change might improve val_bpb
3. Agent edits train.py to implement the change (ONE change at a time)
4. Agent runs: `uv run train.py > run.log 2>&1`
5. Agent checks: `grep "^val_bpb" run.log`
   - If empty → training crashed. Read `tail -n 50 run.log` for error. Revert.
   - If val_bpb improved → `git add train.py && git commit -m "description of change"`
   - If val_bpb same or worse → `git checkout train.py` (revert)
6. Agent records result in results.tsv
7. Repeat from step 1

## Metric

`val_bpb` — validation bits per byte. Lower is better. Vocabulary-size-independent so architectural changes are fairly compared. The harness in prepare.py computes this.

## Coding standards for this project

- Keep train.py under 800 lines. If it grows beyond that, the agent loses effectiveness.
- Use MLX idioms, not PyTorch idioms translated to MLX.
- All training must complete within the 5-minute wall clock budget.
- The prepare.py file must not be modified by the experiment agent.
- Every successful experiment gets a descriptive git commit message explaining what was changed and why.
- Results.tsv stays untracked by git — it's a local log, not part of the committed codebase.

## Recommended defaults for M4 16GB

```python
DEPTH = 4
VOCAB_SIZE = 4096
MAX_SEQ_LEN = 256
TOTAL_BATCH_SIZE = 2**14  # 16384
DEVICE_BATCH_SIZE = 16
WINDOW_PATTERN = "L"
EVAL_TOKENS = 100_000
TRAINING_TIME_BUDGET = 300  # 5 minutes in seconds
```

These are starting points. The agent will experiment with all of them.

## What NOT to do

- Don't let the agent modify prepare.py
- Don't let the agent change the evaluation methodology
- Don't let the agent extend the 5-minute training budget
- Don't let the agent use tee or print training output to stdout (floods context)
- Don't commit results.tsv to git
- Don't run two training processes simultaneously on the same GPU
