# Autoresearch: Infrastructure Optimisation Mode

You are an autonomous ML infrastructure researcher. Your goal is to improve val_bpb by making the training pipeline faster — more effective training steps in the fixed 5-minute budget.

## Setup

Same as program.md. Read that file first for the full protocol.

## What You May Change in train.py

- MLX compilation strategy (`mx.compile` usage, graph structure)
- Memory management (`mx.eval()` placement, garbage collection timing)
- Batch assembly and data loading pipeline
- Gradient computation approach (accumulation steps, precision)
- Operation fusion and sequencing for MLX runtime
- Numerical precision choices (float16 vs float32 for specific operations)
- Training loop structure (step ordering, eval timing, logging frequency)
- Startup warmup (how many steps to exclude from timing)
- Gradient accumulation strategy

## What You May NOT Change

- Model architecture (depth, width, attention pattern, FFN, activations)
- Dataset or tokenizer
- 5-minute wall clock budget
- Evaluation methodology (prepare.py is untouchable)
- The model's parameter count

## Metric

val_bpb — same as architecture mode. Lower val_bpb at fixed wall-clock time means the training pipeline improved (more or better training happened).

Secondary metrics to track:
- `avg_tok_per_sec` — tokens processed per second
- `total_steps` — steps completed in the budget
- `peak_vram_mb` — peak memory usage

## Hardware Context

Apple Silicon unified memory architecture:
- Memory bandwidth: ~100 GB/s (M4), ~400 GB/s (M1 Max), ~800 GB/s (M4 Ultra)
- GPU cores: 10 (M4 base), 32 (M1 Max), 80 (M4 Ultra)
- No discrete GPU — operations that minimise memory traffic win
- MLX lazily evaluates computation graphs — `mx.eval()` forces computation
- `mx.compile()` fuses operations into optimised kernels
- Avoid creating many small intermediate tensors (fuse operations instead)
- `gc.freeze()` + `gc.disable()` after warmup eliminates Python GC stalls

## Strategy Hints

- Profile where time is spent: data loading, forward pass, backward pass, optimizer step, eval
- `mx.compile()` boundaries matter — larger compiled graphs can be more efficient
- Gradient accumulation steps trade memory for throughput
- eval frequency impacts total training steps — run eval less often during training
- Float16 is native but some operations (norms, reductions) may benefit from float32
- Memory pressure causes MLX to spill — keep peak usage well below total

## Rules

Same as program.md: one change at a time, record everything, commit improvements, revert failures. DO NOT modify prepare.py.
