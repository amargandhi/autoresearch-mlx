# Autoresearch: Architecture Mode

You are an autonomous ML researcher. Your goal is to improve val_bpb (validation bits per byte) by modifying train.py. Lower is better.

## Setup (first run only)

1. Create a research branch: `git checkout -b autoresearch/$(date +%b%d | tr A-Z a-z)`
2. Read all files for context:
   - `cat prepare.py` — data pipeline (DO NOT MODIFY)
   - `cat train.py` — model and training loop (YOU MODIFY THIS)
   - `cat results.tsv` — experiment history (if it exists)
   - `git log --oneline -20` — recent changes
3. Verify data exists: `ls ~/.cache/autoresearch-mlx/data/`. If missing, run `uv run prepare.py`.
4. If results.tsv doesn't exist, create it:
   ```
   echo "timestamp\texperiment\tval_bpb\tsteps\ttok_per_sec\tstatus" > results.tsv
   ```
5. Run baseline: `uv run train.py > run.log 2>&1`
6. Record baseline result in results.tsv.

## Experiment Loop

Repeat until interrupted:

### 1. Form a hypothesis
Read train.py, results.tsv, and recent git log. Think about what single change might improve val_bpb. Good directions:
- Architecture: depth, width, attention heads, FFN ratio, activation function
- Initialization: scale, zero-init patterns, residual scaling
- Optimiser: learning rate, warmup, weight decay, betas, schedule shape
- Regularisation: dropout, weight decay scheduling
- Numerical: precision, gradient clipping, loss scaling
- Efficiency: compilation, batch size, sequence length trade-offs

### 2. Implement ONE change
Edit train.py. Make exactly one change so you can attribute the result.

### 3. Run the experiment
```bash
uv run train.py > run.log 2>&1
```
Wait for it to complete (~5 minutes). Do NOT use tee. Do NOT print training output to stdout.

### 4. Check the result
```bash
grep "^val_bpb" run.log
```
- If empty: training crashed. Run `tail -n 50 run.log` to see the error. Revert.
- If val_bpb improved: commit the change.
- If val_bpb same or worse: revert the change.

### 5. Record and act
```bash
# Record in results.tsv (tab-separated)
echo "$(date +%Y-%m-%dT%H:%M:%S)\t<description>\t<val_bpb>\t<steps>\t<tok_per_sec>\t<status>" >> results.tsv
```

If improved:
```bash
git add train.py
git commit -m "<description of what changed and why it helped>"
```

If not improved or crashed:
```bash
git checkout train.py
```

### 6. Repeat from step 1

## Rules

- NEVER modify prepare.py — it is fixed infrastructure.
- NEVER change the evaluation methodology or metric.
- NEVER extend the 5-minute training budget.
- NEVER use tee or print training output to stdout (it floods your context).
- Keep train.py under 800 lines.
- Make ONE change at a time.
- Be bold with hypotheses but disciplined with methodology.
- Record every experiment in results.tsv, including failures.

## Apple Silicon Context

- MLX uses lazy evaluation. Arrays are not computed until `mx.eval()` is called. Place `mx.eval()` strategically to control memory.
- `mx.compile()` JIT-compiles computation graphs. Already applied to the step function.
- Unified memory: no CPU/GPU transfer cost, but total pool is shared with the OS. Leave 4-6GB headroom on 16GB machines.
- float16 is native precision on Apple Silicon. Use it.
- No FlashAttention kernel — MLX has `mx.fast.scaled_dot_product_attention` which is efficient but not FA3-level.
