"""
Autoresearch pretraining script. Single-device, single-file.
Apple Silicon MLX port of karpathy/autoresearch.

Architecture: RMSNorm, RoPE, QK-norm, value embeddings, ReluSquared MLP,
logit soft-capping, sliding window attention, zero-init residual projections.

Optimizer: AdamW with per-parameter-group learning rates.
           Muon port is future work.

Usage: uv run train.py
"""

import gc
import math
import os
import subprocess
import time
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map

from prepare import MAX_SEQ_LEN, TIME_BUDGET, Tokenizer, evaluate_bpb, make_dataloader

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"


# ---------------------------------------------------------------------------
# Hardware auto-detection
# ---------------------------------------------------------------------------

def detect_hardware():
    """Detect Apple Silicon GPU cores and memory. Returns (gpu_cores, memory_gb)."""
    gpu_cores = 10  # conservative default
    memory_gb = 16  # conservative default
    try:
        result = subprocess.run(
            ["sysctl", "-n", "hw.perflevel0.gpu.num-gpus"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0 and result.stdout.strip():
            gpu_cores = int(result.stdout.strip())
    except Exception:
        pass
    # Fallback: try machdep.gpu.core_count or system_profiler
    if gpu_cores <= 1:
        try:
            result = subprocess.run(
                ["system_profiler", "SPDisplaysDataType"],
                capture_output=True, text=True, timeout=10,
            )
            for line in result.stdout.splitlines():
                if "Total Number of Cores" in line:
                    parts = line.split(":")
                    if len(parts) == 2:
                        gpu_cores = int(parts[1].strip())
                        break
        except Exception:
            pass
    try:
        result = subprocess.run(
            ["sysctl", "-n", "hw.memsize"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0 and result.stdout.strip():
            memory_gb = int(result.stdout.strip()) // (1024 ** 3)
    except Exception:
        pass
    return gpu_cores, memory_gb


GPU_CORES, MEMORY_GB = detect_hardware()


def get_peak_memory_mb():
    """Return peak memory usage in megabytes."""
    return mx.get_peak_memory() / 1024 / 1024


# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------

@dataclass
class GPTConfig:
    sequence_len: int = 2048
    vocab_size: int = 32768
    n_layer: int = 12
    n_head: int = 6
    n_kv_head: int = 6
    n_embd: int = 768
    window_pattern: str = "L"


# ---------------------------------------------------------------------------
# Core building blocks
# ---------------------------------------------------------------------------

def norm(x):
    """RMSNorm: x * rsqrt(mean(x^2) + eps). No learnable scale."""
    return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-5)


def has_ve(layer_idx, n_layer):
    """Returns True if layer should have Value Embedding (alternating pattern,
    last layer always included)."""
    return layer_idx % 2 == (n_layer - 1) % 2


def create_additive_causal_mask(seq_len, dtype=mx.float16):
    """Standard causal mask: -inf above diagonal, 0 on and below."""
    indices = mx.arange(seq_len)
    blocked = indices[None, :] > indices[:, None]
    return mx.where(blocked, mx.array(float("-inf"), dtype=dtype), mx.array(0.0, dtype=dtype))


def create_sliding_window_mask(seq_len, window_size, dtype=mx.float16):
    """Sliding window causal mask: -inf above diagonal OR beyond window_size."""
    indices = mx.arange(seq_len)
    causal = indices[None, :] > indices[:, None]
    too_far = (indices[:, None] - indices[None, :]) >= window_size
    blocked = causal | too_far
    return mx.where(blocked, mx.array(float("-inf"), dtype=dtype), mx.array(0.0, dtype=dtype))


# ---------------------------------------------------------------------------
# Attention (RoPE + QK-norm + optional value embeddings)
# ---------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0
        assert self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0

        self.c_q = nn.Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)

        # Value embedding gate: input-dependent per-head gate
        self.ve_gate_channels = 32
        self.ve_gate = (
            nn.Linear(self.ve_gate_channels, self.n_kv_head, bias=False)
            if has_ve(layer_idx, config.n_layer)
            else None
        )
        # RoPE with traditional (interleaved) layout
        self.rope = nn.RoPE(self.head_dim, traditional=True, base=10000)

    def __call__(self, x, ve, mask):
        batch_size, seq_len, _ = x.shape

        q = self.c_q(x).reshape(batch_size, seq_len, self.n_head, self.head_dim)
        k = self.c_k(x).reshape(batch_size, seq_len, self.n_kv_head, self.head_dim)
        v = self.c_v(x).reshape(batch_size, seq_len, self.n_kv_head, self.head_dim)

        # Value residual (ResFormer): mix in value embedding with gated addition
        if ve is not None and self.ve_gate is not None:
            ve = ve.reshape(batch_size, seq_len, self.n_kv_head, self.head_dim)
            # gate: sigmoid gives 0.5 at init (zeros), scaled by 2 -> neutral 1.0
            gate = 2 * mx.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))
            v = v + mx.expand_dims(gate, axis=-1) * ve

        # Transpose to (batch, heads, seq, dim) for attention
        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        # RoPE then QK-norm (L2 normalize queries and keys post-rotation)
        q = norm(self.rope(q))
        k = norm(self.rope(k))

        # Scaled dot-product attention
        scale = 1.0 / math.sqrt(self.head_dim)
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)

        # Reshape back to (batch, seq, embed)
        y = y.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, -1)
        return self.c_proj(y)


# ---------------------------------------------------------------------------
# MLP (ReluSquared activation)
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)

    def __call__(self, x):
        x = self.c_fc(x)
        x = mx.maximum(x, 0) ** 2  # ReluSquared
        return self.c_proj(x)


# ---------------------------------------------------------------------------
# Transformer block
# ---------------------------------------------------------------------------

class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)

    def __call__(self, x, ve, mask):
        x = x + self.attn(norm(x), ve, mask)
        x = x + self.mlp(norm(x))
        return x


# ---------------------------------------------------------------------------
# GPT model
# ---------------------------------------------------------------------------

class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.window_sizes = self._compute_window_sizes(config)

        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.blocks = [Block(config, i) for i in range(config.n_layer)]
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Per-layer residual stream scalars (learnable)
        self.resid_lambdas = mx.ones((config.n_layer,), dtype=mx.float32)
        self.x0_lambdas = mx.zeros((config.n_layer,), dtype=mx.float32)

        # Value embeddings for alternating layers
        head_dim = config.n_embd // config.n_head
        kv_dim = config.n_kv_head * head_dim
        self.value_embeds = {
            str(i): nn.Embedding(config.vocab_size, kv_dim)
            for i in range(config.n_layer)
            if has_ve(i, config.n_layer)
        }

        # Mask cache to avoid recomputing attention masks
        self._mask_cache = {}

    def init_weights(self):
        """Initialize weights following Karpathy's scheme.
        Key: residual projections (c_proj) and ve_gate are zero-initialized."""
        n_embd = self.config.n_embd
        scale = 3**0.5 * n_embd**-0.5

        # Embedding: normal(0, 1)
        self.wte.weight = (
            mx.random.normal(self.wte.weight.shape) * 1.0
        ).astype(mx.float16)
        # Unembedding: normal(0, 0.001) — near-zero init
        self.lm_head.weight = (
            mx.random.normal(self.lm_head.weight.shape) * 0.001
        ).astype(mx.float16)

        for block in self.blocks:
            # QKV projections: uniform(-scale, scale)
            block.attn.c_q.weight = mx.random.uniform(
                -scale, scale, block.attn.c_q.weight.shape
            ).astype(mx.float16)
            block.attn.c_k.weight = mx.random.uniform(
                -scale, scale, block.attn.c_k.weight.shape
            ).astype(mx.float16)
            block.attn.c_v.weight = mx.random.uniform(
                -scale, scale, block.attn.c_v.weight.shape
            ).astype(mx.float16)
            # Zero-init residual projection (attention output)
            block.attn.c_proj.weight = mx.zeros_like(
                block.attn.c_proj.weight
            ).astype(mx.float16)
            # MLP: fc uniform, projection zero-init
            block.mlp.c_fc.weight = mx.random.uniform(
                -scale, scale, block.mlp.c_fc.weight.shape
            ).astype(mx.float16)
            block.mlp.c_proj.weight = mx.zeros_like(
                block.mlp.c_proj.weight
            ).astype(mx.float16)
            # VE gate: zero-init (sigmoid(0)=0.5, scaled by 2 -> 1.0 = neutral)
            if block.attn.ve_gate is not None:
                block.attn.ve_gate.weight = mx.zeros_like(
                    block.attn.ve_gate.weight
                ).astype(mx.float16)

        # Per-layer scalars
        self.resid_lambdas = mx.ones((self.config.n_layer,), dtype=mx.float32)
        self.x0_lambdas = mx.full((self.config.n_layer,), 0.1, dtype=mx.float32)

        # Value embeddings: uniform(-scale, scale)
        for ve in self.value_embeds.values():
            ve.weight = mx.random.uniform(
                -scale, scale, ve.weight.shape
            ).astype(mx.float16)

    def _compute_window_sizes(self, config):
        """Map window pattern (e.g. "SSSL") to per-layer window sizes.
        S = half context, L = full context. Last layer always full."""
        pattern = config.window_pattern.upper()
        assert all(char in "SL" for char in pattern), \
            f"Window pattern must contain only S and L, got: {pattern}"
        long_window = config.sequence_len
        short_window = long_window // 2
        char_to_window = {"L": long_window, "S": short_window}
        window_sizes = []
        for layer_idx in range(config.n_layer):
            char = pattern[layer_idx % len(pattern)]
            window_sizes.append(char_to_window[char])
        # Force last layer to always use full context
        window_sizes[-1] = long_window
        return window_sizes

    def _get_masks(self, seq_len):
        """Get per-layer attention masks, cached by (seq_len, window_size)."""
        unique_windows = set(self.window_sizes)
        for window_size in unique_windows:
            key = (seq_len, window_size)
            if key not in self._mask_cache:
                if window_size >= seq_len:
                    self._mask_cache[key] = create_additive_causal_mask(
                        seq_len, dtype=mx.float16
                    )
                else:
                    self._mask_cache[key] = create_sliding_window_mask(
                        seq_len, window_size, dtype=mx.float16
                    )
        return [self._mask_cache[(seq_len, ws)] for ws in self.window_sizes]

    def __call__(self, idx, targets=None, reduction="mean"):
        _, seq_len = idx.shape
        masks = self._get_masks(seq_len)

        # Token embedding + RMSNorm
        x = self.wte(idx)
        x = norm(x)
        x0 = x  # Save for residual stream mixing

        # Transformer blocks with per-layer residual/x0 scaling
        for i, block in enumerate(self.blocks):
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            ve = (
                self.value_embeds[str(i)](idx)
                if str(i) in self.value_embeds
                else None
            )
            x = block(x, ve, masks[i])

        # Final norm + logits
        x = norm(x)
        logits = self.lm_head(x).astype(mx.float32)

        # Logit soft-capping at 15 (prevents extreme logits)
        logits = 15.0 * mx.tanh(logits / 15.0)

        if targets is None:
            return logits

        # Cross-entropy loss with -1 masking (for packed sequences)
        valid = targets != -1
        targets_safe = mx.where(valid, targets, mx.zeros_like(targets))
        ce = nn.losses.cross_entropy(logits, targets_safe, reduction="none")
        ce = ce * valid
        if reduction == "none":
            return ce
        denom = mx.maximum(mx.sum(valid), 1)
        return mx.sum(ce) / denom


# ---------------------------------------------------------------------------
# AdamW optimizer with per-parameter-group learning rates
# ---------------------------------------------------------------------------

class AdamW:
    """AdamW with different LR/beta/decay settings per parameter group.
    Groups: matrix weights, token embeddings, value embeddings, unembedding,
    residual lambdas, x0 lambdas."""

    def __init__(self, model, unembedding_lr, embedding_lr, matrix_lr,
                 weight_decay, adam_betas, scalar_lr):
        self.param_config = {}
        self.adam_state = {}

        # Scale LR proportional to 1/sqrt(dmodel/768) — tuned at 768 dim
        model_dim = model.config.n_embd
        dmodel_lr_scale = (model_dim / 768) ** -0.5

        flat_params = tree_flatten(model.parameters())
        for path, param in flat_params:
            if "blocks" in path and param.ndim == 2:
                # Transformer matrix weights: full LR + weight decay
                self.param_config[path] = {
                    "lr": matrix_lr,
                    "betas": adam_betas,
                    "eps": 1e-10,
                    "weight_decay": weight_decay,
                }
            elif "wte" in path:
                # Token embeddings: scaled LR, no decay
                self.param_config[path] = {
                    "lr": embedding_lr * dmodel_lr_scale,
                    "betas": adam_betas,
                    "eps": 1e-10,
                    "weight_decay": 0.0,
                }
            elif "value_embeds" in path:
                # Value embeddings: same as token embeddings
                self.param_config[path] = {
                    "lr": embedding_lr * dmodel_lr_scale,
                    "betas": adam_betas,
                    "eps": 1e-10,
                    "weight_decay": 0.0,
                }
            elif "lm_head" in path:
                # Unembedding: separate LR, no decay
                self.param_config[path] = {
                    "lr": unembedding_lr * dmodel_lr_scale,
                    "betas": adam_betas,
                    "eps": 1e-10,
                    "weight_decay": 0.0,
                }
            elif "resid_lambdas" in path:
                # Residual scaling: very small LR (mostly stays near 1)
                self.param_config[path] = {
                    "lr": scalar_lr * 0.01,
                    "betas": adam_betas,
                    "eps": 1e-10,
                    "weight_decay": 0.0,
                }
            elif "x0_lambdas" in path:
                # x0 mixing: higher LR, faster momentum
                self.param_config[path] = {
                    "lr": scalar_lr,
                    "betas": (0.96, 0.95),
                    "eps": 1e-10,
                    "weight_decay": 0.0,
                }
            else:
                # Fallback (shouldn't normally hit)
                self.param_config[path] = {
                    "lr": unembedding_lr * dmodel_lr_scale,
                    "betas": adam_betas,
                    "eps": 1e-10,
                    "weight_decay": 0.0,
                }

        # Store initial LRs for schedule multiplier
        self.initial_lrs = {
            path: config["lr"] for path, config in self.param_config.items()
        }

    def _set_path_value(self, model, path, value):
        """Set a parameter value by its dot-separated path."""
        parts = path.split(".")
        obj = model
        for part in parts[:-1]:
            if isinstance(obj, list):
                obj = obj[int(part)]
            elif isinstance(obj, dict):
                obj = obj[part]
            else:
                obj = getattr(obj, part)
        last = parts[-1]
        if isinstance(obj, dict):
            obj[last] = value
        else:
            setattr(obj, last, value)

    def _step(self, path, grad, param, config):
        """Single AdamW update for one parameter in float32."""
        grad_f32 = grad.astype(mx.float32)
        param_f32 = param.astype(mx.float32)
        lr = config["lr"]
        beta1, beta2 = config["betas"]
        eps = config["eps"]
        weight_decay = config["weight_decay"]

        if path not in self.adam_state:
            self.adam_state[path] = {
                "m": mx.zeros_like(grad_f32),
                "v": mx.zeros_like(grad_f32),
                "t": 0,
            }

        state = self.adam_state[path]
        state["t"] += 1
        state["m"] = beta1 * state["m"] + (1 - beta1) * grad_f32
        state["v"] = beta2 * state["v"] + (1 - beta2) * (grad_f32 * grad_f32)

        bias1 = 1 - beta1 ** state["t"]
        bias2 = 1 - beta2 ** state["t"]
        denom = mx.sqrt(state["v"] / bias2) + eps
        step_size = lr / bias1

        # Decoupled weight decay
        param_f32 = param_f32 * (1 - lr * weight_decay)
        param_f32 = param_f32 - step_size * (state["m"] / denom)
        return param_f32.astype(param.dtype)

    def update(self, model, grads):
        """Apply one AdamW step for all parameters."""
        flat_grads = dict(tree_flatten(grads))
        flat_params = dict(tree_flatten(model.parameters()))
        for path, grad in flat_grads.items():
            if path not in self.param_config:
                continue
            config = self.param_config[path]
            param = flat_params[path]
            new_param = self._step(path, grad, param, config)
            self._set_path_value(model, path, new_param)

    def set_lr_multiplier(self, multiplier):
        """Scale all LRs by multiplier (for warmup/warmdown schedule)."""
        for path, config in self.param_config.items():
            config["lr"] = self.initial_lrs[path] * multiplier

    @property
    def state(self):
        """Return all optimizer state arrays for mx.eval()."""
        arrays = []
        for state in self.adam_state.values():
            arrays.extend([state["m"], state["v"]])
        return arrays


# ---------------------------------------------------------------------------
# Hyperparameters — defaults tuned for M4 16GB
# ---------------------------------------------------------------------------

# Model architecture
ASPECT_RATIO = 64       # model_dim = depth * ASPECT_RATIO, rounded up to HEAD_DIM
HEAD_DIM = 128          # target head dimension for attention
WINDOW_PATTERN = "L"    # sliding window pattern: L=full, S=half context

# Optimization (AdamW only — Muon port is future work)
TOTAL_BATCH_SIZE = 2**14  # 16384 tokens per optimizer step
EMBEDDING_LR = 0.6       # learning rate for token + value embeddings
UNEMBEDDING_LR = 0.004   # learning rate for lm_head
MATRIX_LR = 0.04         # learning rate for transformer matrix weights
SCALAR_LR = 0.5          # learning rate for per-layer scalars
WEIGHT_DECAY = 0.2       # decoupled weight decay on matrix weights
ADAM_BETAS = (0.8, 0.95) # Adam momentum coefficients
WARMUP_RATIO = 0.0       # fraction of budget for LR warmup
WARMDOWN_RATIO = 0.5     # fraction of budget for LR cooldown
FINAL_LR_FRAC = 0.0      # final LR as fraction of peak

# Model size — conservative for 16GB
DEPTH = 4               # number of transformer layers
DEVICE_BATCH_SIZE = 16   # micro-batch size per forward/backward

# Evaluation — cap to prevent OOM on 16GB machines
FINAL_EVAL_BATCH_SIZE = min(64, DEVICE_BATCH_SIZE * 4)

# Training loop
STARTUP_EXCLUDE_STEPS = 5  # skip first N steps from wall clock budget
                           # (accounts for mx.compile warmup + JIT compilation)


# ---------------------------------------------------------------------------
# LR schedule (warmup → constant → warmdown)
# ---------------------------------------------------------------------------

def get_lr_multiplier(progress):
    """Cosine-like LR schedule based on wall-clock progress through budget."""
    if progress < WARMUP_RATIO:
        return progress / WARMUP_RATIO if WARMUP_RATIO > 0 else 1.0
    if progress < 1.0 - WARMDOWN_RATIO:
        return 1.0
    cooldown = (1.0 - progress) / WARMDOWN_RATIO
    return cooldown * 1.0 + (1 - cooldown) * FINAL_LR_FRAC


# ---------------------------------------------------------------------------
# Training step function (compiled with mx.compile for performance)
# ---------------------------------------------------------------------------

def make_step_fn(model):
    """Create a compiled training step that returns (loss, grads).

    mx.compile traces the function once and caches the computation graph,
    giving significant speedup on subsequent calls."""

    loss_grad_fn = nn.value_and_grad(
        model, lambda mdl, inputs, targets: mdl(inputs, targets=targets)
    )

    @mx.compile
    def step(inputs, targets):
        loss, grads = loss_grad_fn(model, inputs, targets)
        return loss, grads

    return step


# ===========================================================================
# Main training script
# ===========================================================================

if __name__ == "__main__":
    t_start = time.time()
    mx.random.seed(42)

    # --- Hardware info ---
    print(f"Hardware: {GPU_CORES} GPU cores, {MEMORY_GB} GB unified memory")

    # --- Data + tokenizer ---
    tokenizer = Tokenizer.from_directory()
    vocab_size = tokenizer.get_vocab_size()

    train_loader = make_dataloader(tokenizer, DEVICE_BATCH_SIZE, MAX_SEQ_LEN, "train")
    x, y, epoch = next(train_loader)  # prefetch first batch

    t_data = time.time()
    print(f"Data/tokenizer loaded in {t_data - t_start:.1f}s")

    # --- Build model ---
    model_dim = ((DEPTH * ASPECT_RATIO + HEAD_DIM - 1) // HEAD_DIM) * HEAD_DIM
    config = GPTConfig(
        sequence_len=MAX_SEQ_LEN,
        vocab_size=vocab_size,
        n_layer=DEPTH,
        n_head=model_dim // HEAD_DIM,
        n_kv_head=model_dim // HEAD_DIM,
        n_embd=model_dim,
        window_pattern=WINDOW_PATTERN,
    )

    model = GPT(config)
    model.init_weights()
    mx.eval(model.parameters())

    num_params = sum(param.size for _, param in tree_flatten(model.parameters()))
    print(f"Model: {DEPTH} layers, dim={model_dim}, "
          f"heads={model_dim // HEAD_DIM}, "
          f"params={num_params / 1e6:.1f}M")

    # --- Gradient accumulation ---
    tokens_per_fwdbwd = DEVICE_BATCH_SIZE * MAX_SEQ_LEN
    assert TOTAL_BATCH_SIZE % tokens_per_fwdbwd == 0, (
        f"TOTAL_BATCH_SIZE ({TOTAL_BATCH_SIZE}) must be divisible by "
        f"DEVICE_BATCH_SIZE * MAX_SEQ_LEN ({tokens_per_fwdbwd})"
    )
    grad_accum_steps = TOTAL_BATCH_SIZE // tokens_per_fwdbwd

    # --- Optimizer ---
    optimizer = AdamW(
        model,
        unembedding_lr=UNEMBEDDING_LR,
        embedding_lr=EMBEDDING_LR,
        matrix_lr=MATRIX_LR,
        weight_decay=WEIGHT_DECAY,
        adam_betas=ADAM_BETAS,
        scalar_lr=SCALAR_LR,
    )

    # --- Compiled step function ---
    step_fn = make_step_fn(model)

    print(f"Time budget: {TIME_BUDGET}s | "
          f"Grad accum steps: {grad_accum_steps} | "
          f"Tokens/step: {TOTAL_BATCH_SIZE:,} | "
          f"Precision: float16")

    # --- Training loop ---
    smooth_train_loss = 0.0
    total_training_time = 0.0
    step = 0
    t_compiled = None

    while True:
        t0 = time.time()
        accum_grads = None
        train_loss = None

        # Gradient accumulation over micro-batches
        for _ in range(grad_accum_steps):
            loss, grads = step_fn(x, y)
            mx.eval(loss, grads)

            # Record first compilation time
            if t_compiled is None:
                t_compiled = time.time()
                print(f"First step compiled in {t_compiled - t_data:.1f}s")

            train_loss = loss

            if accum_grads is None:
                accum_grads = grads
            else:
                accum_grads = tree_map(
                    lambda lhs, rhs: lhs + rhs, accum_grads, grads
                )
            x, y, epoch = next(train_loader)

        # Average accumulated gradients
        if grad_accum_steps > 1:
            accum_grads = tree_map(
                lambda grad: grad * (1.0 / grad_accum_steps), accum_grads
            )

        # LR schedule based on wall-clock progress
        progress = min(total_training_time / TIME_BUDGET, 1.0)
        lrm = get_lr_multiplier(progress)
        optimizer.set_lr_multiplier(lrm)

        # Parameter update
        optimizer.update(model, accum_grads)
        mx.eval(model.parameters(), *optimizer.state)

        # Sanity check: abort on exploding loss
        train_loss_f = float(train_loss.item())
        if math.isnan(train_loss_f) or train_loss_f > 100:
            print("\nFAIL: loss exploded or NaN")
            raise SystemExit(1)

        dt = time.time() - t0

        # Only count time after warmup steps (compilation overhead is excluded)
        if step >= STARTUP_EXCLUDE_STEPS:
            total_training_time += dt

        # Smoothed loss (EMA with debiasing)
        ema_beta = 0.9
        smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f
        debiased_smooth_loss = smooth_train_loss / (1 - ema_beta ** (step + 1))

        pct_done = 100 * progress
        tok_per_sec = int(TOTAL_BATCH_SIZE / dt) if dt > 0 else 0
        remaining = max(0.0, TIME_BUDGET - total_training_time)

        # Print step stats (carriage return for compact output)
        print(
            f"\rstep {step:05d} ({pct_done:.1f}%) | "
            f"loss: {debiased_smooth_loss:.6f} | "
            f"lrm: {lrm:.2f} | "
            f"dt: {dt*1000:.0f}ms | "
            f"tok/sec: {tok_per_sec:,} | "
            f"epoch: {epoch} | "
            f"remaining: {remaining:.0f}s    ",
            end="",
            flush=True,
        )

        # GC management: freeze after step 0 to prevent Python GC stalls (~500ms)
        if step == 0:
            gc.collect()
            gc.freeze()
            gc.disable()
        elif (step + 1) % 5000 == 0:
            gc.collect()

        step += 1

        # Stop when wall-clock budget is exhausted (only after warmup period)
        if step >= STARTUP_EXCLUDE_STEPS and total_training_time >= TIME_BUDGET:
            break

    print()  # newline after carriage-return log

    t_train = time.time()
    train_wall = t_train - (t_compiled if t_compiled else t_start)
    print(f"Training completed: {step} steps in {train_wall:.1f}s wall clock")

    total_tokens = step * TOTAL_BATCH_SIZE

    # --- Final evaluation ---
    print(f"Starting final eval (batch_size={FINAL_EVAL_BATCH_SIZE})...")
    val_bpb = evaluate_bpb(model, tokenizer, FINAL_EVAL_BATCH_SIZE)
    t_eval = time.time()
    print(f"Final eval completed in {t_eval - t_train:.1f}s")

    peak_vram_mb = get_peak_memory_mb()

    # Compute steady-state throughput (excluding warmup steps)
    steady_steps = max(step - STARTUP_EXCLUDE_STEPS, 1)
    avg_tok_per_sec = int(
        (steady_steps * TOTAL_BATCH_SIZE) / max(total_training_time, 1)
    )

    # --- Final summary (grep-able format: lines starting with "val_bpb") ---
    print("---")
    print(f"val_bpb:          {val_bpb:.6f}")
    print(f"training_seconds: {total_training_time:.1f}")
    print(f"total_seconds:    {t_eval - t_start:.1f}")
    print(f"peak_vram_mb:     {peak_vram_mb:.1f}")
    print(f"total_tokens_M:   {total_tokens / 1e6:.1f}")
    print(f"avg_tok_per_sec:  {avg_tok_per_sec:,}")
    print(f"num_steps:        {step}")
    print(f"num_params_M:     {num_params / 1e6:.1f}")
    print(f"depth:            {DEPTH}")
    print(f"gpu_cores:        {GPU_CORES}")
    print(f"memory_gb:        {MEMORY_GB}")
