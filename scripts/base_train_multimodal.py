"""
Multimodal SLM Pretraining on COCO Captions.

Extends nanochat's base_train.py for Phase 1 text-only pretraining on COCO 2017
captions. In Phase 2, multimodal vision-language capabilities will be added.

Usage (single GPU / CPU):
    python -m scripts.base_train_multimodal

Usage (distributed, torchrun):
    torchrun --nproc_per_node=2 -m scripts.base_train_multimodal

    # Multi-node example:
    torchrun --nproc_per_node=8 --nnodes=2 -m scripts.base_train_multimodal

For quick local testing on limited hardware:
    python -m scripts.base_train_multimodal \
        --model=mini --device-batch-size=4 --num-iterations=100 \
        --max-seq-len=256 --eval-every=50 --sample-every=50
"""

import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

import gc
import json
import time
import math
import argparse
import tiktoken

import torch
import torch.nn.functional as F
import torch.distributed as dist

from dataclasses import asdict
from contextlib import contextmanager

import wandb

from nanochat.gpt import GPT, GPTConfig, get_small_config, get_tiny_config, get_mini_config
from nanochat.common import (
    compute_init, compute_cleanup, print0, DummyWandb, print_banner,
    get_base_dir, autodetect_device_type, get_peak_flops,
    COMPUTE_DTYPE, COMPUTE_DTYPE_REASON,
    is_ddp_requested, is_ddp_initialized, get_dist_info,
    wrap_model_for_ddp, reduce_tensor, ddp_barrier,
    TrainConfig, DistributedConfig,
)
from nanochat.coco_dataset import COCOCaptionsDataset, create_dataloader, print_dataset_stats

print_banner()

# -----------------------------------------------------------------------------
# CLI arguments

MODEL_CHOICES = ["small", "tiny", "mini"]
CONFIG_MAP = {
    "small": get_small_config,
    "tiny": get_tiny_config,
    "mini": get_mini_config,
}

parser = argparse.ArgumentParser(description="Pretrain multimodal SLM on COCO captions")

# Model
parser.add_argument("--model", type=str, default="small",
                    choices=MODEL_CHOICES,
                    help="GPT model size (small ~235M, tiny ~84M, mini ~55M params)")
parser.add_argument("--max-seq-len", type=int, default=512,
                    help="Max sequence length (context window)")

# Data
parser.add_argument("--dataset-split", type=str, default="train",
                    help="Dataset split for training")
parser.add_argument("--val-split", type=str, default="validation",
                    help="Dataset split for validation")
parser.add_argument("--max-length", type=int, default=512,
                    help="Max caption token length (truncation)")
parser.add_argument("--num-workers", type=int, default=4,
                    help="DataLoader num_workers")

# Batch & Accumulation
parser.add_argument("--device-batch-size", type=int, default=8,
                    help="Per-device batch size")
parser.add_argument("--grad-accum-steps", type=int, default=1,
                    help="Gradient accumulation steps")
parser.add_argument("--total-batch-size", type=int, default=-1,
                    help="Total batch size in tokens (-1 = auto)")

# Optimizer
parser.add_argument("--matrix-lr", type=float, default=0.02,
                    help="Learning rate for Muon optimizer (matrix params)")
parser.add_argument("--embedding-lr", type=float, default=0.3,
                    help="Learning rate for embedding params")
parser.add_argument("--unembedding-lr", type=float, default=0.008,
                    help="Learning rate for lm_head params")
parser.add_argument("--weight-decay", type=float, default=0.28,
                    help="Weight decay for Muon")
parser.add_argument("--scalar-lr", type=float, default=0.5,
                    help="Learning rate for scalar params")
parser.add_argument("--warmup-steps", type=int, default=40,
                    help="LR warmup steps")
parser.add_argument("--warmdown-ratio", type=float, default=0.65,
                    help="Warmdown as fraction of total steps")
parser.add_argument("--final-lr-frac", type=float, default=0.05,
                    help="Final LR as fraction of initial")

# Training horizon
parser.add_argument("--num-iterations", type=int, default=-1,
                    help="Number of training iterations (-1 = auto from tokens:param ratio)")
parser.add_argument("--target-param-data-ratio", type=float, default=20.0,
                    help="Chinchilla-optimal tokens:param ratio (default: 20)")
parser.add_argument("--max-train-iters", type=int, default=10000,
                    help="Max iterations when auto-calculating")

# Evaluation & Logging
parser.add_argument("--eval-every", type=int, default=500,
                    help="Eval loss every N steps (-1 = disable)")
parser.add_argument("--sample-every", type=int, default=2000,
                    help="Sample from model every N steps (-1 = disable)")
parser.add_argument("--save-every", type=int, default=-1,
                    help="Save checkpoint every N steps (-1 = only at end)")
parser.add_argument("--run", type=str, default="dummy",
                    help="wandb run name ('dummy' disables)")
parser.add_argument("--log-grad-norm", action="store_true",
                    help="Log gradient norms to wandb")

# Checkpointing
parser.add_argument("--checkpoint-dir", type=str, default="checkpoints",
                    help="Checkpoint directory")
parser.add_argument("--resume-from-step", type=int, default=-1,
                    help="Resume from checkpoint step (-1 = start fresh)")

# Device
parser.add_argument("--device-type", type=str, default="",
                    help="cuda|cpu|mps (empty = auto-detect)")

args = parser.parse_args()

# Build TrainConfig from CLI args
train_config = TrainConfig(
    model_config_name=args.model,
    dataset_split=args.dataset_split,
    val_split=args.val_split,
    max_seq_len=args.max_seq_len,
    max_length=args.max_length,
    device_batch_size=args.device_batch_size,
    grad_accum_steps=args.grad_accum_steps,
    total_batch_size=args.total_batch_size,
    matrix_lr=args.matrix_lr,
    embedding_lr=args.embedding_lr,
    unembedding_lr=args.unembedding_lr,
    weight_decay=args.weight_decay,
    scalar_lr=args.scalar_lr,
    warmup_steps=args.warmup_steps,
    warmdown_ratio=args.warmdown_ratio,
    final_lr_frac=args.final_lr_frac,
    num_iterations=args.num_iterations,
    target_param_data_ratio=args.target_param_data_ratio,
    max_train_iters=args.max_train_iters,
    eval_every=args.eval_every,
    sample_every=args.sample_every,
    save_every=args.save_every,
    wandb_run=args.run,
    checkpoint_dir=args.checkpoint_dir,
    resume_from_step=args.resume_from_step,
    device_type=args.device_type,
)

# Log all CLI args
user_config = vars(args)
# -----------------------------------------------------------------------------
# Compute init & device setup

device_type = autodetect_device_type() if args.device_type == "" else args.device_type
ddp_enabled, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
master_process = ddp_rank == 0
dist_config = DistributedConfig.auto()

synchronize = torch.cuda.synchronize if device_type == "cuda" else lambda: None
get_max_memory = torch.cuda.max_memory_allocated if device_type == "cuda" else lambda: 0

print0(f"{'='*60}")
print0(f"Multimodal SLM Training — COCO Captions Pretraining")
print0(f"{'='*60}")
print0(f"Model: {args.model} | Device: {device_type} | DDP: {ddp_enabled}")
if ddp_enabled:
    print0(f"DDP — rank={ddp_rank}, local_rank={ddp_local_rank}, world_size={ddp_world_size}")

if device_type == "cuda":
    gpu_name = torch.cuda.get_device_name(0)
    gpu_peak_flops = get_peak_flops(gpu_name)
    print0(f"GPU: {gpu_name} | Peak FLOPS (BF16): {gpu_peak_flops:.2e}")
else:
    gpu_peak_flops = float('inf')

print0(f"Compute dtype: {COMPUTE_DTYPE} ({COMPUTE_DTYPE_REASON})")
print0(f"Max seq len: {args.max_seq_len}")

# wandb
use_dummy_wandb = args.run == "dummy" or not master_process
wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(
    project="nanochat-multimodal", name=args.run, config=user_config
)

# -----------------------------------------------------------------------------
# Tokenizer (tiktoken GPT-2)

tokenizer = tiktoken.get_encoding("gpt2")
vocab_size = tokenizer.n_vocab
print0(f"Tokenizer: GPT-2 (tiktoken) | Vocab size: {vocab_size:,}")

# -----------------------------------------------------------------------------
# Model initialization

# Select GPT config
config_fn = CONFIG_MAP[args.model]
config = config_fn()
# Override max_seq_len from CLI if specified
if args.max_seq_len != 512:
    config.sequence_len = args.max_seq_len

print0(f"\nGPT Config ({args.model}):")
print0(f"  layers={config.n_layer}, heads={config.n_head}, "
       f"embd={config.n_embd}, seq_len={config.sequence_len}")

# Build model on meta device, then move to target device
with torch.device("meta"):
    model = GPT(config)

model_config = config
model_config_kwargs = asdict(model_config)
if master_process:
    print0(f"Model config:\n{json.dumps(model_config_kwargs, indent=2)}")

model.to_empty(device=device)
model.init_weights()

# Count parameters
num_params = sum(p.numel() for p in model.parameters())
num_scaling_params = num_params  # Use total params for now
num_flops_per_token = model.estimate_flops()

if master_process:
    print0(f"\nParameter counts:")
    print0(f"  Total:         {num_params:,} ({num_params/1e6:.1f}M)")
    print0(f"  FLOPs/token:    {num_flops_per_token:.2e}")

# Wrap with DDP (no-op on single GPU)
model = wrap_model_for_ddp(model, local_rank=ddp_local_rank)

# Get the underlying model (strip DDP wrapper if present) for saving/inference
raw_model = model.module if ddp_enabled else model

# Compile for faster training
raw_model_compiled = torch.compile(raw_model, dynamic=False)
train_model = raw_model_compiled if not ddp_enabled else raw_model_compiled

# -----------------------------------------------------------------------------
# Optimizer setup

def build_optimizer(model, cfg: TrainConfig, ddp_world_size: int):
    """Build MuonAdamW optimizer with per-group LRs."""
    # All matrix params get Muon; embeddings/scalars get AdamW
    matrix_params = []
    embedding_params = []
    lm_head_params = []
    value_embed_params = []
    scalar_params = []

    for name, param in model.named_parameters():
        if "transformer.h" in name and "value_embeds" not in name:
            matrix_params.append(param)
        elif "transformer.wte" in name:
            embedding_params.append(param)
        elif "lm_head" in name:
            lm_head_params.append(param)
        elif "value_embeds" in name:
            value_embed_params.append(param)
        else:  # scalars, gates, lambdas
            scalar_params.append(param)

    dmodel = config.n_embd
    dmodel_lr_scale = (dmodel / 768) ** -0.5

    param_groups = [
        dict(kind='adamw', params=lm_head_params,
             lr=cfg.unembedding_lr * dmodel_lr_scale,
             betas=(cfg.beta1, cfg.beta2_mixed), eps=cfg.eps, weight_decay=0.01),
        dict(kind='adamw', params=embedding_params,
             lr=cfg.embedding_lr * dmodel_lr_scale,
             betas=(cfg.beta1, 0.995), eps=cfg.eps, weight_decay=0.001),
        dict(kind='adamw', params=value_embed_params,
             lr=cfg.embedding_lr * dmodel_lr_scale * 0.5,
             betas=(cfg.beta1, 0.995), eps=cfg.eps, weight_decay=0.01),
        dict(kind='adamw', params=scalar_params,
             lr=cfg.scalar_lr,
             betas=(cfg.beta2_scalar, cfg.beta2_scalar), eps=cfg.eps, weight_decay=0.0),
    ]

    # Muon groups for matrix params, grouped by shape
    for shape in sorted({p.shape for p in matrix_params}):
        group_p = [p for p in matrix_params if p.shape == shape]
        param_groups.append(dict(
            kind='muon', params=group_p, lr=cfg.matrix_lr,
            momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=cfg.weight_decay,
        ))

    # Use DistMuonAdamW when DDP is active
    from nanochat.optim import DistMuonAdamW, MuonAdamW
    Factory = DistMuonAdamW if ddp_enabled else MuonAdamW
    optimizer = Factory(param_groups)
    for group in optimizer.param_groups:
        group["initial_lr"] = group["lr"]
    return optimizer

optimizer = build_optimizer(raw_model, train_config, ddp_world_size)

# -----------------------------------------------------------------------------
# DataLoaders (train + validation)

print0(f"\nLoading COCO captions dataset...")

train_dataset = COCOCaptionsDataset(
    split=train_config.dataset_split,
    tokenizer=tokenizer,
    max_length=train_config.max_length,
)

if master_process:
    print_dataset_stats(train_dataset, tokenizer)

val_dataset = COCOCaptionsDataset(
    split=train_config.val_split,
    tokenizer=tokenizer,
    max_length=train_config.max_length,
)

train_loader = create_dataloader(
    train_dataset,
    batch_size=train_config.device_batch_size,
    shuffle=True,
    num_workers=args.num_workers,
    pin_memory=(device_type == "cuda"),
    drop_last=True,
    ddp_rank=ddp_rank,
    ddp_world_size=ddp_world_size,
)

val_loader = create_dataloader(
    val_dataset,
    batch_size=train_config.device_batch_size,
    shuffle=False,
    num_workers=args.num_workers,
    pin_memory=(device_type == "cuda"),
    drop_last=False,
    ddp_rank=ddp_rank,
    ddp_world_size=ddp_world_size,
)

print0(f"Train batches: {len(train_loader):,} | Val batches: {len(val_loader):,}")

# -----------------------------------------------------------------------------
# Training horizon

total_batch_size = train_config.resolve_batch_size(ddp_world_size)
num_iterations = train_config.resolve_num_iterations(num_params, num_scaling_params)
total_tokens = total_batch_size * num_iterations

if master_process:
    print0(f"\nTraining horizon:")
    print0(f"  Device batch size: {train_config.device_batch_size}")
    print0(f"  Grad accum steps:  {train_config.grad_accum_steps}")
    print0(f"  DDP world size:     {ddp_world_size}")
    print0(f"  Total batch size:  {total_batch_size:,} tokens")
    print0(f"  Iterations:        {num_iterations:,}")
    print0(f"  Total tokens:      {total_tokens:,}")
    print0(f"  Tokens:param ratio:{total_tokens / num_scaling_params:.1f}")

# Learning rate schedule (linear warmup + cosine warmdown)
def get_lr_multiplier(it):
    if it < train_config.warmup_steps:
        return (it + 1) / train_config.warmup_steps
    warmdown_iters = round(train_config.warmdown_ratio * num_iterations)
    if it <= num_iterations - warmdown_iters:
        return 1.0
    progress = (num_iterations - it) / warmdown_iters
    return progress + (1 - progress) * train_config.final_lr_frac

def get_muon_momentum(it):
    warmdown_iters = round(train_config.warmdown_ratio * num_iterations)
    warmdown_start = num_iterations - warmdown_iters
    if it < 400:
        frac = it / 400
        return (1 - frac) * 0.85 + frac * 0.97
    elif it >= warmdown_start:
        progress = (it - warmdown_start) / warmdown_iters
        return 0.97 * (1 - progress) + 0.90 * progress
    return 0.97

# Gradient scaler for fp16 (bf16 doesn't need it)
scaler = torch.amp.GradScaler() if COMPUTE_DTYPE == torch.float16 else None

# -----------------------------------------------------------------------------
# Checkpoint helpers

checkpoint_dir = os.path.join(get_base_dir(), train_config.checkpoint_dir)
os.makedirs(checkpoint_dir, exist_ok=True)

def save_multimodal_checkpoint(step, model, optimizer, extra_meta=None):
    """Save a checkpoint. Only rank-0 writes the actual file (via barrier)."""
    meta = {
        "step": step,
        "model_config": model_config_kwargs,
        "train_config": asdict(train_config),
        "num_params": num_params,
    }
    if extra_meta:
        meta.update(extra_meta)

    if master_process:
        ckpt = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "meta": meta,
        }
        path = os.path.join(checkpoint_dir, f"checkpoint_step_{step:06d}.pt")
        torch.save(ckpt, path)
        print0(f"  Saved checkpoint: {path}")

    ddp_barrier()

def load_multimodal_checkpoint(step, model, optimizer):
    """Load a checkpoint on all ranks."""
    ckpt_path = os.path.join(checkpoint_dir, f"checkpoint_step_{step:06d}.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"], assign=True)
    optimizer.load_state_dict(ckpt["optimizer"])
    print0(f"Loaded checkpoint from step {step}")
    return ckpt["meta"]

# Resume from checkpoint if requested
start_step = 0
if train_config.resume_from_step > 0:
    load_multimodal_checkpoint(train_config.resume_from_step, raw_model, optimizer)
    start_step = train_config.resume_from_step

# -----------------------------------------------------------------------------
# Training loop

train_iter = iter(train_loader)
val_iter = iter(val_loader)

step = start_step
smooth_train_loss = 0.0
total_training_time = 0.0
min_val_loss = float('inf')
grad_norm_accum = 0.0

# Effective grad accum (total across all ranks)
effective_grad_accum = train_config.grad_accum_steps

print0(f"\nStarting training loop from step {start_step}...")
print0("-" * 60)

while step < num_iterations:
    last_step = step == num_iterations - 1

    # ---- Evaluation ----
    if args.eval_every > 0 and (last_step or step % args.eval_every == 0):
        synchronize()
        eval_t0 = time.time()

        # Compute validation loss on subset of val set
        eval_steps = min(50, len(val_loader))
        val_losses = []
        raw_model.eval()
        with torch.no_grad():
            for _ in range(eval_steps):
                try:
                    batch = next(val_iter)
                except StopIteration:
                    val_iter = iter(val_loader)
                    batch = next(val_iter)

                idx = batch["input_ids"].to(device)
                targets = idx.clone()
                loss = raw_model(idx, targets)
                val_losses.append(loss.detach().item())

        raw_model.train()
        avg_val_loss = sum(val_losses) / len(val_losses)

        # All-reduce val loss across ranks
        if ddp_enabled:
            avg_val_loss = reduce_tensor(
                torch.tensor(avg_val_loss, device=device), ddp_world_size
            ).item()

        synchronize()
        eval_time = time.time() - eval_t0

        if avg_val_loss < min_val_loss:
            min_val_loss = avg_val_loss

        print0(f"step {step:05d} | val_loss: {avg_val_loss:.6f} | "
               f"best_val: {min_val_loss:.6f} | eval_time: {eval_time:.1f}s")

        wandb_run.log({
            "step": step,
            "val/loss": avg_val_loss,
            "val/best": min_val_loss,
        })
        ddp_barrier()

    # ---- Sampling ----
    if (args.sample_every > 0 and master_process and
            (last_step or (step > 0 and step % args.sample_every == 0))):
        raw_model.eval()
        prompts = [
            "A cat sitting on a",
            "A group of people walking",
            "The person is holding a",
            "A bicycle parked next to",
        ]
        for prompt in prompts:
            tokens = tokenizer.encode(prompt)
            idx = torch.tensor([tokens], dtype=torch.long, device=device)
            if idx.size(1) >= args.max_seq_len:
                idx = idx[:, :args.max_seq_len - 1]

            with torch.no_grad():
                loss = raw_model(idx, idx)
                logits = raw_model(idx)
                # Greedy sample next token
                next_tok = logits[0, -1].argmax().item()
                generated = tokenizer.decode([next_tok])

            print0(f"  > {prompt} → {generated}")
        raw_model.train()

    # ---- Checkpoint saving ----
    if (train_config.save_every > 0 and step > 0 and
            step % train_config.save_every == 0):
        save_multimodal_checkpoint(step, raw_model, optimizer)

    # ---- Termination ----
    if last_step:
        break

    # ---- Single training step ----
    synchronize()
    t0 = time.time()

    # Gradient accumulation loop
    optimizer.zero_grad(set_to_none=True)
    for micro_step in range(effective_grad_accum):
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        idx = batch["input_ids"].to(device)
        targets = idx.clone()

        # Forward pass
        loss = raw_model(idx, targets)

        # Scale loss for gradient accumulation
        loss_scaled = loss / effective_grad_accum

        # Backward pass
        if scaler is not None:
            scaler.scale(loss_scaled).backward()
        else:
            loss_scaled.backward()

        train_loss = loss.detach()

    # All-reduce gradients before optimizer step (for correct gradient averaging)
    if ddp_enabled and hasattr(raw_model, "no_sync"):
        # DDP handles this automatically when not in no_sync context
        pass

    # Clip gradients
    if ddp_enabled:
        # Each rank clips its own gradients
        if scaler is not None:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=1.0)

    # Compute grad norm for logging
    if args.log_grad_norm:
        grad_norm_accum = sum(
            p.grad.norm().item() ** 2
            for p in raw_model.parameters() if p.grad is not None
        ) ** 0.5
        if ddp_enabled:
            grad_norm_accum = reduce_tensor(
                torch.tensor(grad_norm_accum, device=device), ddp_world_size
            ).item()

    # Optimizer step
    if scaler is not None:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()

    # LR scheduling
    lrm = get_lr_multiplier(step)
    muon_momentum = get_muon_momentum(step)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
        if group['kind'] == 'muon':
            group["momentum"] = muon_momentum

    synchronize()
    dt = time.time() - t0

    # ---- Logging ----
    train_loss_f = train_loss.item()

    # Reduce loss across ranks for accurate logging
    if ddp_enabled:
        train_loss_f = reduce_tensor(
            torch.tensor(train_loss_f, device=device), ddp_world_size
        ).item()

    ema_beta = 0.95
    smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f

    # Only count time after warmup
    if step > 10:
        total_training_time += dt

    tokens_per_sec = total_batch_size / dt if dt > 0 else 0
    flops_per_sec = num_flops_per_token * total_batch_size / dt if dt > 0 else 0
    mfu = 100 * flops_per_sec / (gpu_peak_flops * ddp_world_size) if gpu_peak_flops != float('inf') else 0

    pct_done = 100 * step / num_iterations

    # ETA
    steps_done = step - 10
    if steps_done > 0:
        avg_time = total_training_time / steps_done
        remaining = (num_iterations - step) * avg_time
        eta_str = f" | eta: {remaining/60:.1f}m"
    else:
        eta_str = ""

    print0(f"step {step:05d}/{num_iterations:05d} ({pct_done:.1f}%) | "
           f"loss: {smooth_train_loss:.6f} | lrm: {lrm:.3f} | "
           f"dt: {dt*1000:.1f}ms | tok/s: {tokens_per_sec:,.0f} | "
           f"mfu: {mfu:.1f}%{eta_str}")

    if step % 100 == 0:
        log_data = {
            "step": step,
            "train/loss": smooth_train_loss,
            "train/lrm": lrm,
            "train/dt_s": dt,
            "train/tok_per_sec": tokens_per_sec,
            "train/mfu_pct": mfu,
            "train/total_time_s": total_training_time,
        }
        if args.log_grad_norm:
            log_data["train/grad_norm"] = grad_norm_accum
        wandb_run.log(log_data)

    # ---- Step counter ----
    step += 1

    # Garbage collection
    if step % 5000 == 0:
        gc.collect()
        if device_type == "cuda":
            torch.cuda.empty_cache()

# -----------------------------------------------------------------------------
# Final checkpoint & stats

if master_process:
    print0(f"\n{'='*60}")
    print0(f"Training complete!")
    print0(f"  Steps:      {num_iterations:,}")
    print0(f"  Total time: {total_training_time/60:.2f}m")
    print0(f"  Best val:   {min_val_loss:.6f}")
    if device_type == "cuda":
        print0(f"  Peak VRAM:  {get_max_memory() / 1024**3:.2f}GiB")

# Save final checkpoint
save_multimodal_checkpoint(
    step - 1, raw_model, optimizer,
    extra_meta={"final_val_loss": min_val_loss}
)

# Cleanup
wandb_run.finish()
compute_cleanup()
