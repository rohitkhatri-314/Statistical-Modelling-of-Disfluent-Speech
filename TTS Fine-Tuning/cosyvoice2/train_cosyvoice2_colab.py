"""
train_cosyvoice2_colab.py
Two-stage modular fine-tuning of CosyVoice2-0.5B on Google Colab (T4 16GB GPU):
  Stage 1 (--stage llm) : PEFT LoRA on Qwen2LM + trainable Option B disfluency tokens
                          ([UM], [UH], <rep>, </rep>).
  Stage 2 (--stage flow): PEFT LoRA (or selective decoder FT) on CausalMaskedDiffWithXvec
                          for natural 24 kHz disfluent acoustics.

Run Stage 1 first, test audio with inference_cosyvoice2.py, then optionally run Stage 2.
"""

import argparse
import copy
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from hyperpyyaml import load_hyperpyyaml
from peft import LoraConfig, inject_adapter_in_model
from peft.tuners.lora import LoraLayer
from tqdm import tqdm

from tokenizer_patch import (
    DISFLUENCY_TOKENS,
    ensure_tokens_on_tokenizer,
    patch_cosyvoice_tokenizer_file,
)


def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune CosyVoice2-0.5B on Google Colab T4")
    p.add_argument("--stage", choices=["llm", "flow"], required=True,
                   help="Which component to fine-tune: 'llm' (Stage 1) or 'flow' (Stage 2)")
    p.add_argument("--cosyvoice-repo", type=Path, default=Path("/content/CosyVoice"))
    p.add_argument("--pretrained-dir", type=Path,
                   default=Path("/content/CosyVoice/pretrained_models/CosyVoice2-0.5B"))
    p.add_argument("--train-data", type=Path, default=Path("/content/cosyvoice2_data/train/parquet/data.list"))
    p.add_argument("--eval-data", type=Path, default=Path("/content/cosyvoice2_data/eval/parquet/data.list"))
    p.add_argument("--output-dir", type=Path,
                   default=Path("/content/drive/MyDrive/cosyvoice2_stutter_checkpoints"))
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--max-frames", type=int, default=1200,
                   help="Dynamic batching max_frames_in_batch (1200 fits safely in 16GB T4)")
    p.add_argument("--accum-grad", type=int, default=8)
    p.add_argument("--lr", type=float, default=None,
                   help="Default: 1e-4 for llm LoRA, 5e-5 for flow")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--warmup-steps", type=int, default=150)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=0,
                   help="Optional step cap for quick smoke tests (0 = full epochs)")
    p.add_argument("--fp16", action="store_true", default=True)
    return p.parse_args()


def build_cosyvoice_configs(args):
    cosyvoice_repo = args.cosyvoice_repo.resolve()
    sys.path.insert(0, str(cosyvoice_repo))
    sys.path.insert(0, str(cosyvoice_repo / "third_party" / "Matcha-TTS"))

    patch_cosyvoice_tokenizer_file(cosyvoice_repo)

    yaml_path = args.pretrained_dir / "cosyvoice2.yaml"
    if not yaml_path.is_file():
        raise FileNotFoundError(f"cosyvoice2.yaml not found at {yaml_path}")

    qwen_path = str((args.pretrained_dir / "CosyVoice-BlankEN").resolve())
    with open(yaml_path, "r", encoding="utf-8") as f:
        configs = load_hyperpyyaml(f, overrides={"qwen_pretrain_path": qwen_path})

    # Tune dynamic batch size for 16 GB Colab T4
    for step in configs.get("data_pipeline", []):
        if hasattr(step, "keywords") and "max_frames_in_batch" in step.keywords:
            step.keywords["max_frames_in_batch"] = args.max_frames

    # Register Option B tokens on tokenizer object
    tok = configs["get_tokenizer"]()
    tok_ids = ensure_tokens_on_tokenizer(tok)
    print(f"[Tokenizer] Disfluency token IDs: {tok_ids}")
    return configs, tok_ids


def build_dataloaders(configs, train_list: Path, eval_list: Path, num_workers: int):
    from cosyvoice.dataset.dataset import Dataset

    train_ds = Dataset(
        str(train_list),
        data_pipeline=configs["data_pipeline"],
        mode="train",
        gan=False,
        shuffle=True,
        partition=False,
    )
    eval_ds = Dataset(
        str(eval_list),
        data_pipeline=configs["data_pipeline"],
        mode="eval",
        gan=False,
        shuffle=False,
        partition=False,
    )
    train_loader = DataLoader(train_ds, batch_size=None, num_workers=num_workers, pin_memory=True)
    eval_loader = DataLoader(eval_ds, batch_size=None, num_workers=max(1, num_workers // 2), pin_memory=True)
    return train_loader, eval_loader


def prepare_llm_stage(args, configs, tok_ids, device):
    model = configs["llm"]
    ckpt_path = args.pretrained_dir / "llm.pt"
    print(f"[Stage 1: LLM] Loading pretrained weights from {ckpt_path}...")
    state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state, strict=False)

    # Locate underlying Qwen2ForCausalLM inside Qwen2Encoder
    qwen_hf = model.llm.model
    vocab_needed = max(tok_ids.values()) + 1
    current_vocab = qwen_hf.get_input_embeddings().weight.shape[0]
    if vocab_needed > current_vocab:
        print(f"[Stage 1: LLM] Resizing Qwen2 embeddings {current_vocab} -> {vocab_needed}")
        qwen_hf.resize_token_embeddings(vocab_needed)

    # Freeze all parameters first
    for p in model.parameters():
        p.requires_grad = False

    # Inject PEFT LoRA in-place on Qwen2 attention & MLP projections
    # Using inject_adapter_in_model keeps model.llm.model as Qwen2ForCausalLM so
    # Qwen2LM.forward's `self.llm.model.model.embed_tokens(...)` works cleanly.
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    inject_adapter_in_model(lora_cfg, model.llm.model)
    for n, p in model.llm.model.named_parameters():
        if "lora_" in n:
            p.requires_grad = True

    # Enable training ONLY for the newly added disfluency special token embedding rows via grad mask
    emb_layer = model.llm.model.get_input_embeddings()
    emb_layer.weight.requires_grad = True
    allowed_ids = torch.tensor(list(tok_ids.values()), device=device, dtype=torch.long)

    def _mask_emb_grad(grad):
        mask = torch.zeros_like(grad)
        mask[allowed_ids] = grad[allowed_ids]
        return mask

    emb_layer.weight.register_hook(_mask_emb_grad)

    # Keep master weights in float32 so CUDA fp16 GradScaler works smoothly on T4
    # (CosyVoice-BlankEN defaults to bfloat16 which GradScaler rejects)
    model.float()
    model.to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[Stage 1: LLM] Trainable params: {trainable:,} / {total:,} (+4 masked token rows)", flush=True)
    return model


def prepare_flow_stage(args, configs, device):
    model = configs["flow"]
    ckpt_path = args.pretrained_dir / "flow.pt"
    print(f"[Stage 2: Flow] Loading pretrained weights from {ckpt_path}...")
    state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state, strict=False)

    for p in model.parameters():
        p.requires_grad = False

    # Prefer PEFT LoRA on Flow's CFM estimator linear layers to fit T4 & prevent overfitting on 3.38h
    estimator = model.decoder.estimator
    linear_names = [
        name for name, mod in estimator.named_modules()
        if isinstance(mod, nn.Linear) and any(k in name for k in ("to_q", "to_k", "to_v", "to_out", "proj", "ff"))
    ]
    if linear_names:
        target_suffixes = sorted({n.split(".")[-1] for n in linear_names})
        print(f"[Stage 2: Flow] Applying LoRA (r={args.lora_r}) in-place to estimator targets: {target_suffixes}")
        flow_lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            target_modules=target_suffixes,
        )
        inject_adapter_in_model(flow_lora_cfg, model.decoder.estimator)
        for n, p in model.decoder.estimator.named_parameters():
            if "lora_" in n:
                p.requires_grad = True
    else:
        print("[Stage 2: Flow] Falling back to selective unfreezing of flow.decoder.estimator...")
        for p in estimator.parameters():
            p.requires_grad = True

    model.float()
    model.to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[Stage 2: Flow] Trainable params: {trainable:,} / {total:,}", flush=True)
    return model


def _clone_and_merge_lora(model) -> nn.Module:
    """Deepcopy model to CPU, merge all in-place PEFT LoraLayers, and unwrap to base nn.Linear."""
    # Detach any backward hooks temporarily so deepcopy succeeds cleanly
    saved_hooks = []
    for m in model.modules():
        for p in m.parameters(recurse=False):
            if getattr(p, "_backward_hooks", None):
                saved_hooks.append((p, dict(p._backward_hooks)))
                p._backward_hooks.clear()
    try:
        merged_cpu = copy.deepcopy(model).cpu()
    finally:
        for p, hooks in saved_hooks:
            p._backward_hooks.update(hooks)

    for name, module in list(merged_cpu.named_modules()):
        if isinstance(module, LoraLayer):
            module.merge()
            parent_name, _, attr = name.rpartition(".")
            parent = merged_cpu.get_submodule(parent_name) if parent_name else merged_cpu
            setattr(parent, attr, module.base_layer)
    return merged_cpu


def save_stage_checkpoint(args, model, stage: str, tag: str, tok_ids=None):
    out_root = args.output_dir / stage
    out_root.mkdir(parents=True, exist_ok=True)

    merged_cpu = _clone_and_merge_lora(model)
    save_file = out_root / f"{stage}_{tag}.pt"
    torch.save(merged_cpu.state_dict(), str(save_file))
    del merged_cpu

    # Also save raw LoRA state dict for resume/inspection
    lora_only = {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k}
    if lora_only:
        torch.save(lora_only, str(out_root / f"{stage}_lora_{tag}.pt"))
    if stage == "llm" and tok_ids is not None:
        torch.save(tok_ids, str(out_root / "disfluency_token_ids.pt"))

    print(f"  ✓ Saved {stage} merged weights -> {save_file}")


@torch.no_grad()
def evaluate(model, eval_loader, device, use_amp: bool, max_batches: int = 100):
    model.eval()
    total_loss = 0.0
    steps = 0
    for batch in eval_loader:
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
            out = model(batch, device)
        loss = out["loss"]
        if torch.isfinite(loss):
            total_loss += float(loss.item())
            steps += 1
        if steps >= max_batches:
            break
    model.train()
    return total_loss / max(1, steps)


def train_loop(args, model, train_loader, eval_loader, device, tok_ids=None):
    lr = args.lr if args.lr is not None else (1e-4 if args.stage == "llm" else 5e-5)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=args.fp16)

    def lr_lambda(step):
        if step < args.warmup_steps:
            return float(step + 1) / float(max(1, args.warmup_steps))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * min(1.0, (step - args.warmup_steps) / 3000.0))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_eval = float("inf")
    global_step = 0

    init_eval = evaluate(model, eval_loader, device, args.fp16)
    print(f"[Baseline Eval Loss] ({args.stage}): {init_eval:.4f}", flush=True)

    model.train()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        running_loss = 0.0
        epoch_batches = 0
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(
            enumerate(train_loader, start=1),
            desc=f"Epoch {epoch}/{args.epochs} [{args.stage}]",
            dynamic_ncols=True,
            file=sys.stdout,
        )
        for b_idx, batch in pbar:
            with torch.amp.autocast("cuda", enabled=args.fp16, dtype=torch.float16):
                out = model(batch, device)
                loss = out["loss"] / args.accum_grad

            if not torch.isfinite(loss):
                pbar.write(f"  [Warn] Non-finite loss at batch {b_idx}, skipping step.")
                optimizer.zero_grad(set_to_none=True)
                continue

            scaler.scale(loss).backward()
            step_loss = float(out["loss"].item())
            running_loss += step_loss
            epoch_batches += 1
            avg_loss = running_loss / epoch_batches
            pbar.set_postfix(loss=f"{step_loss:.3f}", avg=f"{avg_loss:.3f}", step=global_step)

            if b_idx % args.accum_grad == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

                if global_step % 5 == 0:
                    vram_gb = torch.cuda.max_memory_allocated(device) / 1e9 if torch.cuda.is_available() else 0.0
                    cur_lr = optimizer.param_groups[0]["lr"]
                    pbar.write(
                        f"  Epoch {epoch}/{args.epochs} | Step {global_step} | "
                        f"AvgLoss {avg_loss:.4f} | LR {cur_lr:.2e} | VRAM {vram_gb:.2f} GB"
                    )

                if args.max_steps > 0 and global_step >= args.max_steps:
                    break

        pbar.close()
        eval_loss = evaluate(model, eval_loader, device, args.fp16)
        elapsed = time.time() - t0
        train_avg = running_loss / max(1, epoch_batches)
        print(
            f"==> Epoch {epoch}/{args.epochs} ({elapsed:.0f}s) | "
            f"TrainLoss: {train_avg:.4f} | EvalLoss: {eval_loss:.4f}",
            flush=True,
        )

        if eval_loss < best_eval:
            best_eval = eval_loss
            save_stage_checkpoint(args, model, args.stage, "best", tok_ids=tok_ids)
        save_stage_checkpoint(args, model, args.stage, "latest", tok_ids=tok_ids)

        if args.max_steps > 0 and global_step >= args.max_steps:
            print(f"[Smoke Test] Reached --max-steps {args.max_steps}, stopping early.", flush=True)
            break

    print(f"\n✓ Finished Stage '{args.stage}'. Best Eval Loss: {best_eval:.4f}", flush=True)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.fp16 = args.fp16 and (device.type == "cuda")

    configs, tok_ids = build_cosyvoice_configs(args)
    train_loader, eval_loader = build_dataloaders(configs, args.train_data, args.eval_data, args.num_workers)

    if args.stage == "llm":
        model = prepare_llm_stage(args, configs, tok_ids, device)
        train_loop(args, model, train_loader, eval_loader, device, tok_ids=tok_ids)
    else:
        model = prepare_flow_stage(args, configs, device)
        train_loop(args, model, train_loader, eval_loader, device)


if __name__ == "__main__":
    main()
