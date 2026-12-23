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
from peft import LoraConfig, get_peft_model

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

    # Inject PEFT LoRA on Qwen2 attention & MLP projections
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model.llm.model = get_peft_model(qwen_hf, lora_cfg)

    # Enable training ONLY for the newly added disfluency special token embedding rows via grad mask
    emb_layer = model.llm.model.get_input_embeddings()
    emb_layer.weight.requires_grad = True
    allowed_ids = torch.tensor(list(tok_ids.values()), device=device, dtype=torch.long)

    def _mask_emb_grad(grad):
        mask = torch.zeros_like(grad)
        mask[allowed_ids] = grad[allowed_ids]
        return mask

    emb_layer.weight.register_hook(_mask_emb_grad)

    # Also allow llm_decoder (predicting speech tokens) to adapt slightly or keep frozen?
    # Keeping llm_decoder frozen prevents forgetting base speech tokens; LoRA + token rows handle adaptation.
    model.to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[Stage 1: LLM] Trainable params: {trainable:,} / {total:,} (+4 masked token rows)")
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
        print(f"[Stage 2: Flow] Applying LoRA (r={args.lora_r}) to estimator targets: {target_suffixes}")
        flow_lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            target_modules=target_suffixes,
        )
        model.decoder.estimator = get_peft_model(estimator, flow_lora_cfg)
    else:
        print("[Stage 2: Flow] Falling back to selective unfreezing of flow.decoder.estimator...")
        for p in estimator.parameters():
            p.requires_grad = True

    model.to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[Stage 2: Flow] Trainable params: {trainable:,} / {total:,}")
    return model


def save_stage_checkpoint(args, model, stage: str, tag: str, tok_ids=None):
    out_root = args.output_dir / stage
    out_root.mkdir(parents=True, exist_ok=True)

    # Extract merged CPU state_dict cleanly without modifying the active training PEFT wrapper
    if stage == "llm":
        adapter_dir = out_root / f"lora_{tag}"
        model.llm.model.save_pretrained(str(adapter_dir))
        if tok_ids is not None:
            torch.save(tok_ids, str(out_root / "disfluency_token_ids.pt"))

        # Build clean merged state_dict from base + LoRA state without deepcopying hooks
        base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        # Save both raw PEFT state and clean merged weights via temporary merge_and_unload on CPU clone if no hooks block it
        try:
            for k in list(base_state.keys()):
                if ".base_model.model." in k or ".lora_" in k:
                    pass
            # Easiest safe merge: temporarily remove backward hooks, deepcopy to CPU, merge, restore
            emb_hooks = dict(model.llm.model.get_input_embeddings().weight._backward_hooks or {})
            model.llm.model.get_input_embeddings().weight._backward_hooks.clear()
            merged_cpu = copy.deepcopy(model).cpu()
            for hid, hfn in emb_hooks.items():
                model.llm.model.get_input_embeddings().weight._backward_hooks[hid] = hfn
            merged_cpu.llm.model = merged_cpu.llm.model.merge_and_unload()
            save_file = out_root / f"llm_{tag}.pt"
            torch.save(merged_cpu.state_dict(), str(save_file))
            del merged_cpu
            print(f"  ✓ Saved Stage 1 adapter -> {adapter_dir} & merged weights -> {save_file}")
        except Exception as e:
            print(f"  ✓ Saved Stage 1 LoRA adapter -> {adapter_dir} (merged save skipped: {e})")
    else:
        if hasattr(model.decoder.estimator, "save_pretrained"):
            adapter_dir = out_root / f"lora_{tag}"
            model.decoder.estimator.save_pretrained(str(adapter_dir))
            merged_cpu = copy.deepcopy(model).cpu()
            merged_cpu.decoder.estimator = merged_cpu.decoder.estimator.merge_and_unload()
            save_file = out_root / f"flow_{tag}.pt"
            torch.save(merged_cpu.state_dict(), str(save_file))
            del merged_cpu
        else:
            save_file = out_root / f"flow_{tag}.pt"
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, str(save_file))
        print(f"  ✓ Saved Stage 2 Flow checkpoint -> {save_file}")


@torch.no_grad()
def evaluate(model, eval_loader, device, use_amp: bool, max_batches: int = 100):
    model.eval()
    total_loss = 0.0
    steps = 0
    for batch in eval_loader:
        with torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.float16):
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
    scaler = torch.cuda.amp.GradScaler(enabled=args.fp16)

    def lr_lambda(step):
        if step < args.warmup_steps:
            return float(step + 1) / float(max(1, args.warmup_steps))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * min(1.0, (step - args.warmup_steps) / 3000.0))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_eval = float("inf")
    global_step = 0

    init_eval = evaluate(model, eval_loader, device, args.fp16)
    print(f"[Baseline Eval Loss] ({args.stage}): {init_eval:.4f}")

    model.train()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        running_loss = 0.0
        epoch_batches = 0
        optimizer.zero_grad(set_to_none=True)

        for b_idx, batch in enumerate(train_loader, start=1):
            with torch.cuda.amp.autocast(enabled=args.fp16, dtype=torch.float16):
                out = model(batch, device)
                loss = out["loss"] / args.accum_grad

            if not torch.isfinite(loss):
                print(f"  [Warn] Non-finite loss at batch {b_idx}, skipping step.")
                optimizer.zero_grad(set_to_none=True)
                continue

            scaler.scale(loss).backward()
            running_loss += float(out["loss"].item())
            epoch_batches += 1

            if b_idx % args.accum_grad == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

                if global_step % 20 == 0:
                    avg = running_loss / max(1, epoch_batches)
                    vram_gb = torch.cuda.max_memory_allocated(device) / 1e9 if torch.cuda.is_available() else 0.0
                    print(f"  Epoch {epoch} | OptStep {global_step} | TrainLoss {avg:.4f} | PeakVRAM {vram_gb:.2f} GB")

                if args.max_steps > 0 and global_step >= args.max_steps:
                    break

        eval_loss = evaluate(model, eval_loader, device, args.fp16)
        elapsed = time.time() - t0
        train_avg = running_loss / max(1, epoch_batches)
        print(f"==> Epoch {epoch}/{args.epochs} ({elapsed:.0f}s) | Train: {train_avg:.4f} | Eval: {eval_loss:.4f}")

        if eval_loss < best_eval:
            best_eval = eval_loss
            save_stage_checkpoint(args, model, args.stage, "best", tok_ids=tok_ids)
        save_stage_checkpoint(args, model, args.stage, "latest", tok_ids=tok_ids)

        if args.max_steps > 0 and global_step >= args.max_steps:
            print(f"[Smoke Test] Reached --max-steps {args.max_steps}, stopping early.")
            break

    print(f"\n✓ Finished Stage '{args.stage}'. Best Eval Loss: {best_eval:.4f}")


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
