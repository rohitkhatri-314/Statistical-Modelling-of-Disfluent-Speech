"""
train_xtts_vocoder.py
Fine-tunes XTTS-v2's HiFi-GAN vocoder (hifigan_decoder.waveform_decoder)
while keeping the fine-tuned GPT backbone, DVAE, and speaker encoder frozen.

Why:
  Coqui's official GPTTrainer freezes hifigan_decoder and has no waveform/GAN loss.
  This script uses teacher-forced GPT latents + speaker embeddings from your
  fine-tuned GPT checkpoint to adapt HiFi-GAN to FluencyBank stutter acoustics
  using Mel-Spectrogram L1, Multi-Scale STFT, Feature Matching, and LSGAN losses.

Usage (Google Colab T4):
  python train_xtts_vocoder.py \
      --dataset-dir /content/dataset_disfluent \
      --gpt-checkpoint /content/drive/MyDrive/xtts_stutter_checkpoints/xtts_stutter_partial-November-16-2026_10+08AM-0000000/best_model.pth \
      --output-dir /content/drive/MyDrive/xtts_stutter_checkpoints/vocoder_finetuned \
      --epochs 10 \
      --batch-size 4
"""

import os
import argparse
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchaudio

from TTS.config.shared_configs import BaseDatasetConfig
from TTS.tts.datasets import load_tts_samples
from TTS.tts.layers.xtts.trainer.dataset import XTTSDataset
from TTS.tts.layers.xtts.trainer.gpt_trainer import (
    GPTArgs,
    GPTTrainer,
    GPTTrainerConfig,
)
try:
    from TTS.tts.layers.xtts.trainer.gpt_trainer import XttsAudioConfig
except ImportError:
    from TTS.tts.models.xtts import XttsAudioConfig
from TTS.utils.manage import ModelManager
from TTS.vocoder.models.hifigan_discriminator import HifiganDiscriminator
from TTS.vocoder.layers.losses import MultiScaleSTFTLoss


def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune XTTS-v2 HiFi-GAN Vocoder")
    p.add_argument("--dataset-dir", default="/content/dataset_disfluent",
                   help="Extracted dataset folder with metadata_train.csv and wavs/")
    p.add_argument("--gpt-checkpoint",
                   default="/content/drive/MyDrive/xtts_stutter_checkpoints/xtts_stutter_partial-November-16-2026_10+08AM-0000000/best_model.pth",
                   help="Fine-tuned GPTTrainer checkpoint (best_model.pth)")
    p.add_argument("--base-files-dir",
                   default="/content/drive/MyDrive/xtts_stutter_checkpoints/XTTS_v2.0_original_model_files",
                   help="Folder containing base XTTS-v2 files (dvae.pth, mel_stats.pth, model.pth, vocab.json)")
    p.add_argument("--output-dir",
                   default="/content/drive/MyDrive/xtts_stutter_checkpoints/vocoder_finetuned",
                   help="Directory to save vocoder-adapted checkpoints")
    p.add_argument("--epochs", type=int, default=10, help="Number of vocoder fine-tuning epochs")
    p.add_argument("--batch-size", type=int, default=4, help="Batch size (4 fits comfortably on 16GB T4)")
    p.add_argument("--segment-frames", type=int, default=10,
                   help="Latent frames per random audio crop (10 frames ~ 0.46s at 24kHz)")
    p.add_argument("--lr", type=float, default=2e-5, help="Learning rate for generator & discriminator")
    p.add_argument("--warmup-steps", type=int, default=250,
                   help="Steps to warm up discriminator + train generator with Mel/STFT loss only before GAN loss")
    p.add_argument("--eval-interval", type=int, default=1, help="Evaluate every N epochs")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def ensure_base_files(base_dir: str):
    os.makedirs(base_dir, exist_ok=True)
    cdn = "https://coqui.gateway.scarf.sh/hf-coqui/XTTS-v2/main"
    urls = {
        "dvae.pth": f"{cdn}/dvae.pth",
        "mel_stats.pth": f"{cdn}/mel_stats.pth",
        "model.pth": f"{cdn}/model.pth",
        "vocab.json": f"{cdn}/vocab.json",
    }
    missing = [u for name, u in urls.items() if not os.path.isfile(os.path.join(base_dir, name))]
    if missing:
        print(f"Downloading {len(missing)} missing base XTTS-v2 file(s)...")
        ModelManager._download_model_files(missing, base_dir, progress_bar=True)
    return {k: os.path.join(base_dir, k) for k in urls}


def compute_mel_l1(y_hat, y, mel_transform):
    """Standard HiFi-GAN log-mel spectrogram L1 loss."""
    mel_hat = torch.log(torch.clamp(mel_transform(y_hat.squeeze(1)), min=1e-5))
    mel_real = torch.log(torch.clamp(mel_transform(y.squeeze(1)), min=1e-5))
    min_t = min(mel_hat.shape[-1], mel_real.shape[-1])
    return F.l1_loss(mel_hat[..., :min_t], mel_real[..., :min_t])


@torch.no_grad()
def extract_vocoder_inputs(trainer_model, batch, device):
    """
    Runs frozen DVAE, GPT, and speaker encoder to obtain:
      - gpt_latents: [B, T_lat, 1024]
      - speaker_emb: [B, 512, 1]
      - wav_24k:     [B, 1, T_24k]
      - wav_lengths: [B] (in 22050 Hz samples)
    """
    wav_22k = batch["wav"].to(device)                          # [B, 1, T_22k]
    cond_wav_22k = batch["conditioning"][:, 0, 0, :].to(device)  # [B, T_cond]
    wav_lengths = batch["wav_lengths"].to(device)

    # format_batch_on_device computes cond_mels and DVAE audio_codes (and deletes raw wavs from batch)
    batch_gpu = {}
    for k, v in batch.items():
        batch_gpu[k] = v.to(device) if isinstance(v, torch.Tensor) else v
    batch_gpu = trainer_model.format_batch_on_device(batch_gpu)

    # Teacher-forced GPT hidden states (gpt is kept in eval mode so sub=-5 aligns with audio_codes)
    gpt_latents = trainer_model.xtts.gpt(
        batch_gpu["text_inputs"],
        batch_gpu["text_lengths"],
        batch_gpu["audio_codes"],
        batch_gpu["wav_lengths"],
        cond_mels=batch_gpu["cond_mels"],
        cond_idxs=batch_gpu.get("cond_idxs"),
        cond_lens=batch_gpu.get("cond_lens"),
        return_attentions=False,
        return_latent=True,
    )

    # Frozen speaker embedding from 16kHz resampled conditioning audio
    cond_16k = torchaudio.functional.resample(cond_wav_22k, 22050, 16000)
    speaker_emb = trainer_model.xtts.hifigan_decoder.speaker_encoder.forward(
        cond_16k, l2_norm=True
    ).unsqueeze(-1)  # [B, 512, 1]

    # Ground-truth 24kHz waveform for HiFi-GAN reconstruction loss
    wav_24k = torchaudio.functional.resample(wav_22k.squeeze(1), 22050, 24000).unsqueeze(1)
    return gpt_latents, speaker_emb, wav_24k, wav_lengths


def crop_aligned_segments(gpt_latents, speaker_emb, wav_24k, wav_lengths, seg_frames=16):
    """
    Randomly crops time-aligned [seg_frames] latent windows and 24kHz target waveforms
    to keep T4 GPU memory low and stabilize GAN training.
    """
    # Number of 24kHz samples corresponding to seg_frames (stride 1024 at 22050Hz)
    samples_per_frame_24k = 1024.0 * 24000.0 / 22050.0
    seg_samples_24k = int(round(seg_frames * samples_per_frame_24k)) + 512  # small margin for interpolation rounding

    lat_list, spk_list, wav_list = [], [], []
    bsz = gpt_latents.shape[0]
    for i in range(bsz):
        valid_frames = min(int(torch.ceil(wav_lengths[i] / 1024.0).item()), gpt_latents.shape[1])
        if valid_frames < seg_frames + 1:
            continue
        max_start = valid_frames - seg_frames
        start_f = random.randint(0, max_start)
        start_24k = int(round(start_f * samples_per_frame_24k))

        if start_24k + seg_samples_24k > wav_24k.shape[-1]:
            # Clamp start if rounding pushes slightly past end
            start_f = max(0, start_f - 1)
            start_24k = int(round(start_f * samples_per_frame_24k))
            if start_24k + seg_samples_24k > wav_24k.shape[-1]:
                continue

        lat_list.append(gpt_latents[i, start_f : start_f + seg_frames, :])
        spk_list.append(speaker_emb[i])
        wav_list.append(wav_24k[i, :, start_24k : start_24k + seg_samples_24k])

    if not lat_list:
        return None, None, None

    return torch.stack(lat_list, dim=0), torch.stack(spk_list, dim=0), torch.stack(wav_list, dim=0)


@torch.no_grad()
def evaluate(trainer_model, eval_loader, mel_transform, stft_loss_fn, device, seg_frames):
    trainer_model.xtts.hifigan_decoder.waveform_decoder.eval()
    total_mel, total_stft, count = 0.0, 0.0, 0
    for batch in eval_loader:
        gpt_latents, speaker_emb, wav_24k, wav_lengths = extract_vocoder_inputs(trainer_model, batch, device)
        lat_seg, spk_seg, wav_seg = crop_aligned_segments(
            gpt_latents, speaker_emb, wav_24k, wav_lengths, seg_frames=seg_frames
        )
        if lat_seg is None or lat_seg.shape[0] < 2:
            continue

        y_hat = trainer_model.xtts.hifigan_decoder(lat_seg, g=spk_seg)
        min_len = min(y_hat.shape[-1], wav_seg.shape[-1])
        y_hat = y_hat[..., :min_len]
        y_real = wav_seg[..., :min_len]

        loss_mel = compute_mel_l1(y_hat, y_real, mel_transform)
        lm, lsc = stft_loss_fn(y_hat.squeeze(1), y_real.squeeze(1))
        total_mel += loss_mel.item()
        total_stft += (lm + lsc).item()
        count += 1

    trainer_model.xtts.hifigan_decoder.waveform_decoder.train()
    if count == 0:
        return float("inf"), float("inf")
    return total_mel / count, total_stft / count


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    dataset_path = Path(args.dataset_dir).resolve()
    if not (dataset_path / "metadata_train.csv").exists():
        raise FileNotFoundError(f"metadata_train.csv not found in {dataset_path}")

    base_files = ensure_base_files(args.base_files_dir)

    # Build GPTTrainerConfig matching training setup so XTTSDataset & DVAE initialize identically
    config_dataset = BaseDatasetConfig(
        formatter="coqui",
        dataset_name="fluencybank_stuttered",
        path=str(dataset_path),
        meta_file_train="metadata_train.csv",
        meta_file_val="metadata_eval.csv",
        language="en",
    )
    model_args = GPTArgs(
        max_conditioning_length=132300,
        min_conditioning_length=66150,
        debug_loading_failures=False,
        max_wav_length=255995,
        max_text_length=200,
        mel_norm_file=base_files["mel_stats.pth"],
        dvae_checkpoint=base_files["dvae.pth"],
        xtts_checkpoint=base_files["model.pth"],
        tokenizer_file=base_files["vocab.json"],
        gpt_num_audio_tokens=1026,
        gpt_start_audio_token=1024,
        gpt_stop_audio_token=1025,
        gpt_use_masking_gt_prompt_approach=True,
        gpt_use_perceiver_resampler=True,
    )
    audio_config = XttsAudioConfig(sample_rate=22050, dvae_sample_rate=22050, output_sample_rate=24000)
    config = GPTTrainerConfig(
        output_path=args.output_dir,
        model_args=model_args,
        audio=audio_config,
        batch_size=args.batch_size,
        eval_batch_size=args.batch_size,
        num_loader_workers=2,
        eval_split_max_size=256,
    )
    config.datasets = [config_dataset]

    print("Loading dataset samples...")
    train_samples, eval_samples = load_tts_samples(
        config,
        eval_split=True,
        eval_split_max_size=config.eval_split_max_size,
        eval_split_size=config.eval_split_size,
    )
    print(f"  -> {len(train_samples)} train, {len(eval_samples)} eval samples")

    print("Initializing XTTS + DVAE pipeline...")
    trainer_model = GPTTrainer.init_from_config(config)

    # Overlay fine-tuned GPT checkpoint weights if available
    if args.gpt_checkpoint and os.path.isfile(args.gpt_checkpoint):
        print(f"Loading fine-tuned GPT checkpoint: {args.gpt_checkpoint}")
        ckpt = torch.load(args.gpt_checkpoint, map_location="cpu")
        state = ckpt["model"] if "model" in ckpt else ckpt
        trainer_model.load_state_dict(state, strict=False)
    else:
        print("[Warning] Fine-tuned --gpt-checkpoint not found; using base model weights.")

    trainer_model.to(device)

    # Freeze everything EXCEPT hifigan_decoder.waveform_decoder
    for p in trainer_model.parameters():
        p.requires_grad = False
    for p in trainer_model.xtts.hifigan_decoder.waveform_decoder.parameters():
        p.requires_grad = True

    trainer_model.eval()  # Keeps GPT (sub=-5), DVAE, and speaker_encoder deterministic
    trainer_model.xtts.hifigan_decoder.waveform_decoder.train()

    gen_params = sum(p.numel() for p in trainer_model.xtts.hifigan_decoder.waveform_decoder.parameters() if p.requires_grad)
    print(f"Trainable Vocoder (waveform_decoder) Parameters: {gen_params:,}")

    # Discriminator + Losses
    discriminator = HifiganDiscriminator().to(device)
    stft_loss_fn = MultiScaleSTFTLoss(
        n_ffts=(1024, 2048, 512),
        hop_lengths=(120, 240, 50),
        win_lengths=(600, 1200, 240),
    ).to(device)
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=24000,
        n_fft=1024,
        win_length=1024,
        hop_length=256,
        n_mels=80,
        f_min=0.0,
        f_max=8000.0,
        power=1.0,
    ).to(device)

    opt_g = torch.optim.AdamW(
        trainer_model.xtts.hifigan_decoder.waveform_decoder.parameters(),
        lr=args.lr,
        betas=(0.8, 0.99),
        weight_decay=1e-4,
    )
    opt_d = torch.optim.AdamW(
        discriminator.parameters(),
        lr=args.lr,
        betas=(0.8, 0.99),
        weight_decay=1e-4,
    )

    train_dataset = XTTSDataset(config, train_samples, trainer_model.xtts.tokenizer, config.audio.sample_rate, is_eval=False)
    eval_dataset = XTTSDataset(config, eval_samples, trainer_model.xtts.tokenizer, config.audio.sample_rate, is_eval=True)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        collate_fn=train_dataset.collate_fn,
        num_workers=2,
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=eval_dataset.collate_fn,
        num_workers=2,
    )

    # Baseline eval before vocoder fine-tuning
    base_mel, base_stft = evaluate(trainer_model, eval_loader, mel_transform, stft_loss_fn, device, args.segment_frames)
    print(f"\n[Baseline Eval] Mel L1: {base_mel:.4f} | STFT: {base_stft:.4f}\n")
    best_eval_mel = base_mel

    global_step = 0
    for epoch in range(1, args.epochs + 1):
        running_mel, running_stft, running_d, n_batches = 0.0, 0.0, 0.0, 0

        for batch in train_loader:
            gpt_latents, speaker_emb, wav_24k, wav_lengths = extract_vocoder_inputs(trainer_model, batch, device)
            lat_seg, spk_seg, wav_seg = crop_aligned_segments(
                gpt_latents, speaker_emb, wav_24k, wav_lengths, seg_frames=args.segment_frames
            )
            # Need batch >= 2 because HifiDecoder.forward calls .squeeze(0) when B==1
            if lat_seg is None or lat_seg.shape[0] < 2:
                continue

            # 1. Generate predicted 24kHz waveform
            y_hat = trainer_model.xtts.hifigan_decoder(lat_seg, g=spk_seg)
            min_len = min(y_hat.shape[-1], wav_seg.shape[-1])
            y_hat = y_hat[..., :min_len]
            y_real = wav_seg[..., :min_len]

            # 2. Update Discriminator (LSGAN)
            opt_d.zero_grad()
            scores_real, _ = discriminator(y_real)
            scores_fake, _ = discriminator(y_hat.detach())
            loss_d = sum(torch.mean((sr - 1.0) ** 2) + torch.mean(sf ** 2) for sr, sf in zip(scores_real, scores_fake))
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(discriminator.parameters(), 1.0)
            opt_d.step()

            # 3. Update Generator (Mel L1 + Multi-Scale STFT + post-warmup GAN/Feature Matching)
            opt_g.zero_grad()
            loss_mel = compute_mel_l1(y_hat, y_real, mel_transform)
            lm, lsc = stft_loss_fn(y_hat.squeeze(1), y_real.squeeze(1))
            loss_stft = lm + lsc

            loss_g = 45.0 * loss_mel + 10.0 * loss_stft
            if global_step >= args.warmup_steps:
                with torch.no_grad():
                    _, feats_real = discriminator(y_real)
                scores_fake_g, feats_fake_g = discriminator(y_hat)
                loss_adv = sum(torch.mean((sf - 1.0) ** 2) for sf in scores_fake_g)
                loss_fm = 0.0
                for fr_l, ff_l in zip(feats_real, feats_fake_g):
                    for fr, ff in zip(fr_l, ff_l):
                        loss_fm = loss_fm + F.l1_loss(ff, fr.detach())
                loss_g = loss_g + 1.0 * loss_adv + 2.0 * loss_fm

            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(trainer_model.xtts.hifigan_decoder.waveform_decoder.parameters(), 1.0)
            opt_g.step()

            global_step += 1
            n_batches += 1
            running_mel += loss_mel.item()
            running_stft += loss_stft.item()
            running_d += loss_d.item()

            if global_step % 50 == 0:
                phase = "Warmup" if global_step < args.warmup_steps else "GAN+Recon"
                print(
                    f"Epoch {epoch}/{args.epochs} | Step {global_step} [{phase}] | "
                    f"Mel L1: {running_mel/n_batches:.4f} | STFT: {running_stft/n_batches:.4f} | "
                    f"D: {running_d/n_batches:.4f}"
                )

        if epoch % args.eval_interval == 0:
            eval_mel, eval_stft = evaluate(
                trainer_model, eval_loader, mel_transform, stft_loss_fn, device, args.segment_frames
            )
            print(f"\n--> EPOCH {epoch} EVAL | Mel L1: {eval_mel:.4f} (best: {best_eval_mel:.4f}) | STFT: {eval_stft:.4f}")

            if eval_mel < best_eval_mel:
                best_eval_mel = eval_mel
                save_path = os.path.join(args.output_dir, "best_model_vocoder.pth")
                torch.save({"model": trainer_model.state_dict(), "step": global_step, "epoch": epoch}, save_path)
                print(f"    ✓ Saved new best vocoder checkpoint -> {save_path}\n")

        # Always save latest checkpoint
        latest_path = os.path.join(args.output_dir, "latest_vocoder.pth")
        torch.save({"model": trainer_model.state_dict(), "step": global_step, "epoch": epoch}, latest_path)

    print("Vocoder fine-tuning complete!")


if __name__ == "__main__":
    main()
