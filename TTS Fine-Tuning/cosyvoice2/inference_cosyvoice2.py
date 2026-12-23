"""
inference_cosyvoice2.py
Inference script for fine-tuned CosyVoice 2 (CosyVoice2-0.5B) on disfluent speech.
Works seamlessly with:
  - Stage 1 only (Fine-tuned LLM + Pretrained Flow + Pretrained HiFi-GAN)
  - Stage 1 + Stage 2 (Fine-tuned LLM + Fine-tuned Flow + Pretrained HiFi-GAN)
  - Base CosyVoice 2 (if no fine-tuned checkpoints exist)

Usage:
  python inference_cosyvoice2.py --suite
  python inference_cosyvoice2.py --text "[UM] I <rep> w w want </rep> to speak." --output /content/out.wav
  python inference_cosyvoice2.py --interactive
"""

import argparse
import os
import sys
from pathlib import Path

import torch
import torchaudio

from tokenizer_patch import ensure_tokens_on_tokenizer, patch_cosyvoice_tokenizer_file


DEFAULT_SUITE = [
    ("part_word_rep", "I <rep> w w want </rep> to go to the <rep> m m market </rep> today."),
    ("whole_word_rep", "Up until last year I was a <rep> co co covert </rep> stutterer."),
    ("filled_pause_rep", "[UM] I don't know [UH] <rep> it it </rep> ended when I was seventeen."),
    ("fluent_baseline", "Up until last year I was a covert stutterer."),
]


def load_cosyvoice2_model(
    cosyvoice_repo: Path,
    pretrained_dir: Path,
    llm_ckpt: Path = None,
    flow_ckpt: Path = None,
    fp16: bool = True,
):
    repo = str(cosyvoice_repo.resolve())
    matcha = str((cosyvoice_repo / "third_party" / "Matcha-TTS").resolve())
    if repo not in sys.path:
        sys.path.insert(0, repo)
    if matcha not in sys.path:
        sys.path.insert(0, matcha)

    patch_cosyvoice_tokenizer_file(cosyvoice_repo)

    from cosyvoice.cli.cosyvoice import CosyVoice2

    use_fp16 = fp16 and torch.cuda.is_available()
    model = CosyVoice2(str(pretrained_dir), load_jit=False, load_trt=False, fp16=use_fp16)

    # Ensure Option B tokens exist on active frontend tokenizer
    tok_ids = ensure_tokens_on_tokenizer(model.frontend.tokenizer)
    vocab_needed = max(tok_ids.values()) + 1
    qwen_hf = model.model.llm.llm.model
    if vocab_needed > qwen_hf.get_input_embeddings().weight.shape[0]:
        qwen_hf.resize_token_embeddings(vocab_needed)

    # Load Stage 1 LLM checkpoint if available
    if llm_ckpt and llm_ckpt.is_file():
        print(f"[Load] Injecting Stage 1 fine-tuned LLM: {llm_ckpt}")
        llm_state = torch.load(llm_ckpt, map_location="cpu")
        model.model.llm.load_state_dict(llm_state, strict=False)
    else:
        print("[Load] Using base pretrained LLM weights (Stage 1 checkpoint not found).")

    # Load Stage 2 Flow checkpoint if available
    if flow_ckpt and flow_ckpt.is_file():
        print(f"[Load] Injecting Stage 2 fine-tuned Flow Matching: {flow_ckpt}")
        flow_state = torch.load(flow_ckpt, map_location="cpu")
        model.model.flow.load_state_dict(flow_state, strict=False)
    else:
        print("[Load] Using pretrained Flow Matching weights (Stage 2 optional / not yet run).")

    if use_fp16:
        model.model.llm.half()
        model.model.flow.half()
    return model


def synthesize_one(model, tts_text: str, prompt_text: str, prompt_wav_path: str, out_path: str):
    from cosyvoice.utils.file_utils import load_wav

    prompt_speech_16k = load_wav(prompt_wav_path, 16000)
    chunks = []
    # text_frontend=False is critical so [UM], [UH], <rep>, </rep> are NOT stripped/normalized
    for chunk in model.inference_zero_shot(
        tts_text=tts_text,
        prompt_text=prompt_text,
        prompt_speech_16k=prompt_speech_16k,
        stream=False,
        text_frontend=False,
    ):
        chunks.append(chunk["tts_speech"].cpu())

    audio = torch.cat(chunks, dim=-1) if len(chunks) > 1 else chunks[0]
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    torchaudio.save(out_path, audio, model.sample_rate)
    dur = audio.shape[-1] / model.sample_rate
    print(f"  ✓ Saved {out_path} ({dur:.2f}s @ {model.sample_rate} Hz)")
    return out_path


def parse_args():
    p = argparse.ArgumentParser(description="CosyVoice 2 Disfluent Speech Inference")
    p.add_argument("--cosyvoice-repo", type=Path, default=Path("/content/CosyVoice"))
    p.add_argument("--pretrained-dir", type=Path,
                   default=Path("/content/CosyVoice/pretrained_models/CosyVoice2-0.5B"))
    p.add_argument("--llm-ckpt", type=Path,
                   default=Path("/content/drive/MyDrive/cosyvoice2_stutter_checkpoints/llm/llm_best.pt"))
    p.add_argument("--flow-ckpt", type=Path,
                   default=Path("/content/drive/MyDrive/cosyvoice2_stutter_checkpoints/flow/flow_best.pt"))
    p.add_argument("--ref-wav", type=str,
                   default="/content/dataset_disfluent/wavs/24fb_PAR_000_29.240_34.830.wav")
    p.add_argument("--ref-text", type=str,
                   default="Um in my daily life it doesn't have a have a an impact on me.")
    p.add_argument("--text", type=str, default=None)
    p.add_argument("--output", type=str, default="/content/cosyvoice2_out.wav")
    p.add_argument("--out-dir", type=Path, default=Path("/content/cosyvoice2_suite"))
    p.add_argument("--suite", action="store_true", help="Run 4-prompt disfluency comparison suite")
    p.add_argument("--interactive", action="store_true", help="Interactive prompt loop")
    p.add_argument("--no-fp16", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    model = load_cosyvoice2_model(
        args.cosyvoice_repo,
        args.pretrained_dir,
        llm_ckpt=args.llm_ckpt,
        flow_ckpt=args.flow_ckpt,
        fp16=not args.no_fp16,
    )

    if args.suite:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        print("\nRunning 4-Prompt Stuttered Speech Test Suite:")
        for label, prompt in DEFAULT_SUITE:
            print(f"\n[{label}] {prompt}")
            synthesize_one(
                model,
                prompt,
                args.ref_text,
                args.ref_wav,
                str(args.out_dir / f"{label}.wav"),
            )
    elif args.interactive:
        print("\nInteractive Mode — type prompts (include [UM], [UH], <rep>...</rep>) or 'quit':")
        idx = 0
        while True:
            try:
                txt = input(">>> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not txt or txt.lower() in {"q", "quit", "exit"}:
                break
            idx += 1
            synthesize_one(model, txt, args.ref_text, args.ref_wav, f"/content/cv2_interactive_{idx:03d}.wav")
    else:
        txt = args.text or "Up until last year I was a <rep> co co covert </rep> stutterer."
        print(f"\nSynthesizing: {txt}")
        synthesize_one(model, txt, args.ref_text, args.ref_wav, args.output)


if __name__ == "__main__":
    main()
