"""
prepare_cosyvoice2_data.py
Converts existing FluencyBank dataset_disfluent (22.05 kHz WAVs + metadata CSVs)
into CosyVoice 2 format (24 kHz WAVs, Option B explicit disfluency control tags,
Kaldi manifests, ONNX embeddings/speech tokens, and Apache Parquet shards).

Usage:
  # Local dry-run check of Option B tagging on metadata CSVs:
  python prepare_cosyvoice2_data.py --dataset-dir ../dataset_disfluent --dry-run

  # Full Colab / Linux preparation (resample 24k + Kaldi + ONNX features + Parquet):
  python prepare_cosyvoice2_data.py \
      --dataset-dir /content/dataset_disfluent \
      --output-dir /content/cosyvoice2_data \
      --cosyvoice-repo /content/CosyVoice \
      --pretrained-dir /content/CosyVoice/pretrained_models/CosyVoice2-0.5B
"""

import argparse
import csv
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path


TARGET_SR = 24000
VALID_SHORT_WORDS = {"a", "i", "o"}
# Common English short words that can legitimately precede a word sharing the same initial letter
NON_STUTTER_PAIRS = {
    ("a", "and"), ("a", "are"), ("a", "as"), ("a", "at"), ("a", "about"), ("a", "after"),
    ("a", "all"), ("a", "also"), ("a", "an"), ("a", "any"),
    ("i", "if"), ("i", "in"), ("i", "is"), ("i", "it"), ("i", "into"),
    ("to", "the"), ("to", "that"), ("to", "this"), ("to", "their"), ("to", "there"), ("to", "they"),
    ("in", "is"), ("in", "it"), ("in", "into"),
    ("it", "is"), ("it", "in"),
    ("on", "our"), ("on", "or"), ("on", "one"),
    ("so", "she"), ("so", "some"), ("so", "said"), ("so", "such"), ("so", "still"),
    ("at", "a"), ("at", "an"), ("at", "all"),
    ("no", "not"), ("no", "now"),
    ("be", "by"), ("be", "but"), ("be", "because"), ("be", "been"), ("be", "before"),
    ("do", "did"), ("do", "down"),
    ("he", "had"), ("he", "has"), ("he", "have"), ("he", "his"),
    ("we", "were"), ("we", "will"), ("we", "with"), ("we", "would"), ("we", "want"),
    ("my", "may"), ("my", "more"), ("my", "most"), ("my", "mother"), ("my", "major"),
    ("of", "or"), ("of", "our"), ("of", "one"), ("of", "on"),
    ("or", "of"), ("or", "on"), ("or", "one"), ("or", "other"),
    ("an", "and"), ("an", "as"), ("an", "at"),
    ("as", "a"), ("as", "an"), ("as", "at"), ("as", "all"),
    ("for", "from"), ("had", "his"), ("has", "his"), ("can", "come"), ("you", "your"),
}

# Hyphenated part-word stutter like "w-w-want", "co-covert", "ssss-sometimes"
HYPHEN_STUTTER_RE = re.compile(r"\b([a-zA-Z]{1,4}(?:-[a-zA-Z]{1,4})+-[a-zA-Z']+)\b")
FILLER_UM_RE = re.compile(r"\bum+\b", re.IGNORECASE)
FILLER_UH_RE = re.compile(r"\buh+\b", re.IGNORECASE)


def _strip_punct(tok: str) -> str:
    return re.sub(r"^[^a-zA-Z0-9']+|[^a-zA-Z0-9']+$", "", tok).lower()


def _is_partial_prefix(frag: str, nxt: str) -> bool:
    """Return True if `frag` is a fragmented stutter prefix of `nxt`."""
    if not frag or not nxt or frag == nxt:
        return False
    if (frag, nxt) in NON_STUTTER_PAIRS:
        return False
    # 1-letter fragment before a word starting with same letter (e.g., "p phd", "e everyone", "h haven't")
    if len(frag) == 1 and nxt.startswith(frag) and len(nxt) >= 2:
        # Exclude fluent English "a" + common vowel/a-words unless it's repeated "a a allow" (handled separately)
        if frag == "a" and nxt in {"and", "about", "after", "all", "also", "always", "another", "answer", "any", "around"}:
            return False
        if frag == "i":
            return False
        return True
    # 2-4 letter non-word prefix matching start of next word (e.g., "co covert", "comm communication", "st stutter")
    if 2 <= len(frag) <= 4 and nxt.startswith(frag) and len(nxt) > len(frag) + 1:
        # Avoid real English short words like "an answer", "in inside", "st" etc.
        real_short = {
            "an", "as", "at", "be", "by", "do", "go", "he", "hi", "if", "in", "is", "it",
            "me", "my", "no", "of", "oh", "ok", "on", "or", "so", "to", "up", "us", "we",
            "the", "and", "for", "are", "but", "not", "you", "all", "can", "had", "her",
            "was", "one", "our", "out", "day", "get", "has", "him", "his", "how", "man",
            "new", "now", "old", "see", "two", "way", "who", "did", "its", "let", "put",
            "say", "she", "too", "use", "has", "had",
        }
        if frag not in real_short:
            return True
    return False


def tag_disfluencies(text: str) -> str:
    """
    Apply Option B explicit disfluency control tags for CosyVoice 2:
      - Standalone 'um' -> [UM]
      - Standalone 'uh' -> [UH]
      - Hyphenated repetitions/prolongations (e.g. w-w-want) -> <rep> w w want </rep>
      - Consecutive word repetitions (i i i, to to) & partial-word prefixes (p phd, co co covert) -> <rep> ... </rep>
    """
    if not text:
        return ""

    # Preserve existing special tags if already applied
    text = re.sub(r"\s+", " ", text).strip()

    # 1. Convert standalone fillers
    text = FILLER_UM_RE.sub("[UM]", text)
    text = FILLER_UH_RE.sub("[UH]", text)

    # 2. Split tokens on whitespace and detect consecutive word/prefix repetition spans
    raw_tokens = text.split(" ")
    out_tokens = []
    i = 0
    n = len(raw_tokens)

    while i < n:
        tok = raw_tokens[i]

        # Skip existing tags
        if tok in {"[UM]", "[UH]"}:
            out_tokens.append(tok)
            i += 1
            continue

        # Handle hyphenated stutter token (e.g. "w-w-want.")
        m = HYPHEN_STUTTER_RE.match(_strip_punct(tok))
        if m:
            trail_punct = tok[len(tok.rstrip(".,!?")):]
            expanded = m.group(1).replace("-", " ")
            out_tokens.append(f"<rep> {expanded} </rep>{trail_punct}")
            i += 1
            continue

        clean_i = _strip_punct(tok)
        if not clean_i:
            out_tokens.append(tok)
            i += 1
            continue

        # Look ahead for identical consecutive words or partial-prefix chains
        j = i + 1
        while j < n:
            if raw_tokens[j] in {"[UM]", "[UH]"}:
                break
            clean_j = _strip_punct(raw_tokens[j])
            clean_prev = _strip_punct(raw_tokens[j - 1])
            if not clean_j:
                break
            # Exact repeat with previous token in chain, OR partial prefix leading into clean_j
            if clean_j == clean_prev or _is_partial_prefix(clean_prev, clean_j):
                j += 1
            else:
                break

        if j > i + 1:
            span = raw_tokens[i:j]
            last_tok = span[-1]
            stripped_last = last_tok.rstrip(".,!?")
            trail_punct = last_tok[len(stripped_last):]
            span[-1] = stripped_last
            out_tokens.append(f"<rep> {' '.join(span)} </rep>{trail_punct}")
            i = j
        else:
            out_tokens.append(tok)
            i += 1

    tagged = " ".join(out_tokens)
    tagged = re.sub(r"\s+", " ", tagged).strip()
    return tagged


def read_xtts_metadata(csv_path: Path):
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="|")
        for row in reader:
            rows.append({
                "audio_file": row["audio_file"].strip(),
                "text": row["text"].strip(),
                "speaker_name": row["speaker_name"].strip(),
            })
    return rows


def resample_wav(src_wav: Path, dst_wav: Path, target_sr: int = TARGET_SR):
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    if dst_wav.exists() and dst_wav.stat().st_size > 0:
        return
    try:
        import torch
        import torchaudio
        wav, sr = torchaudio.load(str(src_wav))
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sr != target_sr:
            wav = torchaudio.functional.resample(wav, sr, target_sr)
        torchaudio.save(str(dst_wav), wav, target_sr, encoding="PCM_S", bits_per_sample=16)
    except ImportError:
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(src_wav),
            "-ac", "1", "-ar", str(target_sr), "-c:a", "pcm_s16le",
            str(dst_wav),
        ]
        subprocess.run(cmd, check=True)


def write_kaldi_split(rows, dataset_dir: Path, wavs_24k_dir: Path, split_dir: Path, dry_run: bool = False):
    split_dir.mkdir(parents=True, exist_ok=True)
    spk2utts = defaultdict(list)
    tag_counts = Counter()

    wav_scp_lines = []
    utt2spk_lines = []
    text_lines = []
    examples = []

    for row in rows:
        rel_audio = row["audio_file"]
        src_wav = dataset_dir / rel_audio
        utt_id = Path(rel_audio).stem
        spk_id = row["speaker_name"]
        raw_text = row["text"]
        tagged_text = tag_disfluencies(raw_text)

        tag_counts["[UM]"] += tagged_text.count("[UM]")
        tag_counts["[UH]"] += tagged_text.count("[UH]")
        tag_counts["<rep>"] += tagged_text.count("<rep>")

        if raw_text != tagged_text and len(examples) < 8:
            examples.append((raw_text, tagged_text))

        dst_wav = (wavs_24k_dir / f"{utt_id}.wav").resolve()
        if not dry_run:
            if not src_wav.is_file():
                raise FileNotFoundError(f"Missing audio file: {src_wav}")
            resample_wav(src_wav, dst_wav, TARGET_SR)

        wav_scp_lines.append(f"{utt_id} {dst_wav}\n")
        utt2spk_lines.append(f"{utt_id} {spk_id}\n")
        text_lines.append(f"{utt_id} {tagged_text}\n")
        spk2utts[spk_id].append(utt_id)

    if not dry_run:
        (split_dir / "wav.scp").write_text("".join(wav_scp_lines), encoding="utf-8")
        (split_dir / "utt2spk").write_text("".join(utt2spk_lines), encoding="utf-8")
        (split_dir / "text").write_text("".join(text_lines), encoding="utf-8")
        spk2utt_lines = [f"{spk} {' '.join(utts)}\n" for spk, utts in sorted(spk2utts.items())]
        (split_dir / "spk2utt").write_text("".join(spk2utt_lines), encoding="utf-8")

    return {
        "utterances": len(rows),
        "speakers": len(spk2utts),
        "tag_counts": dict(tag_counts),
        "examples": examples,
    }


def run_cosyvoice_tools(cosyvoice_repo: Path, pretrained_dir: Path, split_dir: Path, num_utts_per_parquet: int, num_proc: int):
    tools_dir = cosyvoice_repo / "tools"
    campplus = pretrained_dir / "campplus.onnx"
    speech_tok = pretrained_dir / "speech_tokenizer_v2.onnx"

    if not campplus.is_file():
        raise FileNotFoundError(f"campplus.onnx not found at {campplus}")
    if not speech_tok.is_file():
        raise FileNotFoundError(f"speech_tokenizer_v2.onnx not found at {speech_tok}")

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{cosyvoice_repo}:{cosyvoice_repo / 'third_party' / 'Matcha-TTS'}:{env.get('PYTHONPATH', '')}"

    print(f"  [1/3] Extracting speaker embeddings (campplus) for {split_dir.name}...")
    subprocess.run(
        [sys.executable, str(tools_dir / "extract_embedding.py"),
         "--dir", str(split_dir), "--onnx_path", str(campplus)],
        check=True, env=env
    )

    print(f"  [2/3] Extracting 25 Hz speech tokens (speech_tokenizer_v2) for {split_dir.name}...")
    subprocess.run(
        [sys.executable, str(tools_dir / "extract_speech_token.py"),
         "--dir", str(split_dir), "--onnx_path", str(speech_tok)],
        check=True, env=env
    )

    parquet_dir = split_dir / "parquet"
    parquet_dir.mkdir(parents=True, exist_ok=True)
    print(f"  [3/3] Packing Parquet shards into {parquet_dir}...")
    subprocess.run(
        [sys.executable, str(tools_dir / "make_parquet_list.py"),
         "--num_utts_per_parquet", str(num_utts_per_parquet),
         "--num_processes", str(num_proc),
         "--src_dir", str(split_dir),
         "--des_dir", str(parquet_dir)],
        check=True, env=env
    )


def parse_args():
    p = argparse.ArgumentParser(description="Prepare dataset_disfluent for CosyVoice 2 fine-tuning.")
    p.add_argument("--dataset-dir", type=Path, default=Path("/content/dataset_disfluent"))
    p.add_argument("--output-dir", type=Path, default=Path("/content/cosyvoice2_data"))
    p.add_argument("--cosyvoice-repo", type=Path, default=Path("/content/CosyVoice"))
    p.add_argument("--pretrained-dir", type=Path, default=Path("/content/CosyVoice/pretrained_models/CosyVoice2-0.5B"))
    p.add_argument("--num-utts-per-parquet", type=int, default=500)
    p.add_argument("--num-proc", type=int, default=2)
    p.add_argument("--skip-tools", action="store_true", help="Only resample WAVs and write Kaldi manifests.")
    p.add_argument("--dry-run", action="store_true", help="Validate Option B tagging and counts without writing files.")
    return p.parse_args()


def main():
    args = parse_args()
    train_csv = args.dataset_dir / "metadata_train.csv"
    eval_csv = args.dataset_dir / "metadata_eval.csv"

    if not train_csv.is_file() or not eval_csv.is_file():
        raise FileNotFoundError(f"Expected metadata_train.csv & metadata_eval.csv in {args.dataset_dir}")

    train_rows = read_xtts_metadata(train_csv)
    eval_rows = read_xtts_metadata(eval_csv)
    wavs_24k = args.output_dir / "wavs_24k"

    print(f"Loaded dataset_disfluent: {len(train_rows)} train, {len(eval_rows)} eval")
    train_stats = write_kaldi_split(train_rows, args.dataset_dir, wavs_24k, args.output_dir / "train", dry_run=args.dry_run)
    eval_stats = write_kaldi_split(eval_rows, args.dataset_dir, wavs_24k, args.output_dir / "eval", dry_run=args.dry_run)

    print("\n=== Option B Tagging Summary ===")
    print(f"Train ({train_stats['utterances']} utts, {train_stats['speakers']} spks): {train_stats['tag_counts']}")
    print(f"Eval  ({eval_stats['utterances']} utts, {eval_stats['speakers']} spks): {eval_stats['tag_counts']}")
    print("\nSample Tagged Transcripts:")
    for raw, tagged in train_stats["examples"][:5]:
        print(f"  RAW   : {raw}")
        print(f"  TAGGED: {tagged}\n")

    if args.dry_run:
        print("[Dry Run Complete] No audio or manifest files written.")
        return

    if not args.skip_tools:
        for split in ("train", "eval"):
            run_cosyvoice_tools(
                args.cosyvoice_repo,
                args.pretrained_dir,
                args.output_dir / split,
                args.num_utts_per_parquet,
                args.num_proc,
            )

    print(f"\n✓ CosyVoice 2 data preparation complete! Parquet lists ready at:")
    print(f"  - {args.output_dir / 'train' / 'parquet' / 'data.list'}")
    print(f"  - {args.output_dir / 'eval' / 'parquet' / 'data.list'}")


if __name__ == "__main__":
    main()
