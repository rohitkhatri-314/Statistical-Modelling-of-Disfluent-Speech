"""
tokenizer_patch.py
Registers Option B disfluency control tokens ([UM], [UH], <rep>, </rep>)
into CosyVoice 2's Qwen2 tokenizer both in-memory and by patching
CosyVoice's tokenizer.py when needed.
"""

from pathlib import Path

DISFLUENCY_TOKENS = ["[UM]", "[UH]", "<rep>", "</rep>"]


def patch_cosyvoice_tokenizer_file(cosyvoice_repo: Path) -> bool:
    """Ensure CosyVoice2Tokenizer in cosyvoice/tokenizer/tokenizer.py includes DISFLUENCY_TOKENS."""
    tok_file = cosyvoice_repo / "cosyvoice" / "tokenizer" / "tokenizer.py"
    if not tok_file.is_file():
        print(f"[TokenizerPatch] {tok_file} not found — skipping file patch.")
        return False

    code = tok_file.read_text(encoding="utf-8")
    if all(t in code for t in DISFLUENCY_TOKENS):
        return False

    target = "'[mn]'"
    replacement = "'[mn]', '[UM]', '[UH]', '<rep>', '</rep>'"
    if target in code:
        code = code.replace(target, replacement, 1)
        tok_file.write_text(code, encoding="utf-8")
        print(f"[TokenizerPatch] Registered {DISFLUENCY_TOKENS} in {tok_file}")
        return True

    print("[TokenizerPatch] Could not find anchor '[mn]' in tokenizer.py — will inject dynamically.")
    return False


def ensure_tokens_on_tokenizer(tokenizer):
    """Idempotently add DISFLUENCY_TOKENS to an instantiated Qwen tokenizer wrapper."""
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    existing = list(getattr(tok, "additional_special_tokens", []) or [])
    to_add = [t for t in DISFLUENCY_TOKENS if t not in existing and t not in tok.get_vocab()]
    if to_add:
        tok.add_special_tokens({"additional_special_tokens": existing + to_add})
    ids = {t: tok.convert_tokens_to_ids(t) for t in DISFLUENCY_TOKENS}
    return ids
