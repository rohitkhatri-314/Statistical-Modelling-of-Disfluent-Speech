"""
tokenizer_patch.py
Registers Option B disfluency control tokens ([UM], [UH], <rep>, </rep>)
into CosyVoice 2's Qwen2 tokenizer both in-memory and by wrapping
get_qwen_tokenizer in cosyvoice/tokenizer/tokenizer.py so DataLoader
workers and inference frontends share identical special token IDs.
"""

from pathlib import Path

DISFLUENCY_TOKENS = ["[UM]", "[UH]", "<rep>", "</rep>"]

_WRAPPER_SNIPPET = """
# --- Option B Disfluency Special Tokens Patch ---
_orig_get_qwen_tokenizer = get_qwen_tokenizer
def get_qwen_tokenizer(*args, **kwargs):
    tok = _orig_get_qwen_tokenizer(*args, **kwargs)
    inner = getattr(tok, "tokenizer", tok)
    existing = list(getattr(inner, "additional_special_tokens", []) or [])
    extra = [t for t in ['[UM]', '[UH]', '<rep>', '</rep>'] if t not in existing and t not in inner.get_vocab()]
    if extra:
        inner.add_special_tokens({"additional_special_tokens": existing + extra})
    return tok
"""


def patch_cosyvoice_tokenizer_file(cosyvoice_repo: Path) -> bool:
    """Wrap get_qwen_tokenizer in cosyvoice/tokenizer/tokenizer.py to include DISFLUENCY_TOKENS."""
    tok_file = cosyvoice_repo / "cosyvoice" / "tokenizer" / "tokenizer.py"
    if not tok_file.is_file():
        print(f"[TokenizerPatch] {tok_file} not found — skipping file patch.")
        return False

    code = tok_file.read_text(encoding="utf-8")
    if "_orig_get_qwen_tokenizer" in code or all(t in code for t in DISFLUENCY_TOKENS):
        return False

    if "def get_qwen_tokenizer" in code:
        tok_file.write_text(code.rstrip() + "\n" + _WRAPPER_SNIPPET, encoding="utf-8")
        print(f"[TokenizerPatch] Wrapped get_qwen_tokenizer with {DISFLUENCY_TOKENS} in {tok_file}")
        return True

    print("[TokenizerPatch] get_qwen_tokenizer not found in tokenizer.py — will inject dynamically.")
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
