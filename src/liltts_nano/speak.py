"""High-level Ukrainian text-to-speech inference API for `liltts-nano v7.6 Zero-Click True H+N`."""

import os
import re
import wave
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch

from .model import LilTTSNanoV76, SR
from .ukrainian import ACUTE, STRESS, normalize, phrase_words, stress_text

_LAUGH_WORD_RE = re.compile(r"^х[ае]?(?:-х[ае]?)*$", re.IGNORECASE)
_HAS_LAUGH_RE = re.compile(r"(?:^|[\s,!.?;:—(«\"'])(?:х[ае]?(?:-х[ае]?)+|хаха+|хехе+)", re.IGNORECASE)


def load_model(checkpoint_path: Optional[str] = None, device: str = "cpu") -> Tuple[LilTTSNanoV76, dict]:
    """Load a `liltts-nano` PyTorch checkpoint (auto-downloads from Hugging Face Hub if omitted)."""
    if checkpoint_path is None:
        from huggingface_hub import hf_hub_download
        checkpoint_path = hf_hub_download("skypro1111/liltts-nano", "liltts-nano.pt")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    vocab = ckpt["vocab"]
    styles = ckpt["styles"]
    f0_mu, f0_sd = float(ckpt["f0_mu"]), float(ckpt["f0_sd"])
    model = LilTTSNanoV76(len(vocab), len(styles) - 1, f0_mu, f0_sd).to(device).eval()
    model.load_state_dict(ckpt["model"], strict=True)
    meta = {
        "vocab": vocab,
        "styles": styles,
        "sym_to_id": {s: i for i, s in enumerate(vocab)},
        "sp_id": vocab.index("<sp>"),
        "f0_mu": f0_mu,
        "f0_sd": f0_sd,
    }
    return model, meta


def _compute_word_pos(tok_ids, sp_id: int) -> np.ndarray:
    L = len(tok_ids)
    w_idx = np.zeros(L, dtype=np.int32)
    cur = 0
    for i, tid in enumerate(tok_ids):
        if tid == sp_id:
            cur += 1
        w_idx[i] = cur
    nw = max(cur, 1)
    out = np.zeros((L, 2), dtype=np.float32)
    out[:, 0] = w_idx / float(nw)
    out[:, 1] = (nw - w_idx) / float(nw)
    return out


def _text_to_tokens(text: str, sym_to_id: dict, auto_stress: bool = True):
    t_strip = text.strip().rstrip('"\'»”)*')
    is_q = 1 if (t_strip.endswith("?") or t_strip.endswith("?!") or t_strip.endswith("!?")) else 0
    is_e = 1 if (t_strip.endswith("!") or t_strip.endswith("?!") or t_strip.endswith("!?")) else 0

    parts = re.findall(r"\*[^*]+\*|[\w'+́ˈ-]+|[.,!?;:—…]+", text)
    out = [(sym_to_id["<bos>"], 0, 0)]
    first_word = True
    for part in parts:
        is_focus = 0
        raw = part
        if raw.startswith("*") and raw.endswith("*"):
            is_focus = 1
            raw = raw[1:-1]
        raw = raw.replace("+", STRESS).replace(ACUTE, STRESS)
        if re.fullmatch(r"[.,!?;:—…]+", raw):
            for ch in raw:
                if ch in sym_to_id:
                    out.append((sym_to_id[ch], 0, 0))
            continue
        norm = normalize(raw)
        if auto_stress:
            try:
                norm = stress_text(norm)
            except Exception:
                pass
        for word_phones in phrase_words(norm):
            if not first_word:
                out.append((sym_to_id["<sp>"], 0, 0))
            first_word = False
            for ph, st in word_phones:
                if ph in sym_to_id:
                    out.append((sym_to_id[ph], int(st), is_focus))
                else:
                    base = ph.rstrip("ːʲ")
                    if base in sym_to_id:
                        out.append((sym_to_id[base], int(st), is_focus))
    out.append((sym_to_id["<eos>"], 0, 0))
    return out, is_q, is_e


def _parse_style(style: Optional[Union[str, Dict[str, float]]], strength: float, styles: list) -> np.ndarray:
    n_st = len(styles) - 1
    vec = np.zeros(n_st, dtype=np.float32)
    if not style:
        return vec
    if isinstance(style, dict):
        items = style.items()
    else:
        items = []
        for piece in str(style).split(","):
            piece = piece.strip()
            if not piece or piece == "neutral":
                continue
            if ":" in piece:
                k, v = piece.split(":", 1)
                items.append((k.strip(), float(v)))
            else:
                items.append((piece, 1.0))
    for k, v in items:
        if k in styles and k != "neutral":
            vec[styles.index(k) - 1] = float(v) * float(strength)
    return vec


def _split_sentences(text: str):
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    raw_sents = re.split(r"(?<=[.!?…])\s+(?=[\"'(\[]?\*?[A-ZА-ЯІЇЄҐ0-9])", cleaned)
    results, prefix, join_next = [], "", False
    for s in raw_sents:
        words = [re.sub(r"^[^\w]+|[^\w]+$", "", w) for w in s.split()]
        words = [w for w in words if w]
        is_laugh = bool(words) and all(_LAUGH_WORD_RE.match(w) for w in words)
        if is_laugh:
            if results:
                results[-1] += " " + s
                join_next = True
            else:
                prefix = (prefix + " " + s).strip()
        elif join_next:
            results[-1] += " " + s
            join_next = False
        else:
            results.append((prefix + " " + s).strip())
            prefix = ""
    return results if results or not prefix else [prefix]


def synthesize(
    model: LilTTSNanoV76,
    meta: dict,
    text: str,
    style: Optional[Union[str, Dict[str, float]]] = None,
    strength: float = 1.0,
    speed: float = 1.0,
    auto_stress: bool = True,
    seed: int = 42,
) -> Tuple[np.ndarray, int]:
    """Synthesize Ukrainian speech from text -> (float32 samples in [-1, 1], 24000)."""
    device = next(model.parameters()).device
    styles = meta["styles"]
    base_emo = _parse_style(style, strength, styles)
    laugh_idx = styles.index("laughing") - 1 if "laughing" in styles else -1
    happy_idx = styles.index("happy") - 1 if "happy" in styles else -1
    whisp_idx = styles.index("whispers") - 1 if "whispers" in styles else -1

    chunks = []
    for idx, sent in enumerate(_split_sentences(text)):
        toks, is_q, is_e = _text_to_tokens(sent, meta["sym_to_id"], auto_stress=auto_stress)
        tids = torch.tensor([[t[0] for t in toks]], dtype=torch.long, device=device)
        st = torch.tensor([[t[1] for t in toks]], dtype=torch.long, device=device)
        fo = torch.tensor([[t[2] for t in toks]], dtype=torch.float32, device=device)
        wp = torch.from_numpy(_compute_word_pos([t[0] for t in toks], meta["sp_id"])).unsqueeze(0).to(device)

        emo = base_emo.copy()
        if laugh_idx >= 0 and emo[laugh_idx] > 0.05:
            lv = float(emo[laugh_idx])
            if _HAS_LAUGH_RE.search(sent):
                emo[laugh_idx] = min(lv * 0.85, 1.05)
                if happy_idx >= 0:
                    emo[happy_idx] += lv * 0.20
            else:
                emo[laugh_idx] = min(lv * 0.45, 0.55)
                if happy_idx >= 0:
                    emo[happy_idx] += lv * 0.55

        wb = float(np.clip(emo[whisp_idx], 0.0, 1.0)) if whisp_idx >= 0 else 0.0
        if whisp_idx >= 0 and emo[whisp_idx] > 1.0:
            emo[whisp_idx] = 1.0  # Keep whisper conditioning in-distribution [0, 1]
        ev = torch.from_numpy(emo).unsqueeze(0).to(device)
        wav = model.synthesize_tokens(
            tids, st, wp, fo, ev,
            torch.tensor([is_q], dtype=torch.long, device=device),
            torch.tensor([is_e], dtype=torch.long, device=device),
            speed=speed, cfg_emo=1.8, whisper_blend=wb, seed=seed + idx * 100,
        )
        chunks.append(wav)

    if not chunks:
        return np.zeros(0, dtype=np.float32), SR
    gap = np.zeros(int(0.12 * SR), dtype=np.float32)
    out = chunks[0]
    for c in chunks[1:]:
        out = np.concatenate([out, gap, c])
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    if peak > 0.99:
        out = out * (0.99 / peak)
    return out.astype(np.float32), SR


def write_wav(path: str, samples: np.ndarray, sample_rate: int = SR):
    """Write mono 16-bit PCM WAV."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    x = np.clip(samples, -1.0, 1.0)
    i16 = (x * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(i16.tobytes())
