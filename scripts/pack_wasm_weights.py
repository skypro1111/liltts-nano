"""Pack `liltts-nano v7.6` Zero-Click True H+N (`v76_full_tts.pt`) into compact `v76_weights.bin`
(4-bit nibbles + fp16 scales + 31-tap Kaiser LP/BP/HP FIRs, ZERO Snake1d!) and generate `liltts_v76_slots.h`.
"""

import json
import os
import struct
import sys
from importlib import import_module

import numpy as np
import torch

sys.path.insert(0, os.path.abspath("liltts-nano"))
v71 = import_module("08b_train_v71_minivocos")
v73 = import_module("08d_train_v73_minihifigan")
v7 = import_module("08f_train_v7_full_tts")
v76 = import_module("08l_train_v76_hn_clean_laugh")


def to_macro(name: str) -> str:
    return "W_" + name.replace(".", "_").upper()


def pack_v76(ckpt_path: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    vocab = ckpt["vocab"]
    styles = ckpt["styles"]
    f0_mu, f0_sd = float(ckpt["f0_mu"]), float(ckpt["f0_sd"])

    model = v76.LilTTSNanoV76(len(vocab), len(styles) - 1, f0_mu, f0_sd).eval()
    model.load_state_dict(ckpt["model"], strict=True)

    # Kind codes: 0=f32, 1=i4_ax0 (fp16 scales), 3=i8_ax0 (fp16 scales)
    entries = []
    packed_names = set()

    def add_f32(name: str, arr: np.ndarray):
        a = np.ascontiguousarray(arr, dtype=np.float32)
        entries.append((name, 0, a.size, 0, 0, 0, a.tobytes()))

    def add_i4(name: str, w_q: torch.Tensor, scale: torch.Tensor):
        q = np.ascontiguousarray(w_q.detach().cpu().numpy(), dtype=np.int8)
        s = np.ascontiguousarray(scale.detach().cpu().view(-1).numpy(), dtype=np.float16)
        u = (q.reshape(-1).astype(np.int16) + 8).astype(np.uint8)
        if len(u) & 1:
            u = np.concatenate([u, np.array([8], dtype=np.uint8)])
        nib = ((u[0::2] & 0x0F) | ((u[1::2] & 0x0F) << 4)).tobytes()
        entries.append((name, 1, q.size, s.size, 0, 0, s.tobytes() + nib))

    def add_i8(name: str, w_q: torch.Tensor, scale: torch.Tensor):
        q = np.ascontiguousarray(w_q.detach().cpu().numpy(), dtype=np.int8)
        s = np.ascontiguousarray(scale.detach().cpu().view(-1).numpy(), dtype=np.float16)
        entries.append((name, 3, q.size, s.size, 0, 0, s.tobytes() + q.tobytes()))

    for mod_name, mod in model.named_modules():
        if isinstance(mod, (v7.Int4Linear, v7.Int4Embedding, v71.Int4GroupLinear, v73.Int4Conv1d)):
            w_q, s = mod.quant_weight()
            add_i4(f"{mod_name}.weight", w_q, s)
            packed_names.add(f"{mod_name}.weight")
            if getattr(mod, "bias", None) is not None:
                add_f32(f"{mod_name}.bias", mod.bias.detach().cpu().numpy())
                packed_names.add(f"{mod_name}.bias")
        elif isinstance(mod, v71.Int8Linear):
            w_q, s = mod.quant_weight()
            add_i8(f"{mod_name}.weight", w_q, s)
            packed_names.add(f"{mod_name}.weight")
            if mod.bias is not None:
                add_f32(f"{mod_name}.bias", mod.bias.detach().cpu().numpy())
                packed_names.add(f"{mod_name}.bias")

    for pname, param in model.named_parameters():
        if pname in packed_names:
            continue
        arr = param.detach().cpu().numpy()
        if arr.size >= 512 and arr.ndim >= 2:
            t = param.detach().cpu().float()
            flat = t.view(t.shape[0], -1)
            s = (flat.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-6)
            view_shape = [t.shape[0]] + [1] * (t.ndim - 1)
            w_q = torch.round(torch.clamp(t / s.view(view_shape), -127.0, 127.0))
            add_i8(pname, w_q, s)
        else:
            add_f32(pname, arr)

    # Embed exact 31-tap Kaiser LP (0-4.8 kHz), BP (0.22-4.8 kHz) & HP (4.8-12 kHz) FIRs!
    add_f32("voc.fir_lp", model.voc.fir_lp.detach().cpu().view(-1).numpy())
    add_f32("voc.fir_bp", model.voc.fir_bp.detach().cpu().view(-1).numpy())
    add_f32("voc.fir_hp", model.voc.fir_hp.detach().cpu().view(-1).numpy())

    out = bytearray()
    out.extend(b"LV76")
    out.extend(struct.pack("<I", len(entries)))
    for name, kind, numel, s_len, dim1, dim2, payload in entries:
        out.extend(struct.pack("<BIIIIII", kind, numel, s_len, dim1, dim2, len(payload), 0))
        out.extend(payload)

    bin_path = os.path.join(out_dir, "v76_weights.bin")
    with open(bin_path, "wb") as f:
        f.write(out)

    hdr_path = os.path.join(out_dir, "liltts_v76_slots.h")
    name_to_id = {e[0]: idx for idx, e in enumerate(entries)}
    lines = [
        "#pragma once",
        f"#define NUM_WEIGHTS {len(entries)}",
        "",
    ]
    for idx, (name, kind, numel, *_rest) in enumerate(entries):
        lines.append(f"#define {to_macro(name)} {idx} /* numel={numel} kind={kind} */")

    lines.append("")
    lines.append("typedef struct { int cfilm, qkv, att_o, att_g, dw_w, dw_b, up_w, up_b, dn_w, ffn_g; } RoPESlots;")
    lines.append("static const RoPESlots ENC_SLOTS[4] = {")
    for i in range(4):
        p = f"enc_blocks.{i}"
        vals = [name_to_id[f"{p}.{k}"] for k in ("cfilm.weight","qkv.weight","att_o.weight","att_g","dw.weight","dw.bias","up.weight","up.bias","dn.weight","ffn_g")]
        lines.append("  {" + ", ".join(map(str, vals)) + "},")
    lines.append("};")

    lines.append("typedef struct { int cfilm, dw_w, dw_b, pw1_w, pw1_b, pw2_w, gamma; } FiLMShuffleSlots;")
    lines.append("static const FiLMShuffleSlots PFLOW_SLOTS[3] = {")
    for i in range(3):
        p = f"pflow.blocks.{i}"
        vals = [name_to_id[f"{p}.{k}"] for k in ("cfilm.weight","dw.weight","dw.bias","pw1.weight","pw1.bias","pw2.weight","gamma")]
        lines.append("  {" + ", ".join(map(str, vals)) + "},")
    lines.append("};")

    lines.append("static const FiLMShuffleSlots ACO_SLOTS[6] = {")
    for i in range(6):
        p = f"aco.blocks.{i}"
        vals = [name_to_id[f"{p}.{k}"] for k in ("cfilm.weight","dw.weight","dw.bias","pw1.weight","pw1.bias","pw2.weight","gamma")]
        lines.append("  {" + ", ".join(map(str, vals)) + "},")
    lines.append("};")

    lines.append("typedef struct { int dw_w, dw_b, pw1_w, pw1_b, pw2_w, gamma; } ShuffleSlots;")
    lines.append("static const ShuffleSlots VOC_PRE_SLOTS[2] = {")
    for i in range(2):
        p = f"voc.pre_blocks.{i}"
        vals = [name_to_id[f"{p}.{k}"] for k in ("dw.weight","dw.bias","pw1.weight","pw1.bias","pw2.weight","gamma")]
        lines.append("  {" + ", ".join(map(str, vals)) + "},")
    lines.append("};")

    # ALL 4 stages in v7.6 use pure SiLU (ZERO Snake1d!)
    lines.append("typedef struct { int dw0_w, dw0_b, pw0_w, pw0_b, dw1_w, dw1_b, pw1_w, pw1_b, gammas; } ResSlots;")
    lines.append("static const ResSlots VOC_RES_SLOTS[4][2] = {")
    for s in range(4):
        row = []
        for r in range(2):
            p = f"voc.res_blocks.{s}.{r}"
            vals = [
                name_to_id[f"{p}.dws.0.weight"], name_to_id[f"{p}.dws.0.bias"], name_to_id[f"{p}.pws.0.weight"], name_to_id[f"{p}.pws.0.bias"],
                name_to_id[f"{p}.dws.1.weight"], name_to_id[f"{p}.dws.1.bias"], name_to_id[f"{p}.pws.1.weight"], name_to_id[f"{p}.pws.1.bias"],
                name_to_id[f"{p}.gammas"],
            ]
            row.append("{" + ",".join(map(str, vals)) + "}")
        lines.append("  {" + ", ".join(row) + "},")
    lines.append("};")

    lines.append("static const int VOC_UP_W[4] = {" + ", ".join(str(name_to_id[f"voc.up_convs.{i}.weight"]) for i in range(4)) + "};")
    lines.append("static const int VOC_UP_B[4] = {" + ", ".join(str(name_to_id[f"voc.up_convs.{i}.bias"]) for i in range(4)) + "};")

    with open(hdr_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    meta_path = os.path.join(out_dir, "v76_meta.json")
    n_params = sum(p.numel() for p in model.parameters())
    json.dump({
        "version": "v7.6-hn-zeroclick",
        "vocab": vocab,
        "styles": styles[1:],
        "spId": vocab.index("<sp>"),
        "f0Mu": f0_mu,
        "f0Sd": f0_sd,
        "parameters": n_params,
        "binBytes": len(out),
    }, open(meta_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print(f"Packed v7.6 Zero-Click H+N ({len(entries)} tensors, {n_params:,} params) -> {bin_path}: {len(out):,} B ({len(out)/1024:.1f} KB)")


if __name__ == "__main__":
    pack_v76("liltts-nano/v76_full_tts.pt", "liltts-nano/wasm_engine")
