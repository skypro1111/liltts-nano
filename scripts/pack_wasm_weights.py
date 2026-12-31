"""Pack `liltts-nano.pt` (v7.4 Dual-Band) into compact `v74_weights.bin` + `liltts_v74_slots.h` + `v74_meta.json`."""

import argparse, json, os, struct, sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from liltts_nano.model import (
    Int4Conv1d, Int4Embedding, Int4GroupLinear, Int4Linear, Int8Linear, LilTTSNanoV74
)

def to_macro(name: str) -> str:
    return "W_" + name.replace(".", "_").upper()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, default="liltts-nano.pt")
    ap.add_argument("--out-dir", type=str, default="c_wasm")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    vocab, styles = ckpt["vocab"], ckpt["styles"]
    f0_mu, f0_sd = float(ckpt["f0_mu"]), float(ckpt["f0_sd"])
    model = LilTTSNanoV74(len(vocab), len(styles) - 1, f0_mu, f0_sd).eval()
    model.load_state_dict(ckpt["model"])

    entries, packed_names = [], set()
    def add_f32(name, arr):
        a = np.ascontiguousarray(arr, dtype=np.float32)
        entries.append((name, 0, a.size, 0, 0, 0, a.tobytes()))
    def add_i4(name, w_q, scale):
        q = np.ascontiguousarray(w_q.detach().cpu().numpy(), dtype=np.int8)
        s = np.ascontiguousarray(scale.detach().cpu().view(-1).numpy(), dtype=np.float16)
        u = (q.reshape(-1).astype(np.int16) + 8).astype(np.uint8)
        if len(u) & 1:
            u = np.concatenate([u, np.array([8], dtype=np.uint8)])
        nib = ((u[0::2] & 0x0F) | ((u[1::2] & 0x0F) << 4)).tobytes()
        entries.append((name, 1, q.size, s.size, 0, 0, s.tobytes() + nib))
    def add_i8(name, w_q, scale):
        q = np.ascontiguousarray(w_q.detach().cpu().numpy(), dtype=np.int8)
        s = np.ascontiguousarray(scale.detach().cpu().view(-1).numpy(), dtype=np.float16)
        entries.append((name, 3, q.size, s.size, 0, 0, s.tobytes() + q.tobytes()))

    for mod_name, mod in model.named_modules():
        if isinstance(mod, (Int4Linear, Int4Embedding, Int4GroupLinear, Int4Conv1d)):
            w_q, s = mod.quant_weight()
            add_i4(f"{mod_name}.weight", w_q, s)
            packed_names.add(f"{mod_name}.weight")
            if getattr(mod, "bias", None) is not None:
                add_f32(f"{mod_name}.bias", mod.bias.detach().cpu().numpy())
                packed_names.add(f"{mod_name}.bias")
        elif isinstance(mod, Int8Linear):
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
            s = (t.view(t.shape[0], -1).abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-6)
            w_q = torch.round(torch.clamp(t / s.view([t.shape[0]] + [1] * (t.ndim - 1)), -127.0, 127.0))
            add_i8(pname, w_q, s)
        else:
            add_f32(pname, arr)

    add_f32("voc.fir_lp", model.voc.fir_lp.detach().cpu().view(-1).numpy())
    add_f32("voc.fir_hp", model.voc.fir_hp.detach().cpu().view(-1).numpy())

    out = bytearray(b"LV74" + struct.pack("<I", len(entries)))
    for _, kind, numel, s_len, dim1, dim2, payload in entries:
        out.extend(struct.pack("<BIIIIII", kind, numel, s_len, dim1, dim2, len(payload), 0))
        out.extend(payload)

    bin_p = os.path.join(args.out_dir, "v74_weights.bin")
    open(bin_p, "wb").write(out)

    name_to_id = {e[0]: idx for idx, e in enumerate(entries)}
    lines = ["#pragma once", f"#define NUM_WEIGHTS {len(entries)}", ""]
    for idx, (name, kind, numel, *_r) in enumerate(entries):
        lines.append(f"#define {to_macro(name)} {idx} /* numel={numel} kind={kind} */")
    lines += [
        "",
        "typedef struct { int cfilm, qkv, att_o, att_g, dw_w, dw_b, up_w, up_b, dn_w, ffn_g; } RoPESlots;",
        "static const RoPESlots ENC_SLOTS[4] = {",
    ] + [
        "  {" + ", ".join(str(name_to_id[f"enc_blocks.{i}.{k}"]) for k in ("cfilm.weight","qkv.weight","att_o.weight","att_g","dw.weight","dw.bias","up.weight","up.bias","dn.weight","ffn_g")) + "},"
        for i in range(4)
    ] + [
        "};",
        "typedef struct { int cfilm, dw_w, dw_b, pw1_w, pw1_b, pw2_w, gamma; } FiLMShuffleSlots;",
        "static const FiLMShuffleSlots PFLOW_SLOTS[3] = {",
    ] + [
        "  {" + ", ".join(str(name_to_id[f"pflow.blocks.{i}.{k}"]) for k in ("cfilm.weight","dw.weight","dw.bias","pw1.weight","pw1.bias","pw2.weight","gamma")) + "},"
        for i in range(3)
    ] + [
        "};",
        "static const FiLMShuffleSlots ACO_SLOTS[6] = {",
    ] + [
        "  {" + ", ".join(str(name_to_id[f"aco.blocks.{i}.{k}"]) for k in ("cfilm.weight","dw.weight","dw.bias","pw1.weight","pw1.bias","pw2.weight","gamma")) + "},"
        for i in range(6)
    ] + [
        "};",
        "typedef struct { int dw_w, dw_b, pw1_w, pw1_b, pw2_w, gamma; } ShuffleSlots;",
        "static const ShuffleSlots VOC_PRE_SLOTS[2] = {",
    ] + [
        "  {" + ", ".join(str(name_to_id[f"voc.pre_blocks.{i}.{k}"]) for k in ("dw.weight","dw.bias","pw1.weight","pw1.bias","pw2.weight","gamma")) + "},"
        for i in range(2)
    ] + [
        "};",
        "typedef struct { int a0, dw0_w, dw0_b, pw0_w, pw0_b, a1, dw1_w, dw1_b, pw1_w, pw1_b, gammas; } ResSlots;",
        "static const ResSlots VOC_RES_SLOTS[4][2] = {",
    ]
    for s in range(4):
        row = []
        for r in range(2):
            p = f"voc.res_blocks.{s}.{r}"
            a0 = name_to_id[f"{p}.acts.0.alpha"] if s < 2 else -1
            a1 = name_to_id[f"{p}.acts.1.alpha"] if s < 2 else -1
            vals = [a0, name_to_id[f"{p}.dws.0.weight"], name_to_id[f"{p}.dws.0.bias"], name_to_id[f"{p}.pws.0.weight"], name_to_id[f"{p}.pws.0.bias"],
                    a1, name_to_id[f"{p}.dws.1.weight"], name_to_id[f"{p}.dws.1.bias"], name_to_id[f"{p}.pws.1.weight"], name_to_id[f"{p}.pws.1.bias"], name_to_id[f"{p}.gammas"]]
            row.append("{" + ",".join(map(str, vals)) + "}")
        lines.append("  {" + ", ".join(row) + "},")
    lines += [
        "};",
        "static const int VOC_UP_ACT[4] = {" + ", ".join(str(name_to_id[f"voc.up_acts.{i}.alpha"] if i < 2 else -1) for i in range(4)) + "};",
        "static const int VOC_UP_W[4]   = {" + ", ".join(str(name_to_id[f"voc.up_convs.{i}.weight"]) for i in range(4)) + "};",
        "static const int VOC_UP_B[4]   = {" + ", ".join(str(name_to_id[f"voc.up_convs.{i}.bias"]) for i in range(4)) + "};",
    ]
    open(os.path.join(args.out_dir, "liltts_v74_slots.h"), "w").write("\n".join(lines) + "\n")
    json.dump({
        "version": "v7.4-dualband", "vocab": vocab, "styles": styles[1:], "spId": vocab.index("<sp>"),
        "f0Mu": f0_mu, "f0Sd": f0_sd, "parameters": sum(p.numel() for p in model.parameters()), "binBytes": len(out),
    }, open(os.path.join(args.out_dir, "v74_meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"Packed {len(entries)} tensors -> {bin_p} ({len(out)/1024:.1f} KB)")

if __name__ == "__main__":
    main()
