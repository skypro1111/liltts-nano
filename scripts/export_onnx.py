"""Export `liltts-nano v7.4 Dual-Band` (`liltts-nano.pt`) to compact int8-packed ONNX (`encoder.onnx` + `decoder.onnx`)."""

import argparse
import json
import math
import os
import sys

import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from liltts_nano.model import (
    COND_DIM, D_ENC, HOP, SR,
    Int4Conv1d, Int4Embedding, Int4GroupLinear, Int4Linear, Int8Linear,
    LilTTSNanoV74, relu2, simple_norm,
)


class PackedInt8Linear(nn.Module):
    def __init__(self, w_q, s, bias):
        super().__init__()
        self.register_buffer("w_q", w_q.to(torch.int8).contiguous())
        self.register_buffer("scale", s.to(torch.float32).contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(torch.float32).contiguous())
        else:
            self.bias = None

    def forward(self, x):
        return F.linear(x, self.w_q.float() * self.scale, self.bias)


class PackedInt8Embedding(nn.Module):
    def __init__(self, w_q, s):
        super().__init__()
        self.register_buffer("w_q", w_q.to(torch.int8).contiguous())
        self.register_buffer("scale", s.to(torch.float32).contiguous())

    def forward(self, idx):
        return F.embedding(idx, self.w_q.float() * self.scale)


class PackedInt8GroupLinear(nn.Module):
    def __init__(self, w_q, s, bias, groups):
        super().__init__()
        self.groups = groups
        self.register_buffer("w_q", w_q.to(torch.int8).contiguous())
        self.register_buffer("scale", s.to(torch.float32).contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(torch.float32).contiguous())
        else:
            self.bias = None

    def forward(self, x):
        return F.conv1d(x.transpose(1, 2), self.w_q.float() * self.scale, self.bias, groups=self.groups).transpose(1, 2)


class PackedInt8Conv1d(nn.Module):
    def __init__(self, w_q, s, bias, padding, dilation, groups):
        super().__init__()
        self.padding, self.dilation, self.groups = padding, dilation, groups
        self.register_buffer("w_q", w_q.to(torch.int8).contiguous())
        self.register_buffer("scale", s.to(torch.float32).contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(torch.float32).contiguous())
        else:
            self.bias = None

    def forward(self, x):
        return F.conv1d(x, self.w_q.float() * self.scale, self.bias, padding=self.padding, dilation=self.dilation, groups=self.groups)


def pack_qat(module: nn.Module):
    for name, child in list(module.named_children()):
        if isinstance(child, (Int4Linear, Int8Linear)):
            w_q, s = child.quant_weight()
            setattr(module, name, PackedInt8Linear(w_q.detach(), s.detach(), child.bias))
        elif isinstance(child, Int4Embedding):
            w_q, s = child.quant_weight()
            setattr(module, name, PackedInt8Embedding(w_q.detach(), s.detach()))
        elif isinstance(child, Int4GroupLinear):
            w_q, s = child.quant_weight()
            setattr(module, name, PackedInt8GroupLinear(w_q.detach().unsqueeze(-1), s.detach().unsqueeze(-1), child.bias, child.groups))
        elif isinstance(child, Int4Conv1d):
            w_q, s = child.quant_weight()
            setattr(module, name, PackedInt8Conv1d(w_q.detach(), s.detach(), child.bias, child.padding, child.dilation, child.groups))
        else:
            pack_qat(child)
    return module


class EncoderONNX(nn.Module):
    def __init__(self, m: LilTTSNanoV74):
        super().__init__()
        self.emo_proj, self.q_emb, self.e_emb = m.emo_proj, m.q_emb, m.e_emb
        self.tok_emb, self.stress_emb, self.wpos_proj = m.tok_emb, m.stress_emb, m.wpos_proj
        self.enc_blocks = m.enc_blocks
        self.auto_focus_head, self.focus_reg_emb = m.auto_focus_head, m.focus_reg_emb
        self.dur_dw, self.dur_fc1, self.dur_film, self.dur_fc2 = m.dur_dw, m.dur_fc1, m.dur_film, m.dur_fc2

    def forward(self, tok_ids, stress, wpos, focus_gt, has_manual_focus, emo_vec, is_q, is_e):
        cond = self.emo_proj(emo_vec) + self.q_emb(is_q) + self.e_emb(is_e)
        cond_neut = self.emo_proj(torch.zeros_like(emo_vec)) + self.q_emb(is_q) + self.e_emb(is_e)
        x = self.tok_emb(tok_ids) + self.stress_emb(stress) + self.wpos_proj(wpos)
        for blk in self.enc_blocks:
            x = blk(x, cond, pad_mask=None)
        p_focus = torch.sigmoid(self.auto_focus_head(simple_norm(x)).squeeze(-1))
        hmf = has_manual_focus.view(1, 1)
        f_eff = hmf * focus_gt + (1.0 - hmf) * p_focus
        cf = torch.cumsum(f_eff, dim=1).clamp(0.0, 1.0)
        post_w = (cf - f_eff).clamp(0.0, 1.0)
        h_foc = x + f_eff.unsqueeze(-1) * self.focus_reg_emb.weight[1] + post_w.unsqueeze(-1) * self.focus_reg_emb.weight[2]
        dh = self.dur_dw(h_foc.transpose(1, 2)).transpose(1, 2)
        df = self.dur_film(cond).unsqueeze(1)
        dh = relu2(self.dur_fc1(simple_norm(dh)) * (1.0 + df[..., :64]) + df[..., 64:])
        log_dur = self.dur_fc2(dh).squeeze(-1)
        return h_foc, log_dur, cond, cond_neut, p_focus


class DecoderONNX(nn.Module):
    def __init__(self, m: LilTTSNanoV74):
        super().__init__()
        self.pflow, self.aco, self.voc = m.pflow, m.aco, m.voc
        self.register_buffer("f0_mu", m.f0_stats[0].clone().detach())
        self.register_buffer("f0_sd", m.f0_stats[1].clone().detach())

    def forward(self, enc_up, pos_up, cond, cond_neut, noise_p, cfg_emo, whisper_blend, src_noise):
        x_p = noise_p
        cfg = cfg_emo.view(1, 1, 1)
        for st in range(4):
            tv = torch.tensor([st / 4.0], dtype=enc_up.dtype, device=enc_up.device)
            ve = self.pflow(x_p, tv, enc_up, pos_up, cond)
            vn = self.pflow(x_p, tv, enc_up, pos_up, cond_neut)
            x_p = x_p + 0.25 * (vn + cfg * (ve - vn))

        lf0 = x_p[..., 0].clamp(-3.0, 3.0)
        wb = whisper_blend.view(1, 1)
        vuv_s = (1.0 - wb) * x_p[..., 1].clamp(-2.0, 2.0) + wb * (-1.5)
        mel_94 = self.aco(enc_up, pos_up, torch.stack([lf0, vuv_s], dim=-1), cond)

        f0_hz = torch.pow(2.0, lf0 * self.f0_sd + self.f0_mu).clamp(50.0, 600.0)
        vuv_01 = torch.clamp((vuv_s + 0.40) / 0.60, 0.0, 1.0)
        f0_sr = F.interpolate(f0_hz.unsqueeze(1), scale_factor=float(HOP), mode="linear", align_corners=False).squeeze(1).clamp(50.0, 600.0)
        vuv_sr = F.interpolate(vuv_01.unsqueeze(1), scale_factor=float(HOP), mode="linear", align_corners=False).squeeze(1).clamp(0.0, 1.0)
        phi = torch.cumsum((2.0 * math.pi / float(SR)) * f0_sr, dim=-1)
        src = torch.stack([torch.sin(phi) * vuv_sr, torch.sin(2.0 * phi) * vuv_sr, torch.sin(3.0 * phi) * vuv_sr, 0.15 * src_noise], dim=1)

        voc = self.voc
        h_seq = voc.in_proj(mel_94)
        for blk in voc.pre_blocks:
            h_seq = blk(h_seq)
        h = h_seq.transpose(1, 2)
        h = voc.res_blocks[0](voc.up_convs[0](F.interpolate(voc.up_acts[0](h), scale_factor=4, mode="nearest")))
        h = voc.res_blocks[1](voc.up_convs[1](F.interpolate(voc.up_acts[1](h), scale_factor=4, mode="nearest")) + voc.src_1500(src))
        h = voc.res_blocks[2](voc.up_convs[2](F.interpolate(voc.up_acts[2](h), scale_factor=4, mode="nearest")) + voc.src_6000(src))
        h = voc.res_blocks[3](voc.up_convs[3](F.interpolate(voc.up_acts[3](h), scale_factor=4, mode="nearest")) + voc.src_24k(src))
        y_low_raw = voc.low_out(F.silu(h))
        y_hi_raw = voc.high_shaper(h_seq, src_noise.unsqueeze(1))
        y_low = F.conv1d(y_low_raw, voc.fir_lp, padding=15)
        y_hi = F.conv1d(y_hi_raw, voc.fir_hp, padding=15)
        return torch.tanh(y_low + y_hi).squeeze(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    vocab, styles = ckpt["vocab"], ckpt["styles"]
    f0_mu, f0_sd = float(ckpt["f0_mu"]), float(ckpt["f0_sd"])
    m = LilTTSNanoV74(len(vocab), len(styles) - 1, f0_mu, f0_sd).eval()
    m.load_state_dict(ckpt["model"])
    n_params = sum(p.numel() for p in m.parameters())
    pack_qat(m)

    enc_p = os.path.join(args.out_dir, "encoder.onnx")
    dec_p = os.path.join(args.out_dir, "decoder.onnx")
    L_dum, T_dum = 24, 64

    torch.onnx.export(
        EncoderONNX(m).eval(),
        (
            torch.randint(0, len(vocab), (1, L_dum), dtype=torch.long),
            torch.zeros((1, L_dum), dtype=torch.long),
            torch.zeros((1, L_dum, 2), dtype=torch.float32),
            torch.zeros((1, L_dum), dtype=torch.float32),
            torch.zeros((1,), dtype=torch.float32),
            torch.zeros((1, len(styles) - 1), dtype=torch.float32),
            torch.zeros((1,), dtype=torch.long),
            torch.zeros((1,), dtype=torch.long),
        ),
        enc_p,
        opset_version=17,
        do_constant_folding=False,
        input_names=["tok_ids", "stress", "wpos", "focus_gt", "has_manual_focus", "emo_vec", "is_q", "is_e"],
        output_names=["h_tok", "log_dur", "cond", "cond_neut", "p_focus"],
        dynamic_axes={"tok_ids": {1: "L"}, "stress": {1: "L"}, "wpos": {1: "L"}, "focus_gt": {1: "L"}, "h_tok": {1: "L"}, "log_dur": {1: "L"}, "p_focus": {1: "L"}},
        dynamo=False,
    )
    torch.onnx.export(
        DecoderONNX(m).eval(),
        (
            torch.zeros((1, T_dum, D_ENC), dtype=torch.float32),
            torch.zeros((1, T_dum, 4), dtype=torch.float32),
            torch.zeros((1, COND_DIM), dtype=torch.float32),
            torch.zeros((1, COND_DIM), dtype=torch.float32),
            torch.zeros((1, T_dum, 2), dtype=torch.float32),
            torch.ones((1,), dtype=torch.float32),
            torch.zeros((1,), dtype=torch.float32),
            torch.zeros((1, T_dum * HOP), dtype=torch.float32),
        ),
        dec_p,
        opset_version=17,
        do_constant_folding=False,
        input_names=["enc_up", "pos_up", "cond", "cond_neut", "noise_p", "cfg_emo", "whisper_blend", "src_noise"],
        output_names=["audio"],
        dynamic_axes={"enc_up": {1: "T94"}, "pos_up": {1: "T94"}, "noise_p": {1: "T94"}, "src_noise": {1: "N_samples"}, "audio": {1: "N_samples"}},
        dynamo=False,
    )
    onnx.checker.check_model(enc_p)
    onnx.checker.check_model(dec_p)

    cfg = {
        "model_type": "liltts-nano",
        "architecture": "liltts-nano-v7.4-dualband",
        "sample_rate": SR,
        "hop": HOP,
        "parameters": n_params,
        "voices": ["Siren"],
        "styles": styles[1:],
        "vocab": vocab,
        "sp_id": vocab.index("<sp>"),
        "f0_mu": f0_mu,
        "f0_sd": f0_sd,
        "files": {"encoder.onnx": os.path.getsize(enc_p), "decoder.onnx": os.path.getsize(dec_p)},
    }
    json.dump(cfg, open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"Exported v7.4 ONNX: encoder={os.path.getsize(enc_p)/1024:.1f} KB, decoder={os.path.getsize(dec_p)/1024:.1f} KB, total={(os.path.getsize(enc_p)+os.path.getsize(dec_p))/1024:.1f} KB")


if __name__ == "__main__":
    main()
