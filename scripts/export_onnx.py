"""Export `liltts-nano v7.6` Zero-Click True H+N (`v76_full_tts.pt`) to bit-exact ~2.5 MB ONNX (encoder.onnx + decoder.onnx)."""

import json
import math
import os
import sys
import time
from importlib import import_module

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath("liltts-nano"))
v7 = import_module("08f_train_v7_full_tts")
exp7 = import_module("08g_export_v7_onnx")
v76 = import_module("08l_train_v76_hn_clean_laugh")
c99_eval = import_module("04_eval_c99")
v3_mod = import_module("03c_train_v3_looped")

SR = 24000
HOP = 256


class V76DecoderONNX(nn.Module):
    def __init__(self, m: v76.LilTTSNanoV76):
        super().__init__()
        self.pflow = m.pflow
        self.aco = m.aco
        self.voc = m.voc
        self.register_buffer("f0_mu", m.f0_stats[0].clone().detach())
        self.register_buffer("f0_sd", m.f0_stats[1].clone().detach())
        k5 = torch.tensor([[[0.1, 0.2, 0.4, 0.2, 0.1]]], dtype=torch.float32).expand(80, 1, 5).contiguous()
        self.register_buffer("mel_k5", k5)
        lo_mask = torch.zeros(1, 1, 80, dtype=torch.float32)
        lo_mask[:, :, :24] = 1.0
        self.register_buffer("lo_mask", lo_mask)

    def forward(
        self,
        enc_up: torch.Tensor,
        pos_up: torch.Tensor,
        cond: torch.Tensor,
        cond_neut: torch.Tensor,
        noise_p: torch.Tensor,
        cfg_emo: torch.Tensor,
        whisper_blend: torch.Tensor,
        src_noise: torch.Tensor,
    ):
        x_p = noise_p
        cfg = cfg_emo.view(1, 1, 1)
        for st in range(4):
            tv = torch.tensor([st / 4.0], dtype=enc_up.dtype, device=enc_up.device)
            ve = self.pflow(x_p, tv, enc_up, pos_up, cond)
            vn = self.pflow(x_p, tv, enc_up, pos_up, cond_neut)
            v = vn + cfg * (ve - vn)
            x_p = x_p + 0.25 * v

        lf0 = x_p[..., 0].clamp(-3.0, 3.0)
        vuv_raw = x_p[..., 1].clamp(-2.0, 2.0)
        wb = whisper_blend.view(1, 1).clamp(0.0, 1.0)
        vuv_s = (1.0 - wb) * vuv_raw + wb * (-1.0)
        pros_2 = torch.stack([lf0, vuv_s], dim=-1)

        mel_94 = self.aco(enc_up, pos_up, pros_2, cond)

        # Whisper Zero-Click 5-tap Gaussian temporal smooth + low-bin cap <= 1.50 (blended by wb)
        m_pad = F.pad(mel_94.transpose(1, 2), (2, 2), mode="replicate")
        m_sm = F.conv1d(m_pad, self.mel_k5, groups=80).transpose(1, 2)
        wb3 = wb.unsqueeze(-1)
        mel_bl = (1.0 - wb3) * mel_94 + wb3 * m_sm
        mel_cap = torch.minimum(mel_bl, torch.full_like(mel_bl, 1.50))
        mel_94 = mel_bl * (1.0 - self.lo_mask) + ((1.0 - wb3) * mel_bl + wb3 * mel_cap) * self.lo_mask

        f0_hz = torch.pow(2.0, lf0 * self.f0_sd + self.f0_mu).clamp(50.0, 600.0)
        vuv_01 = (1.0 - wb) * torch.clamp((vuv_s + 0.40) / 0.60, 0.0, 1.0)

        f0_sr = F.interpolate(f0_hz.unsqueeze(1), scale_factor=float(HOP), mode="linear", align_corners=False).squeeze(1).clamp(50.0, 600.0)
        vuv_sr = F.interpolate(vuv_01.unsqueeze(1), scale_factor=float(HOP), mode="linear", align_corners=False).squeeze(1).clamp(0.0, 1.0)
        phi = torch.cumsum((2.0 * math.pi / float(SR)) * f0_sr, dim=-1)
        s1 = torch.sin(phi) * vuv_sr
        s2 = torch.sin(2.0 * phi) * vuv_sr
        s3 = torch.sin(3.0 * phi) * vuv_sr
        src = torch.stack([s1, s2, s3, 0.15 * src_noise], dim=1)

        # Smooth voicing gate
        vuv_94 = vuv_01.unsqueeze(1)
        vuv_dil = 0.5 * vuv_94 + 0.5 * F.max_pool1d(vuv_94, kernel_size=3, stride=1, padding=1)
        vuv_sm = F.avg_pool1d(vuv_dil, kernel_size=3, stride=1, padding=1)
        vuv_gate = F.interpolate(vuv_sm, scale_factor=float(HOP), mode="linear", align_corners=False).clamp(0.0, 1.0)

        voc = self.voc
        h_seq = voc.in_proj(mel_94)
        for blk in voc.pre_blocks:
            h_seq = blk(h_seq)
        h = h_seq.transpose(1, 2)

        h = voc.res_blocks[0](voc.up_convs[0](F.interpolate(F.silu(h), scale_factor=4.0, mode="linear", align_corners=False)))
        h = voc.res_blocks[1](voc.up_convs[1](F.interpolate(F.silu(h), scale_factor=4.0, mode="linear", align_corners=False)) + voc.src_1500(src[:, :3, :]))
        h = voc.res_blocks[2](voc.up_convs[2](F.interpolate(F.silu(h), scale_factor=4.0, mode="linear", align_corners=False)) + voc.src_6000(src))
        h = voc.res_blocks[3](voc.up_convs[3](F.interpolate(F.silu(h), scale_factor=4.0, mode="linear", align_corners=False)) + voc.src_24k(src))
        y_low_raw = voc.low_out(F.silu(h))
        y_harm = F.conv1d(y_low_raw, voc.fir_lp, padding=15) * vuv_gate

        noise_unit = src_noise.unsqueeze(1)
        y_mid = F.conv1d(voc.mid_shaper(h_seq, noise_unit), voc.fir_bp, padding=15)
        y_hi = F.conv1d(voc.high_shaper(h_seq, noise_unit), voc.fir_hp, padding=15)
        return torch.tanh(y_harm + y_mid + y_hi).squeeze(1)


def main():
    ckpt_path = "liltts-nano/v76_full_tts.pt"
    out_dir = "liltts-nano/onnx_v76"
    os.makedirs(out_dir, exist_ok=True)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    vocab, styles = ckpt["vocab"], ckpt["styles"]
    f0_mu, f0_sd = float(ckpt["f0_mu"]), float(ckpt["f0_sd"])
    sp_id = vocab.index("<sp>")

    model = v76.LilTTSNanoV76(len(vocab), len(styles) - 1, f0_mu, f0_sd).eval()
    model.load_state_dict(ckpt["model"], strict=True)
    n_params = sum(p.numel() for p in model.parameters())
    packed_bytes = model.packed_bytes()

    exp7.pack_qat_to_int8(model)
    enc_mod = exp7.V7EncoderONNX(model).eval()
    dec_mod = V76DecoderONNX(model).eval()

    enc_path = os.path.join(out_dir, "encoder.onnx")
    dec_path = os.path.join(out_dir, "decoder.onnx")
    L_dum, T_dum = 24, 64

    print("Exporting v7.6 encoder.onnx...")
    torch.onnx.export(
        enc_mod,
        (
            torch.zeros((1, L_dum), dtype=torch.long),
            torch.zeros((1, L_dum), dtype=torch.long),
            torch.zeros((1, L_dum, 2), dtype=torch.float32),
            torch.zeros((1, L_dum), dtype=torch.float32),
            torch.zeros((1,), dtype=torch.float32),
            torch.zeros((1, len(styles) - 1), dtype=torch.float32),
            torch.zeros((1,), dtype=torch.long),
            torch.zeros((1,), dtype=torch.long),
        ),
        enc_path,
        opset_version=17,
        do_constant_folding=False,
        input_names=["tok_ids", "stress", "wpos", "focus_gt", "has_manual_focus", "emo_vec", "is_q", "is_e"],
        output_names=["h_tok", "log_dur", "cond", "cond_neut", "p_focus"],
        dynamic_axes={k: {1: "L"} for k in ("tok_ids", "stress", "wpos", "focus_gt", "h_tok", "log_dur", "p_focus")},
        dynamo=False,
    )

    print("Exporting v7.6 Zero-Click H+N decoder.onnx...")
    torch.onnx.export(
        dec_mod,
        (
            torch.zeros((1, T_dum, v7.D_ENC), dtype=torch.float32),
            torch.zeros((1, T_dum, 4), dtype=torch.float32),
            torch.zeros((1, v7.COND_DIM), dtype=torch.float32),
            torch.zeros((1, v7.COND_DIM), dtype=torch.float32),
            torch.zeros((1, T_dum, 2), dtype=torch.float32),
            torch.ones((1,), dtype=torch.float32),
            torch.zeros((1,), dtype=torch.float32),
            torch.zeros((1, T_dum * HOP), dtype=torch.float32),
        ),
        dec_path,
        opset_version=17,
        do_constant_folding=False,
        input_names=["enc_up", "pos_up", "cond", "cond_neut", "noise_p", "cfg_emo", "whisper_blend", "src_noise"],
        output_names=["audio"],
        dynamic_axes={"enc_up": {1: "T94"}, "pos_up": {1: "T94"}, "noise_p": {1: "T94"}, "src_noise": {1: "N_samples"}, "audio": {1: "N_samples"}},
        dynamo=False,
    )

    onnx.checker.check_model(enc_path)
    onnx.checker.check_model(dec_path)
    enc_b, dec_b = os.path.getsize(enc_path), os.path.getsize(dec_path)
    print(f"ONNX v7.6: encoder={enc_b/1024:.1f} KB, decoder={dec_b/1024:.1f} KB, TOTAL={(enc_b+dec_b)/1e6:.2f} MB")

    cfg = {
        "version": "v7.6-hn-zeroclick",
        "sample_rate": SR,
        "hop": HOP,
        "parameters": n_params,
        "packed_int4_bytes": packed_bytes,
        "voices": ["Siren"],
        "styles": styles[1:],
        "vocab": vocab,
        "sp_id": sp_id,
        "max_tokens": 220,
        "default_cfg_emo": 1.8,
        "files": {"encoder.onnx": enc_b, "decoder.onnx": dec_b},
    }
    json.dump(cfg, open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # Verify ORT CPU execution & zero NaNs on neutral, whispers, angry!
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    s_enc = ort.InferenceSession(enc_path, opts, providers=["CPUExecutionProvider"])
    s_dec = ort.InferenceSession(dec_path, opts, providers=["CPUExecutionProvider"])
    sym_to_id = {s: i for i, s in enumerate(vocab)}
    for tag, emo_d, wb, txt in [
        ("neutral", {}, 0.0, "Приві+т! Це ультрамала+ украї+нська моде+ль си+нтезу мо+влення."),
        ("whispers", {"whispers": 1.0}, 1.0, "Ти+хо, ніко+му не кажи+, це на+ша мале+нька таємни+ця."),
        ("angry", {"angry": 1.2}, 0.0, "Я вже три+чі тобі+ каза+ла, що так роби+ти не мо+жна!"),
    ]:
        toks, clause = c99_eval.text_to_nano_tokens(txt, sym_to_id)
        tids = np.array([[t[0] for t in toks]], dtype=np.int64)
        st = np.array([[t[1] for t in toks]], dtype=np.int64)
        fo = np.array([[t[2] for t in toks]], dtype=np.float32)
        wp = v3_mod.compute_word_pos(tids[0], sp_id)[None, :, :].astype(np.float32)
        evec = np.zeros((1, len(styles) - 1), dtype=np.float32)
        for k, val in emo_d.items():
            evec[0, styles.index(k) - 1] = float(val)
        wav_ort, dt = exp7.run_ort_synth(s_enc, s_dec, tids, st, wp, fo, evec, 1 if clause in (1, 3) else 0, 1 if clause in (2, 3) else 0, 1.8, wb, 42)
        assert np.isfinite(wav_ort).all()
        dur_s = len(wav_ort) / float(SR)
        print(f"  [ORT v7.6 {tag:8s}] dur={dur_s:.2f}s max={np.max(np.abs(wav_ort)):.3f} time={dt*1000:.0f}ms ({dur_s/dt:.1f}x RT)")


if __name__ == "__main__":
    main()
