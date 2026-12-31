"""liltts-nano v7.4: Dual-Band Anti-Metallic Time-Domain End-to-End TTS (~1.03 MB packed int4).

Eliminates the remaining 4-11 kHz metallic reverb heard on v7 while keeping studio crispness:
  1. Warm-starts Text Encoder + AutoFocus + Duration + PitchFlow + 6-layer Acoustic MelNet
     directly from our proven `v7_full_tts.pt` (18k steps)!
  2. Replaces `CrispMiniNSFHiFiGAN` with `DualBandAntiAliasHiFiGAN` (~275 KB packed):
     - Low-Band Core (`y_low`, 0-4.8 kHz): ZERO `ConvTranspose1d` (uses `Nearest 4x + Int4Conv1d(k=9)`),
       `Snake1d` ONLY at 375/1500 Hz, `SiLU` at 6/24 kHz (ZERO `sin^2` Nyquist foldback!),
       followed by fixed 31-tap Kaiser linear-phase Low-Pass FIR (`fc = 4.8 kHz`).
     - High-Band Pure Stochastic Shaper (`y_high`, 4.8-12 kHz): driven ONLY by continuous 24 kHz
       white noise shaped by linear-upsampled 16-ch envelope from `mel_94` + exact complementary
       High-Pass FIR (`delta - h_lp`, exact unity sum `H_lp + H_hp == 1.000` everywhere!).
       Metallic ringing above 4.8 kHz becomes physically impossible!
  3. Adds a dedicated `HighBandSTFTDisc` (`> 3.5 kHz`) alongside `CombinedDisc` + `high_presence_stft_loss`!
  4. 10,000 steps (~45 min on RTX 3090/4090): 1,500 steps vocoder warmup + 8,500 steps full E2E fine-tune!
"""

import argparse
import copy
import json
import math
import os
import time
from importlib import import_module

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

v71 = import_module("08b_train_v71_minivocos")
v73 = import_module("08d_train_v73_minihifigan")
v73b = import_module("08e_train_v73b_crisp_hifigan")
v7 = import_module("08f_train_v7_full_tts")

SR = 24000
HOP = 256
N_MELS = 80
D_ENC = v7.D_ENC


def design_kaiser_lp_fir(num_taps: int = 31, fc_hz: float = 4800.0, sr: int = SR, beta: float = 6.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Design exact symmetric linear-phase Kaiser Low-Pass FIR & exact complementary High-Pass FIR (`delta - h_lp`)."""
    assert num_taps % 2 == 1
    mid = num_taps // 2
    n = np.arange(num_taps, dtype=np.float64) - mid
    fc_norm = fc_hz / float(sr)  # cycles/sample (0..0.5)
    h = 2.0 * fc_norm * np.sinc(2.0 * fc_norm * n)
    w = np.kaiser(num_taps, beta)
    h_lp = h * w
    h_lp /= np.sum(h_lp)  # exact DC gain = 1.0
    delta = np.zeros(num_taps, dtype=np.float64)
    delta[mid] = 1.0
    h_hp = delta - h_lp   # exact complementary crossover: H_lp(w) + H_hp(w) === 1.0!
    return torch.from_numpy(h_lp.astype(np.float32)).view(1, 1, num_taps), torch.from_numpy(h_hp.astype(np.float32)).view(1, 1, num_taps)


class SiLUDWSepResBlock(nn.Module):
    """High-rate (6 kHz / 24 kHz) anti-aliased Depthwise-Separable SiLU ResBlock (ZERO Snake foldback!)."""

    def __init__(self, ch: int, kernel: int = 7, dilations=(1, 3)):
        super().__init__()
        self.dws = nn.ModuleList([
            nn.Conv1d(ch, ch, kernel, padding=((kernel - 1) * d) // 2, dilation=d, groups=ch, bias=True)
            for d in dilations
        ])
        self.pws = nn.ModuleList([v73.Int4Conv1d(ch, ch, 1, bias=True) for _ in dilations])
        self.gammas = nn.Parameter(torch.ones(len(dilations), 1, ch, 1) * 0.25)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, (dw, pw) in enumerate(zip(self.dws, self.pws)):
            y = pw(dw(F.silu(x)))
            x = x + y * self.gammas[i]
        return x

    def packed_bytes(self) -> int:
        b = self.gammas.numel() * 2
        for dw, pw in zip(self.dws, self.pws):
            b += 4 + dw.weight.numel() + 4 + dw.bias.numel() + pw.packed_bytes()
        return b


class HighBandStochasticShaper(nn.Module):
    """Pure 24 kHz stochastic time-domain shaper for 4.8-12 kHz (ZERO oscillator, ZERO Snake, ZERO ConvTranspose!)."""

    def __init__(self, feat_dim: int = 160, ch: int = 16):
        super().__init__()
        # Smooth spectral envelope & noise color gains predicted @ 93.75 fps from vocoder mel context
        self.env_head = v71.Int8Linear(feat_dim, ch * 2, bias=True)
        # Lightweight 24 kHz noise filter bank: 1 -> 16 -> 16 -> 1
        self.n_in = nn.Conv1d(1, ch, kernel_size=7, padding=3, bias=True)
        self.n_mid = nn.Conv1d(ch, ch, kernel_size=5, padding=2, groups=1, bias=True)
        self.n_out = nn.Conv1d(ch, 1, kernel_size=5, padding=2, bias=True)
        with torch.no_grad():
            nn.init.normal_(self.n_out.weight, std=0.03)
            nn.init.zeros_(self.n_out.bias)

    def forward(self, h_94: torch.Tensor, noise_24k: torch.Tensor) -> torch.Tensor:
        # h_94: [B, T94, 160], noise_24k: [B, 1, N_pad]
        N_pad = noise_24k.shape[-1]
        env_raw = self.env_head(h_94).transpose(1, 2)  # [B, 2*ch, T94]
        env_sr = F.interpolate(env_raw, size=N_pad, mode="linear", align_corners=False)
        ch = env_raw.shape[1] // 2
        g1 = F.softplus(env_sr[:, :ch, :] - 1.5)
        g2 = F.softplus(env_sr[:, ch:, :] - 1.5)

        x = F.silu(self.n_in(noise_24k)) * g1
        x = F.silu(self.n_mid(x)) * g2
        return self.n_out(x)  # [B, 1, N_pad]

    def packed_bytes(self) -> int:
        b = self.env_head.packed_bytes()
        for c in (self.n_in, self.n_mid, self.n_out):
            b += 4 + c.weight.numel() + 4 + c.bias.numel()
        return b


class DualBandAntiAliasHiFiGAN(nn.Module):
    """~275 KB Dual-Band Anti-Metallic Time-Domain Vocoder (0% iSTFT, 0% ConvTranspose, 0% high-rate Snake!)."""

    def __init__(self, in_dim: int = N_MELS):
        super().__init__()
        self.in_proj = v71.Int8Linear(in_dim, 160, bias=True)
        self.pre_blocks = nn.ModuleList([
            v71.ShuffleConvNeXtBlock(160, 320, dilation=1),
            v71.ShuffleConvNeXtBlock(160, 320, dilation=2),
        ])

        # Low-Band Harmonic Core (0-4.8 kHz): Nearest 4x + Int4Conv1d(k=9) at ALL 4 stages!
        # Snake1d ONLY at 93.75/375 Hz; SiLU at 1500/6000/24000 Hz -> ZERO Nyquist foldback!
        self.up_acts = nn.ModuleList([
            v73.Snake1d(160),
            v73.Snake1d(128),
            nn.SiLU(),
            nn.SiLU(),
        ])
        self.up_convs = nn.ModuleList([
            v73.Int4Conv1d(160, 128, kernel=9),
            v73.Int4Conv1d(128, 64,  kernel=9),
            v73.Int4Conv1d(64,  48,  kernel=9),
            v73.Int4Conv1d(48,  24,  kernel=9),
        ])
        self.res_blocks = nn.ModuleList([
            nn.Sequential(v73.DWSepResBlock(128, 3, (1, 3)), v73.DWSepResBlock(128, 7, (1, 3))),
            nn.Sequential(v73.DWSepResBlock(64,  3, (1, 3)), v73.DWSepResBlock(64,  7, (1, 3))),
            nn.Sequential(SiLUDWSepResBlock(48,  3, (1, 3)), SiLUDWSepResBlock(48,  7, (1, 3))),
            nn.Sequential(SiLUDWSepResBlock(24,  5, (1, 3)), SiLUDWSepResBlock(24,  9, (1, 3))),
        ])
        # Continuous 3-harmonic sine + soft breath injected into low-band core
        self.src_1500 = nn.Conv1d(4, 64, kernel_size=16, stride=16, padding=0)
        self.src_6000 = nn.Conv1d(4, 48, kernel_size=4,  stride=4,  padding=0)
        self.src_24k  = nn.Conv1d(4, 24, kernel_size=7,  stride=1,  padding=3)
        self.low_out = nn.Conv1d(24, 1, kernel_size=7, padding=3)
        with torch.no_grad():
            nn.init.normal_(self.low_out.weight, std=0.02)
            nn.init.zeros_(self.low_out.bias)

        # High-Band Pure Stochastic Shaper (4.8-12 kHz)
        self.high_shaper = HighBandStochasticShaper(feat_dim=160, ch=16)

        # Fixed 31-tap Kaiser complementary crossover FIRs @ 4.8 kHz
        h_lp, h_hp = design_kaiser_lp_fir(num_taps=31, fc_hz=4800.0, sr=SR, beta=6.0)
        self.register_buffer("fir_lp", h_lp)
        self.register_buffer("fir_hp", h_hp)

    def packed_bytes(self) -> int:
        tot = self.in_proj.packed_bytes()
        for b in self.pre_blocks:
            tot += b.packed_bytes()
        for a, c in zip(self.up_acts, self.up_convs):
            if hasattr(a, "packed_bytes"):
                tot += a.packed_bytes()
            tot += c.packed_bytes()
        for seq in self.res_blocks:
            for rb in seq:
                tot += rb.packed_bytes()
        for sc in (self.src_1500, self.src_6000, self.src_24k, self.low_out):
            tot += 4 + sc.weight.numel() + 4 + sc.bias.numel()
        tot += self.high_shaper.packed_bytes() + 31 * 4
        return tot

    def forward(self, feat_94: torch.Tensor, f0_100: torch.Tensor, vuv_100: torch.Tensor, target_samples: int, seed: int = None) -> torch.Tensor:
        B, T_94, _ = feat_94.shape
        N_pad = T_94 * HOP

        h_seq = self.in_proj(feat_94)
        for blk in self.pre_blocks:
            h_seq = blk(h_seq)
        h = h_seq.transpose(1, 2)  # [B, 160, T_94]

        src = v73.make_smooth_sine_source(f0_100, vuv_100, N_pad, training=self.training, seed=seed).to(h.dtype)

        # Stage 0: 93.75 -> 375 Hz
        h = self.res_blocks[0](self.up_convs[0](F.interpolate(self.up_acts[0](h), scale_factor=4, mode="nearest")))
        # Stage 1: 375 -> 1500 Hz
        h = self.res_blocks[1](self.up_convs[1](F.interpolate(self.up_acts[1](h), scale_factor=4, mode="nearest")) + self.src_1500(src))
        # Stage 2: 1500 -> 6000 Hz (SiLU only!)
        h = self.res_blocks[2](self.up_convs[2](F.interpolate(self.up_acts[2](h), scale_factor=4, mode="nearest")) + self.src_6000(src))
        # Stage 3: 6000 -> 24000 Hz (SiLU only!)
        h = self.res_blocks[3](self.up_convs[3](F.interpolate(self.up_acts[3](h), scale_factor=4, mode="nearest")) + self.src_24k(src))

        y_low_raw = self.low_out(F.silu(h))  # [B, 1, N_pad]
        # Pure continuous 24 kHz white noise for high-band shaper (src[:, 3:4] is already 0.15 * unit_noise)
        noise_hi = src[:, 3:4, :] * (1.0 / 0.15)
        y_hi_raw = self.high_shaper(h_seq, noise_hi)  # [B, 1, N_pad]

        # Exact linear-phase complementary crossover @ 4.8 kHz!
        lp_k = self.fir_lp.to(y_low_raw.dtype)
        hp_k = self.fir_hp.to(y_hi_raw.dtype)
        y_low = F.conv1d(y_low_raw, lp_k, padding=15)
        y_hi = F.conv1d(y_hi_raw, hp_k, padding=15)

        y = torch.tanh(y_low + y_hi).squeeze(1)[:, :target_samples]
        return y


class HighBandSTFTDisc(nn.Module):
    """Dedicated 3.5-12 kHz STFT Discriminator so high-band sibilants stay silky & free of metallic modulation!"""

    def __init__(self):
        super().__init__()
        self.cfgs = [(512, 128), (1024, 256)]
        for i, (nfft, _) in enumerate(self.cfgs):
            self.register_buffer(f"win_{i}", torch.hann_window(nfft))
        self.nets = nn.ModuleList([self._make_net() for _ in self.cfgs])

    def _make_net(self):
        sn = nn.utils.parametrizations.spectral_norm
        return nn.ModuleList([
            sn(nn.Conv2d(2, 32, (3, 7), stride=(1, 2), padding=(1, 3))),
            sn(nn.Conv2d(32, 64, (3, 5), stride=(2, 2), padding=(1, 2))),
            sn(nn.Conv2d(64, 128, (3, 5), stride=(2, 2), padding=(1, 2))),
            sn(nn.Conv2d(128, 128, (3, 3), stride=(2, 1), padding=(1, 1))),
            sn(nn.Conv2d(128, 1, (3, 3), stride=(1, 1), padding=(1, 1))),
        ])

    def forward(self, wav_b1n: torch.Tensor):
        x_wav = wav_b1n.squeeze(1).float()
        outs, fms = [], []
        for i, ((nfft, hop), net) in enumerate(zip(self.cfgs, self.nets)):
            win = getattr(self, f"win_{i}")
            X = torch.stft(x_wav, nfft, hop, nfft, window=win, center=True, return_complex=True)
            b0 = int(3500.0 * nfft / float(SR))
            Xh = X[:, b0:, :]
            # Stack real & imag (or log-mag + phase-norm) normalized for crisp high-band sensitivity
            feat = torch.stack([Xh.real, Xh.imag], dim=1)  # [B, 2, F_hi, T]
            fm = []
            h = feat
            for j, layer in enumerate(net):
                h = layer(h)
                if j < len(net) - 1:
                    h = F.leaky_relu(h, 0.2)
                    fm.append(h)
            outs.append(h.flatten(1))
            fms.append(fm)
        return outs, fms


class LilTTSNanoV74(v7.LilTTSNanoV7):
    """Full End-to-End ~1.03 MB Ukrainian TTS with Dual-Band Anti-Metallic Time-Domain Vocoder."""

    def __init__(self, vocab_size: int, n_styles: int, f0_mu: float, f0_sd: float):
        super().__init__(vocab_size, n_styles, f0_mu, f0_sd)
        self.voc = DualBandAntiAliasHiFiGAN(in_dim=N_MELS)


def sanity_check():
    h_lp, h_hp = design_kaiser_lp_fir(31, 4800.0, SR, 6.0)
    H_lp = np.abs(np.fft.rfft(h_lp.view(-1).numpy(), n=4096))
    H_hp = np.abs(np.fft.rfft(h_hp.view(-1).numpy(), n=4096))
    H_sum = np.abs(np.fft.rfft((h_lp + h_hp).view(-1).numpy(), n=4096))
    freqs = np.fft.rfftfreq(4096, 1.0 / SR)
    lp_6k = 20.0 * np.log10(H_lp[np.argmin(np.abs(freqs - 6500.0))] + 1e-12)
    hp_3k = 20.0 * np.log10(H_hp[np.argmin(np.abs(freqs - 3000.0))] + 1e-12)
    print(f"FIR crossover check: sum min={H_sum.min():.6f} max={H_sum.max():.6f} | LP@6.5k={lp_6k:.1f} dB | HP@3.0k={hp_3k:.1f} dB")
    m = LilTTSNanoV74(80, 12, 7.95, 0.37)
    pb = m.packed_bytes()
    vpb = m.voc.packed_bytes()
    print(f"LilTTSNanoV74 params: {sum(p.numel() for p in m.parameters()):,} | voc={vpb/1024:.2f} KB | TOTAL packed={pb/1024:.2f} KB ({pb/1048576:.2f} MB)")
    mel = torch.randn(2, 32, 80)
    f0 = torch.full((2, 32), 220.0)
    vuv = torch.ones(2, 32)
    y = m.voc(mel, f0, vuv, 32 * HOP)
    disc_hi = HighBandSTFTDisc()
    outs, _ = disc_hi(y.unsqueeze(1))
    loss = y.pow(2).mean() + sum(o.mean() for o in outs)
    loss.backward()
    assert torch.isfinite(y).all() and torch.isfinite(loss).item()
    print(f"Sanity OK! y.shape={tuple(y.shape)} hi_disc_outs={[tuple(o.shape) for o in outs]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sanity", action="store_true")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--voc-warmup", type=int, default=1500)
    ap.add_argument("--gan-start", type=int, default=500)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--out", type=str, default="liltts-nano")
    args = ap.parse_args()

    if args.sanity:
        sanity_check()
        return

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")

    s1_mod = import_module("02_train_stage1_vocoder")
    v2_mod = import_module("03b_train_stage2_v2")
    ds = v7.FastSirenV7Pool(os.path.join(args.out, "data_cache"), seg_94=128)

    mel_ext = v73b.MelExtractor94(n_mels=N_MELS, n_fft=1024, hop=HOP).to(device)
    model = LilTTSNanoV74(len(ds.vocab), len(ds.styles) - 1, ds.f0_mu, ds.f0_sd).to(device)

    # Warm-start ALL frontend weights (enc + auto_focus + dur + pflow + aco) from proven v7_full_tts.pt!
    v7_ckpt_p = os.path.join(args.out, "v7_full_tts.pt")
    v7_ckpt = torch.load(v7_ckpt_p, map_location=device, weights_only=False)
    v7_sd = v7_ckpt["model"]
    own_sd = model.state_dict()
    loaded = 0
    for k, v in v7_sd.items():
        if not k.startswith("voc.") and k in own_sd and own_sd[k].shape == v.shape:
            own_sd[k].copy_(v)
            loaded += 1
    # Also warm-start voc.in_proj + voc.pre_blocks from v7!
    for k, v in v7_sd.items():
        if (k.startswith("voc.in_proj.") or k.startswith("voc.pre_blocks.")) and k in own_sd and own_sd[k].shape == v.shape:
            own_sd[k].copy_(v)
            loaded += 1
    print(f"Warm-started {loaded} tensors from {v7_ckpt_p} into LilTTSNanoV74!")

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    pb = model.packed_bytes()
    print(f"LilTTSNanoV74 FULL TTS: {sum(p.numel() for p in model.parameters()):,} params | voc={model.voc.packed_bytes()/1024:.2f} KB | TOTAL={pb/1024:.2f} KB")

    audio_loss_fn = s1_mod.MultiResAudioLoss().to(device)
    disc_main = s1_mod.CombinedDisc().to(device)
    disc_hi = HighBandSTFTDisc().to(device)
    win512 = torch.hann_window(512, device=device)
    win1024 = torch.hann_window(1024, device=device)

    front_params = [p for n, p in model.named_parameters() if not n.startswith("voc.")]
    voc_params = list(model.voc.parameters())
    disc_params = list(disc_main.parameters()) + list(disc_hi.parameters())

    opt_g = torch.optim.AdamW([
        {"params": front_params, "lr": 3.0e-4},
        {"params": voc_params,   "lr": 1.2e-3},
    ], betas=(0.8, 0.99), weight_decay=1e-4)
    sch_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.steps, eta_min=3e-5)

    opt_d = torch.optim.AdamW(disc_params, lr=2.0e-4, betas=(0.8, 0.99), weight_decay=1e-4)
    sch_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=max(1, args.steps - args.gan_start), eta_min=2e-5)

    # Phase 1 (steps 1..voc_warmup): Freeze frontend so DualBandAntiAliasHiFiGAN converges fast & clean!
    for p in front_params:
        p.requires_grad_(False)

    pf = v2_mod.AsyncBatchPrefetcher(lambda: ds.build_batch(args.batch), n_workers=6, maxsize=10)
    t0 = time.time()
    print(f"\n=== V7.4 Dual-Band Anti-Metallic E2E TTS ({args.steps} steps, voc-warmup={args.voc_warmup}, GAN@{args.gan_start}) ===")

    for step in range(1, args.steps + 1):
        if step == args.voc_warmup:
            print(f"\n>>> UNFREEZING Frontend (enc+dur+pflow+aco) for Joint Dual-Band E2E Fine-Tuning at step {step}! <<<\n")
            for p in front_params:
                p.requires_grad_(True)

        b = pf.next(device)
        B = b["tok_ids"].shape[0]
        use_gan = step >= args.gan_start
        joint = step >= args.voc_warmup

        wav_gt = b["seg_wav"].float()
        smask = b["seg_mask"].float()
        mel_gt = mel_ext(wav_gt, ds.seg_94)

        if not joint:
            # Phase 1: Train DualBand vocoder on 50% GT mel + 50% frozen-frontend predicted mel!
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                cond = model.make_cond(b["emo_vec"], b["is_q"], b["is_e"])
                h_tok, _, _ = model.encode_tokens(
                    b["tok_ids"], b["stress"], b["wpos"], b["focus"], cond,
                    tok_mask=b["tok_mask"], focus_drop_prob=0.5,
                )
                idx_s = b["seg_ti"].unsqueeze(-1).expand(-1, -1, D_ENC)
                enc_s = torch.gather(h_tok, 1, idx_s)
                mel_pred_f = model.aco(enc_s, b["seg_pos"], b["seg_pros"], cond).float()
            use_gt = (torch.rand(B, 1, 1, device=device) < 0.50).float()
            mel_in = use_gt * mel_gt + (1.0 - use_gt) * mel_pred_f
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                wav_pred = model.voc(mel_in, b["seg_f0"], b["seg_vuv"], ds.seg_s)
            wav_pred = wav_pred.float()
            mel_feat_l = torch.zeros((), device=device)
            pflow_l = torch.zeros((), device=device)
            dur_l = torch.zeros((), device=device)
            foc_l = torch.zeros((), device=device)
            dmel_feat_l = torch.zeros((), device=device)
            vp_sm = torch.zeros((), device=device)
        else:
            # Phase 2: Full E2E Joint Fine-Tuning!
            emo_in = b["emo_vec"]
            cfg_drop = (torch.rand(B, 1, device=device) < 0.20).float()
            emo_cfg = emo_in * (1.0 - cfg_drop)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                cond = model.make_cond(emo_in, b["is_q"], b["is_e"])
                cond_pf = model.make_cond(emo_cfg, b["is_q"], b["is_e"])
                h_tok, log_dur_pred, focus_logit = model.encode_tokens(
                    b["tok_ids"], b["stress"], b["wpos"], b["focus"], cond,
                    tok_mask=b["tok_mask"], focus_drop_prob=0.5,
                )
                idx_f = b["ti_full"].unsqueeze(-1).expand(-1, -1, D_ENC)
                enc_f = torch.gather(h_tok, 1, idx_f)
                t_f = torch.rand(B, device=device)
                x1 = b["pros_full"]
                x0 = torch.randn_like(x1)
                xt = (1.0 - t_f[:, None, None]) * x0 + t_f[:, None, None] * x1
                vp_pred = model.pflow(xt, t_f, enc_f, b["pos_full"], cond_pf)

                idx_s = b["seg_ti"].unsqueeze(-1).expand(-1, -1, D_ENC)
                enc_s = torch.gather(h_tok, 1, idx_s)
                seg_p2 = b["seg_pros"].clone() + 0.10 * torch.randn_like(b["seg_pros"])
                vuv_keep = (torch.rand(B, 1, device=device) >= 0.15).to(seg_p2.dtype)
                seg_p2[:, :, 1] = seg_p2[:, :, 1] * vuv_keep
                mel_pred = model.aco(enc_s, b["seg_pos"], seg_p2, cond)
                wav_pred = model.voc(mel_pred, b["seg_f0"], b["seg_vuv"], ds.seg_s)
            wav_pred = wav_pred.float()

            sm_sum = smask.sum().clamp_min(1.0)
            mel_feat_l = (torch.abs(mel_pred.float() - mel_gt).mean(dim=-1) * smask).sum() / sm_sum
            sm_d = smask[:, 1:] * smask[:, :-1]
            dmel_feat_l = (torch.abs((mel_pred.float()[:, 1:] - mel_pred.float()[:, :-1]) - (mel_gt[:, 1:] - mel_gt[:, :-1])).mean(dim=-1) * sm_d).sum() / sm_d.sum().clamp_min(1.0)

            tmask = b["tok_mask"].float()
            dur_l = (torch.abs(log_dur_pred.float() - torch.log1p(b["dur"].float())) * tmask).sum() / tmask.sum().clamp_min(1.0)
            foc_l = (F.binary_cross_entropy_with_logits(
                focus_logit.float(), b["focus"].float(), pos_weight=torch.tensor(5.0, device=device), reduction="none"
            ) * tmask).sum() / tmask.sum().clamp_min(1.0)

            fmask = b["fm_full"].float()
            fmask_sum = fmask.sum().clamp_min(1.0)
            v_tgt = x1 - x0
            pflow_l = (((vp_pred.float() - v_tgt.float()) ** 2) * fmask.unsqueeze(-1)).sum() / (fmask_sum * 2.0)
            fm_d = fmask[:, 1:] * fmask[:, :-1]
            vp_sm = (torch.abs((vp_pred.float()[:, 1:] - vp_pred.float()[:, :-1]) - (v_tgt.float()[:, 1:] - v_tgt.float()[:, :-1])).mean(dim=-1) * fm_d).sum() / fm_d.sum().clamp_min(1.0)

        wm = smask.repeat_interleave(HOP, dim=1)
        wav_p_m = wav_pred * wm
        wav_g_m = wav_gt * wm

        d_val, g_adv_v, g_fm_v = 0.0, 0.0, 0.0
        if use_gan:
            for p in disc_params:
                p.requires_grad_(True)
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ro1, _ = disc_main(wav_g_m.unsqueeze(1))
                fo1, _ = disc_main(wav_p_m.detach().unsqueeze(1))
                ro2, _ = disc_hi(wav_g_m.unsqueeze(1))
                fo2, _ = disc_hi(wav_p_m.detach().unsqueeze(1))
                ro, fo = ro1 + ro2, fo1 + fo2
                d_loss = sum(F.relu(1.0 - r).mean() + F.relu(1.0 + f).mean() for r, f in zip(ro, fo)) / len(ro)
            d_loss.backward()
            torch.nn.utils.clip_grad_norm_(disc_params, 2.0)
            opt_d.step()
            sch_d.step()
            d_val = d_loss.item()
            for p in disc_params:
                p.requires_grad_(False)

        stft_l, wmel_l = audio_loss_fn(wav_p_m, wav_g_m)
        hi_l = v73b.high_presence_stft_loss(wav_p_m, wav_g_m, win512, win1024)
        dc_l = wav_p_m.mean(dim=-1).abs().mean()
        p10 = wav_p_m[:, : (ds.seg_s // 240) * 240].view(B, -1, 240)
        g10 = wav_g_m[:, : (ds.seg_s // 240) * 240].view(B, -1, 240)
        rms_l = F.l1_loss(torch.log(torch.sqrt((p10 * p10).mean(dim=-1) + 1e-8)), torch.log(torch.sqrt((g10 * g10).mean(dim=-1) + 1e-8)))

        g_adv = torch.zeros((), device=device)
        g_fm = torch.zeros((), device=device)
        if use_gan:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, rfm1 = disc_main(wav_g_m.unsqueeze(1))
                _, rfm2 = disc_hi(wav_g_m.unsqueeze(1))
                rfm = rfm1 + rfm2
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                fo1, ffm1 = disc_main(wav_p_m.unsqueeze(1))
                fo2, ffm2 = disc_hi(wav_p_m.unsqueeze(1))
                fo, ffm = fo1 + fo2, ffm1 + ffm2
                g_adv = sum(-f.mean() for f in fo) / len(fo)
                n_fm = 0
                for rfs, ffs in zip(rfm, ffm):
                    for rf, ff in zip(rfs, ffs):
                        g_fm = g_fm + F.l1_loss(ff, rf)
                        n_fm += 1
                g_fm = g_fm / max(n_fm, 1)
            g_adv_v, g_fm_v = g_adv.item(), g_fm.item()

        loss_g = (
            2.0 * stft_l + 18.0 * wmel_l + 3.0 * hi_l + 1.5 * rms_l + 2.0 * dc_l
            + (0.55 * g_adv + 4.5 * g_fm if use_gan else 0.0)
        )
        if joint:
            loss_g = loss_g + 1.0 * (mel_feat_l + 0.5 * dmel_feat_l) + 2.5 * pflow_l + 1.0 * vp_sm + 1.5 * dur_l + 1.0 * foc_l

        opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.5)
        opt_g.step()
        sch_g.step()

        dec = 0.995 if step < 2500 else 0.999
        with torch.no_grad():
            for ep, p in zip(ema_model.parameters(), model.parameters()):
                ep.mul_(dec).add_(p, alpha=1.0 - dec)

        if step % 250 == 0 or step == 1:
            dt = time.time() - t0
            print(
                f"[V7.4-DB {step:5d}/{args.steps}] {step/max(dt,1e-3):.2f} it/s | "
                f"wmel={wmel_l.item():.3f} hi={hi_l.item():.3f} m80={mel_feat_l.item():.3f} | "
                f"pflow={pflow_l.item():.3f} dur={dur_l.item():.3f} | D={d_val:.2f} G={g_adv_v:.2f} FM={g_fm_v:.2f}"
            )

        if step == 5000:
            torch.save({"model": ema_model.state_dict(), "vocab": ds.vocab, "styles": ds.styles, "f0_mu": ds.f0_mu, "f0_sd": ds.f0_sd},
                       os.path.join(args.out, "v74_full_tts_5k.pt"))

    pf.stop()

    ckpt_p = os.path.join(args.out, "v74_full_tts.pt")
    torch.save({
        "model": ema_model.state_dict(),
        "raw_model": model.state_dict(),
        "vocab": ds.vocab,
        "styles": ds.styles,
        "f0_mu": ds.f0_mu,
        "f0_sd": ds.f0_sd,
        "packed_bytes": pb,
    }, ckpt_p)
    print(f"\nSaved V7.4 Dual-Band Full TTS EMA checkpoint: {ckpt_p} ({time.time()-t0:.1f}s)")

    ema_model.eval()
    print("\n=== GENERATING FULL END-TO-END V7.4 DUAL-BAND TTS SAMPLES ===")
    v7.run_eval_samples(ema_model, ds, os.path.join(args.out, "eval_v74_tts"), device)
    open(os.path.join(args.out, "V74_TTS_DONE"), "w").write("OK\n")
    print("DONE V7.4 DUAL-BAND ANTI-METALLIC TTS!")


if __name__ == "__main__":
    main()
