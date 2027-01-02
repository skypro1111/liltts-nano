"""Self-contained PyTorch implementation of `liltts-nano v7.4 Dual-Band` (~1.01 MB packed int4).

Architecture (`1,970,350` parameters total, including 24 kHz time-domain vocoder):
  1. Text Encoder: 4 unshared RoPE Transformer blocks (D=128, 4H, FF=256) + Emotion FiLM
     + AutoFocusHead + 3-way focus_regions (pre / focused / post-focal compression).
  2. Duration Predictor: 93.75 fps (HOP=256) durations + Emotion FiLM.
  3. Expressive Pitch+VUV Flow: 3 unshared Shuffle-ConvNeXt blocks (D=128, H=256, 4 Euler steps,
     Emotion CFG) predicting [lf0_norm, vuv_signed].
  4. Acoustic Mel Stack: 6 unshared dilated Shuffle-ConvNeXt blocks (D=192, H=384) -> 80-band mel.
  5. DualBandAntiAliasHiFiGAN (24 kHz, 0% iSTFT, 0% ConvTranspose1d):
     - Low-Band (0-4.8 kHz): Nearest 4x + Int4Conv1d(k=9), Snake1d at 375/1500 Hz, SiLU at 6/24 kHz,
       3-harmonic NSF sine guide, 31-tap Kaiser linear-phase Low-Pass FIR.
     - High-Band (4.8-12 kHz): Pure 24 kHz stochastic white-noise shaper + complementary Kaiser HP FIR.
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SR = 24000
HOP = 256
COND_DIM = 64
D_ENC = 128
H_ENC = 256
D_PROS = 128
H_PROS = 256
D_ACO = 192
H_ACO = 384
N_MELS = 80


def simple_norm(x: torch.Tensor) -> torch.Tensor:
    mu = x.mean(dim=-1, keepdim=True)
    d = x - mu
    var = (d * d).mean(dim=-1, keepdim=True)
    return d * torch.rsqrt(var + 1e-5)


def relu2(x: torch.Tensor) -> torch.Tensor:
    r = F.relu(x)
    return r * r


def channel_shuffle_last(x: torch.Tensor, groups: int = 2) -> torch.Tensor:
    B, T, C = x.shape
    return x.view(B, T, groups, C // groups).transpose(2, 3).contiguous().view(B, T, C)


class Int4Linear(nn.Module):
    def __init__(self, in_f: int, out_f: int, bias: bool = True):
        super().__init__()
        self.in_f, self.out_f = in_f, out_f
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.bias = nn.Parameter(torch.zeros(out_f)) if bias else None

    def quant_weight(self):
        s = (self.weight.abs().amax(dim=1, keepdim=True) / 7.0).clamp_min(1e-5)
        w_q = torch.round(torch.clamp(self.weight / s, -7.0, 7.0))
        return w_q, s

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q, s = self.quant_weight()
        w_ste = self.weight + (w_q * s - self.weight).detach()
        return F.linear(x, w_ste, self.bias)

    def packed_bytes(self) -> int:
        return (self.weight.numel() + 1) // 2 + self.out_f * 2 + (4 + self.out_f if self.bias is not None else 0)


class Int8Linear(nn.Module):
    def __init__(self, in_f: int, out_f: int, bias: bool = True):
        super().__init__()
        self.in_f, self.out_f = in_f, out_f
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.bias = nn.Parameter(torch.zeros(out_f)) if bias else None

    def quant_weight(self):
        s = (self.weight.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-6)
        w_q = torch.round(torch.clamp(self.weight / s, -127.0, 127.0))
        return w_q, s

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q, s = self.quant_weight()
        w_ste = self.weight + (w_q * s - self.weight).detach()
        return F.linear(x, w_ste, self.bias)

    def packed_bytes(self) -> int:
        return self.weight.numel() + self.out_f * 2 + (self.out_f * 4 if self.bias is not None else 0)


class Int4GroupLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, groups: int = 2, bias: bool = True):
        super().__init__()
        self.in_f, self.out_f, self.groups = in_f, out_f, groups
        self.weight = nn.Parameter(torch.empty(out_f, in_f // groups))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.bias = nn.Parameter(torch.zeros(out_f)) if bias else None

    def quant_weight(self):
        s = (self.weight.abs().amax(dim=1, keepdim=True) / 7.0).clamp_min(1e-5)
        w_q = torch.round(torch.clamp(self.weight / s, -7.0, 7.0))
        return w_q, s

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q, s = self.quant_weight()
        w_ste = self.weight + (w_q * s - self.weight).detach()
        return F.conv1d(x.transpose(1, 2), w_ste.unsqueeze(-1), self.bias, groups=self.groups).transpose(1, 2)

    def packed_bytes(self) -> int:
        return (self.weight.numel() + 1) // 2 + self.out_f * 2 + (4 + self.out_f if self.bias is not None else 0)


class Int4Embedding(nn.Module):
    def __init__(self, num: int, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num, dim) * 0.1)

    def quant_weight(self):
        s = (self.weight.abs().amax(dim=1, keepdim=True) / 7.0).clamp_min(1e-5)
        w_q = torch.round(torch.clamp(self.weight / s, -7.0, 7.0))
        return w_q, s

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        w_q, s = self.quant_weight()
        w_ste = self.weight + (w_q * s - self.weight).detach()
        return F.embedding(idx, w_ste)

    def packed_bytes(self) -> int:
        return (self.weight.numel() + 1) // 2 + self.weight.shape[0] * 2


class Int4Conv1d(nn.Module):
    def __init__(self, in_c: int, out_c: int, kernel: int, dilation: int = 1, groups: int = 1, bias: bool = True):
        super().__init__()
        self.in_c, self.out_c, self.kernel, self.dilation, self.groups = in_c, out_c, kernel, dilation, groups
        self.padding = ((kernel - 1) * dilation) // 2
        self.weight = nn.Parameter(torch.empty(out_c, in_c // groups, kernel))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.bias = nn.Parameter(torch.zeros(out_c)) if bias else None

    def quant_weight(self):
        w_flat = self.weight.view(self.out_c, -1)
        s = (w_flat.abs().amax(dim=1, keepdim=True) / 7.0).clamp_min(1e-5).view(self.out_c, 1, 1)
        w_q = torch.round(torch.clamp(self.weight / s, -7.0, 7.0))
        return w_q, s

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q, s = self.quant_weight()
        w_ste = self.weight + (w_q * s - self.weight).detach()
        return F.conv1d(x, w_ste, self.bias, padding=self.padding, dilation=self.dilation, groups=self.groups)

    def packed_bytes(self) -> int:
        return (self.weight.numel() + 1) // 2 + self.out_c * 2 + (4 + self.out_c if self.bias is not None else 0)


class Snake1d(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.alpha.clamp(0.1, 10.0)
        s = torch.sin(a * x)
        return x + (s * s) / a

    def packed_bytes(self) -> int:
        return self.alpha.numel() * 2


def apply_rope(x: torch.Tensor) -> torch.Tensor:
    B, H, T, Dh = x.shape
    half = Dh // 2
    pos = torch.arange(T, device=x.device, dtype=torch.float32)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / float(half)))
    ang = pos[:, None] * inv_freq[None, :]
    cos = torch.cos(ang)[None, None, :, :].to(x.dtype)
    sin = torch.sin(ang)[None, None, :, :].to(x.dtype)
    x0, x1 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1).flatten(-2)


def sin_time_emb(t: torch.Tensor, dim: int = 16) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(torch.arange(half, device=t.device, dtype=torch.float32) * (-math.log(1000.0) / max(half - 1, 1)))
    ang = t.float()[:, None] * freqs[None, :] * (2.0 * math.pi)
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class RoPEBlock(nn.Module):
    def __init__(self, dim: int = D_ENC, hidden: int = H_ENC, n_heads: int = 4, cond_dim: int = COND_DIM):
        super().__init__()
        self.dim, self.n_heads, self.head_dim = dim, n_heads, dim // n_heads
        self.qkv = Int4Linear(dim, 3 * dim, bias=False)
        self.att_o = Int4Linear(dim, dim, bias=False)
        self.dw = nn.Conv1d(dim, dim, 5, padding=2, groups=dim, bias=True)
        self.up = Int4Linear(dim, hidden, bias=True)
        self.dn = Int4Linear(hidden, dim, bias=False)
        self.cfilm = Int4Linear(cond_dim, 2 * dim, bias=False)
        self.att_g = nn.Parameter(torch.ones(dim) * 0.25)
        self.ffn_g = nn.Parameter(torch.ones(dim) * 0.25)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, pad_mask: torch.Tensor = None) -> torch.Tensor:
        B, T, _ = x.shape
        cf = self.cfilm(cond).unsqueeze(1)
        cg, cb = cf[..., :self.dim], cf[..., self.dim:]
        ha = simple_norm(x) * (1.0 + cg) + cb
        qkv = self.qkv(ha).view(B, T, 3, self.n_heads, self.head_dim)
        q = apply_rope(qkv[:, :, 0].transpose(1, 2))
        k = apply_rope(qkv[:, :, 1].transpose(1, 2))
        v = qkv[:, :, 2].transpose(1, 2)
        att = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        if pad_mask is not None:
            att = att.masked_fill((pad_mask < 0.5)[:, None, None, :], -1e4)
        w = F.softmax(att, dim=-1).to(v.dtype)
        ao = self.att_o(torch.matmul(w, v).transpose(1, 2).contiguous().view(B, T, self.dim))
        x = x + ao * self.att_g
        hf = self.dw(x.transpose(1, 2)).transpose(1, 2)
        hf = self.dn(relu2(self.up(simple_norm(hf))))
        return x + hf * self.ffn_g


class ShuffleConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, hidden: int, dilation: int = 1, kernel: int = 7):
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, kernel, padding=(kernel // 2) * dilation, dilation=dilation, groups=dim, bias=True)
        self.pw1 = Int4GroupLinear(dim, hidden, groups=2, bias=True)
        self.pw2 = Int4GroupLinear(hidden, dim, groups=2, bias=False)
        self.gamma = nn.Parameter(torch.ones(dim) * 0.25)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.dw(x.transpose(1, 2)).transpose(1, 2)
        y = relu2(self.pw1(simple_norm(y)))
        y = self.pw2(channel_shuffle_last(y, groups=2))
        return x + y * self.gamma


class FiLMShuffleBlock(nn.Module):
    def __init__(self, dim: int, hidden: int, dilation: int = 1, kernel: int = 7, cond_dim: int = COND_DIM):
        super().__init__()
        self.dim = dim
        self.dw = nn.Conv1d(dim, dim, kernel, padding=(kernel // 2) * dilation, dilation=dilation, groups=dim, bias=True)
        self.pw1 = Int4GroupLinear(dim, hidden, groups=2, bias=True)
        self.pw2 = Int4GroupLinear(hidden, dim, groups=2, bias=False)
        self.cfilm = Int4Linear(cond_dim, 2 * dim, bias=False)
        self.gamma = nn.Parameter(torch.ones(dim) * 0.25)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        cf = self.cfilm(cond).unsqueeze(1)
        cg, cb = cf[..., :self.dim], cf[..., self.dim:]
        y = self.dw(x.transpose(1, 2)).transpose(1, 2)
        y = simple_norm(y) * (1.0 + cg) + cb
        y = relu2(self.pw1(y))
        y = self.pw2(channel_shuffle_last(y, groups=2))
        return x + y * self.gamma


class UnsharedPitchFlow(nn.Module):
    def __init__(self, dim: int = D_PROS, hidden: int = H_PROS, cond_dim: int = COND_DIM):
        super().__init__()
        self.in_proj = Int4Linear(2 + D_ENC + 4, dim, bias=True)
        self.t_proj = Int8Linear(16, dim, bias=True)
        self.blocks = nn.ModuleList([FiLMShuffleBlock(dim, hidden, dilation=d, cond_dim=cond_dim) for d in (1, 2, 4)])
        self.out_head = Int8Linear(dim, 2, bias=True)

    def forward(self, x_t, t, enc_up, pos_feat, cond):
        h = self.in_proj(torch.cat([x_t, enc_up, pos_feat], dim=-1)) + self.t_proj(sin_time_emb(t, 16).to(x_t.dtype)).unsqueeze(1)
        for blk in self.blocks:
            h = blk(h, cond)
        return self.out_head(simple_norm(h))


class UnsharedAcousticMelNet(nn.Module):
    def __init__(self, dim: int = D_ACO, hidden: int = H_ACO, cond_dim: int = COND_DIM):
        super().__init__()
        self.in_proj = Int4Linear(D_ENC + 4 + 2, dim, bias=True)
        self.blocks = nn.ModuleList([FiLMShuffleBlock(dim, hidden, dilation=d, cond_dim=cond_dim) for d in (1, 2, 4, 8, 1, 2)])
        self.out_head = Int8Linear(dim, N_MELS, bias=True)

    def forward(self, enc_up, pos_feat, pros_2, cond):
        h = relu2(self.in_proj(torch.cat([enc_up, pos_feat, pros_2], dim=-1)))
        for blk in self.blocks:
            h = blk(h, cond)
        return self.out_head(simple_norm(h))


def design_kaiser_lp_fir(num_taps: int = 31, fc_hz: float = 4800.0, sr: int = SR, beta: float = 6.0):
    mid = num_taps // 2
    n = np.arange(num_taps, dtype=np.float64) - mid
    fc_norm = fc_hz / float(sr)
    h_lp = (2.0 * fc_norm * np.sinc(2.0 * fc_norm * n)) * np.kaiser(num_taps, beta)
    h_lp /= np.sum(h_lp)
    delta = np.zeros(num_taps, dtype=np.float64)
    delta[mid] = 1.0
    h_hp = delta - h_lp
    return torch.from_numpy(h_lp.astype(np.float32)).view(1, 1, num_taps), torch.from_numpy(h_hp.astype(np.float32)).view(1, 1, num_taps)


class DWSepResBlock(nn.Module):
    def __init__(self, ch: int, kernel: int = 7, dilations=(1, 3)):
        super().__init__()
        self.acts = nn.ModuleList([Snake1d(ch) for _ in dilations])
        self.dws = nn.ModuleList([nn.Conv1d(ch, ch, kernel, padding=((kernel - 1) * d) // 2, dilation=d, groups=ch, bias=True) for d in dilations])
        self.pws = nn.ModuleList([Int4Conv1d(ch, ch, 1, bias=True) for _ in dilations])
        self.gammas = nn.Parameter(torch.ones(len(dilations), 1, ch, 1) * 0.25)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, (act, dw, pw) in enumerate(zip(self.acts, self.dws, self.pws)):
            x = x + pw(dw(act(x))) * self.gammas[i]
        return x


class SiLUDWSepResBlock(nn.Module):
    def __init__(self, ch: int, kernel: int = 7, dilations=(1, 3)):
        super().__init__()
        self.dws = nn.ModuleList([nn.Conv1d(ch, ch, kernel, padding=((kernel - 1) * d) // 2, dilation=d, groups=ch, bias=True) for d in dilations])
        self.pws = nn.ModuleList([Int4Conv1d(ch, ch, 1, bias=True) for _ in dilations])
        self.gammas = nn.Parameter(torch.ones(len(dilations), 1, ch, 1) * 0.25)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, (dw, pw) in enumerate(zip(self.dws, self.pws)):
            x = x + pw(dw(F.silu(x))) * self.gammas[i]
        return x


class HighBandStochasticShaper(nn.Module):
    def __init__(self, feat_dim: int = 160, ch: int = 16):
        super().__init__()
        self.env_head = Int8Linear(feat_dim, ch * 2, bias=True)
        self.n_in = nn.Conv1d(1, ch, kernel_size=7, padding=3, bias=True)
        self.n_mid = nn.Conv1d(ch, ch, kernel_size=5, padding=2, bias=True)
        self.n_out = nn.Conv1d(ch, 1, kernel_size=5, padding=2, bias=True)

    def forward(self, h_94: torch.Tensor, noise_24k: torch.Tensor) -> torch.Tensor:
        N_pad = noise_24k.shape[-1]
        env_raw = self.env_head(h_94).transpose(1, 2)
        env_sr = F.interpolate(env_raw, size=N_pad, mode="linear", align_corners=False)
        ch = env_raw.shape[1] // 2
        g1 = F.softplus(env_sr[:, :ch, :] - 1.5)
        g2 = F.softplus(env_sr[:, ch:, :] - 1.5)
        x = F.silu(self.n_in(noise_24k)) * g1
        x = F.silu(self.n_mid(x)) * g2
        return self.n_out(x)


def make_smooth_sine_source(f0_100: torch.Tensor, vuv_100: torch.Tensor, n_samples: int, training: bool = False, seed: int = None) -> torch.Tensor:
    B = f0_100.shape[0]
    device = f0_100.device
    f0_sr = F.interpolate(f0_100.float().unsqueeze(1), size=n_samples, mode="linear", align_corners=False).squeeze(1).clamp(50.0, 600.0)
    vuv_sr = F.interpolate(vuv_100.float().unsqueeze(1), size=n_samples, mode="linear", align_corners=False).squeeze(1).clamp(0.0, 1.0)
    if training:
        phi0 = torch.rand(B, 1, device=device) * (2.0 * math.pi)
        noise = torch.randn(B, n_samples, device=device)
    else:
        phi0 = torch.zeros(B, 1, device=device)
        g = torch.Generator(device=device).manual_seed(seed if seed is not None else 42)
        noise = torch.randn(B, n_samples, device=device, generator=g)
    phi = phi0 + torch.cumsum(2.0 * math.pi * f0_sr / float(SR), dim=-1)
    return torch.stack([torch.sin(phi) * vuv_sr, torch.sin(2.0 * phi) * vuv_sr, torch.sin(3.0 * phi) * vuv_sr, 0.15 * noise], dim=1)


class MidBandStochasticShaper(nn.Module):
    """~11 KB zero-bias linear-time-varying multiplicative noise shaper for 0.22-4.8 kHz (ZERO DC pop / click leak)."""

    def __init__(self, feat_dim: int = 160, ch: int = 24):
        super().__init__()
        self.ch = ch
        self.env_head = Int8Linear(feat_dim, ch * 2, bias=True)
        self.n_in = nn.Conv1d(1, ch, kernel_size=15, padding=7, bias=False)
        self.n_dw1 = nn.Conv1d(ch, ch, kernel_size=15, dilation=2, padding=14, groups=ch, bias=False)
        self.n_dw2 = nn.Conv1d(ch, ch, kernel_size=15, dilation=4, padding=28, groups=ch, bias=False)
        self.n_pw = nn.Conv1d(ch, ch, kernel_size=1, bias=False)
        self.n_out = nn.Conv1d(ch, 1, kernel_size=9, padding=4, bias=False)

    def forward(self, h_94: torch.Tensor, noise_24k: torch.Tensor) -> torch.Tensor:
        N_pad = noise_24k.shape[-1]
        env_raw = self.env_head(h_94).transpose(1, 2)
        env_sr = F.interpolate(env_raw, size=N_pad, mode="linear", align_corners=False)
        g1 = F.softplus(env_sr[:, :self.ch, :] - 1.5)
        g2 = F.softplus(env_sr[:, self.ch:, :] - 1.5)
        x = self.n_in(noise_24k) * g1
        x = x + self.n_dw1(x)
        x = self.n_pw(x + self.n_dw2(x)) * g2
        return self.n_out(x)


class ZeroClickHNHiFiGAN(nn.Module):
    """~293 KB Zero-Click, Zero-Sawtooth True Harmonic + Dual-Band Multiplicative Noise (H+N) Vocoder."""

    def __init__(self, in_dim: int = N_MELS):
        super().__init__()
        self.in_proj = Int8Linear(in_dim, 160, bias=True)
        self.pre_blocks = nn.ModuleList([ShuffleConvNeXtBlock(160, 320, dilation=1), ShuffleConvNeXtBlock(160, 320, dilation=2)])
        self.up_convs = nn.ModuleList([
            Int4Conv1d(160, 128, kernel=9), Int4Conv1d(128, 64, kernel=9),
            Int4Conv1d(64, 48, kernel=9), Int4Conv1d(48, 24, kernel=9),
        ])
        self.res_blocks = nn.ModuleList([
            nn.Sequential(SiLUDWSepResBlock(128, 3, (1, 3)), SiLUDWSepResBlock(128, 7, (1, 3))),
            nn.Sequential(SiLUDWSepResBlock(64, 3, (1, 3)), SiLUDWSepResBlock(64, 7, (1, 3))),
            nn.Sequential(SiLUDWSepResBlock(48, 3, (1, 3)), SiLUDWSepResBlock(48, 7, (1, 3))),
            nn.Sequential(SiLUDWSepResBlock(24, 5, (1, 3)), SiLUDWSepResBlock(24, 9, (1, 3))),
        ])
        self.src_1500 = nn.Conv1d(3, 64, kernel_size=16, stride=16, padding=0)
        self.src_6000 = nn.Conv1d(4, 48, kernel_size=4, stride=4, padding=0)
        self.src_24k = nn.Conv1d(4, 24, kernel_size=7, stride=1, padding=3)
        self.low_out = nn.Conv1d(24, 1, kernel_size=7, padding=3)
        self.mid_shaper = MidBandStochasticShaper(feat_dim=160, ch=24)
        self.high_shaper = HighBandStochasticShaper(feat_dim=160, ch=16)
        h_lp48, h_hp48 = design_kaiser_lp_fir(num_taps=31, fc_hz=4800.0, sr=SR, beta=6.0)
        h_lp02, _ = design_kaiser_lp_fir(num_taps=31, fc_hz=220.0, sr=SR, beta=6.0)
        self.register_buffer("fir_lp", h_lp48)
        self.register_buffer("fir_bp", h_lp48 - h_lp02)
        self.register_buffer("fir_hp", h_hp48)

    def forward(self, feat_94: torch.Tensor, f0_100: torch.Tensor, vuv_100: torch.Tensor, target_samples: int, seed: int = None) -> torch.Tensor:
        T_94 = feat_94.shape[1]
        N_pad = T_94 * HOP
        h_seq = self.in_proj(feat_94)
        for blk in self.pre_blocks:
            h_seq = blk(h_seq)
        h = h_seq.transpose(1, 2)
        src = make_smooth_sine_source(f0_100, vuv_100, N_pad, training=self.training, seed=seed).to(h.dtype)

        vuv_94 = F.interpolate(vuv_100.unsqueeze(1).float(), size=T_94, mode="linear", align_corners=False).clamp(0.0, 1.0)
        vuv_dil = 0.5 * vuv_94 + 0.5 * F.max_pool1d(vuv_94, kernel_size=3, stride=1, padding=1)
        vuv_sm = F.avg_pool1d(vuv_dil, kernel_size=3, stride=1, padding=1)
        vuv_gate = F.interpolate(vuv_sm, size=N_pad, mode="linear", align_corners=False).clamp(0.0, 1.0).to(h.dtype)

        noise_unit = src[:, 3:4, :] * (1.0 / 0.15)
        y_mid = F.conv1d(self.mid_shaper(h_seq, noise_unit), self.fir_bp.to(h.dtype), padding=15)
        y_hi = F.conv1d(self.high_shaper(h_seq, noise_unit), self.fir_hp.to(h.dtype), padding=15)

        if float(vuv_gate.max().item()) > 1e-5:
            h = self.res_blocks[0](self.up_convs[0](F.interpolate(F.silu(h), scale_factor=4, mode="linear", align_corners=False)))
            h = self.res_blocks[1](self.up_convs[1](F.interpolate(F.silu(h), scale_factor=4, mode="linear", align_corners=False)) + self.src_1500(src[:, :3, :]))
            h = self.res_blocks[2](self.up_convs[2](F.interpolate(F.silu(h), scale_factor=4, mode="linear", align_corners=False)) + self.src_6000(src))
            h = self.res_blocks[3](self.up_convs[3](F.interpolate(F.silu(h), scale_factor=4, mode="linear", align_corners=False)) + self.src_24k(src))
            y_harm = F.conv1d(self.low_out(F.silu(h)), self.fir_lp.to(h.dtype), padding=15) * vuv_gate
            out = torch.tanh(y_harm + y_mid + y_hi)
        else:
            out = torch.tanh(y_mid + y_hi)
        return out.squeeze(1)[:, :target_samples]


class LilTTSNanoV76(nn.Module):
    def __init__(self, vocab_size: int, n_styles: int, f0_mu: float, f0_sd: float):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_styles = n_styles
        self.register_buffer("f0_stats", torch.tensor([f0_mu, f0_sd], dtype=torch.float32))
        self.emo_proj = nn.Linear(n_styles, COND_DIM, bias=False)
        self.q_emb = nn.Embedding(2, COND_DIM)
        self.e_emb = nn.Embedding(2, COND_DIM)
        self.tok_emb = Int4Embedding(vocab_size, D_ENC)
        self.stress_emb = nn.Embedding(2, D_ENC)
        self.wpos_proj = nn.Linear(2, D_ENC, bias=False)
        self.enc_blocks = nn.ModuleList([RoPEBlock(D_ENC, H_ENC, 4, COND_DIM) for _ in range(4)])
        self.auto_focus_head = nn.Linear(D_ENC, 1, bias=True)
        self.focus_reg_emb = nn.Embedding(3, D_ENC)
        self.dur_dw = nn.Conv1d(D_ENC, D_ENC, 3, padding=1, groups=D_ENC)
        self.dur_fc1 = Int4Linear(D_ENC, 64, bias=True)
        self.dur_film = Int4Linear(COND_DIM, 128, bias=False)
        self.dur_fc2 = nn.Linear(64, 1, bias=True)
        self.pflow = UnsharedPitchFlow(D_PROS, H_PROS, COND_DIM)
        self.aco = UnsharedAcousticMelNet(D_ACO, H_ACO, COND_DIM)
        self.voc = ZeroClickHNHiFiGAN(in_dim=N_MELS)

    def make_cond(self, emo_vec, is_q, is_e):
        return self.emo_proj(emo_vec) + self.q_emb(is_q) + self.e_emb(is_e)

    def encode_tokens(self, tok_ids, stress, wpos, focus_gt, cond, tok_mask=None):
        x = self.tok_emb(tok_ids) + self.stress_emb(stress) + self.wpos_proj(wpos)
        for blk in self.enc_blocks:
            x = blk(x, cond, pad_mask=tok_mask)
        focus_logit = self.auto_focus_head(simple_norm(x)).squeeze(-1)
        p_focus = torch.sigmoid(focus_logit)
        f_eff = focus_gt.to(x.dtype) if (focus_gt is not None and (focus_gt > 0.5).any()) else p_focus
        cf = torch.cumsum(f_eff, dim=1).clamp(0.0, 1.0)
        post_w = (cf - f_eff).clamp(0.0, 1.0)
        h_foc = x + f_eff.unsqueeze(-1) * self.focus_reg_emb.weight[1] + post_w.unsqueeze(-1) * self.focus_reg_emb.weight[2]
        dh = self.dur_dw(h_foc.transpose(1, 2)).transpose(1, 2)
        df = self.dur_film(cond).unsqueeze(1)
        dg, db = df[..., :64], df[..., 64:]
        dh = relu2(self.dur_fc1(simple_norm(dh)) * (1.0 + dg) + db)
        log_dur = self.dur_fc2(dh).squeeze(-1)
        return h_foc, log_dur, focus_logit

    @torch.no_grad()
    def synthesize_tokens(self, tok_ids, stress, wpos, focus_gt, emo_vec, is_q, is_e, speed=1.0, cfg_emo=1.8, whisper_blend=0.0, seed=42):
        device = tok_ids.device
        B, L = tok_ids.shape
        cond = self.make_cond(emo_vec, is_q, is_e)
        cond_neut = self.make_cond(torch.zeros_like(emo_vec), is_q, is_e)
        h_tok, log_dur, _ = self.encode_tokens(tok_ids, stress, wpos, focus_gt, cond)
        d94 = torch.round(torch.expm1(log_dur.float()) / float(max(0.25, min(4.0, speed)))).long().clamp(1, 70)[0]
        T94 = int(d94.sum().item())

        enc_up = torch.zeros((1, T94, D_ENC), device=device)
        pos_up = torch.zeros((1, T94, 4), device=device)
        cur = 0
        for i in range(L):
            d = int(d94[i].item())
            enc_up[0, cur : cur + d] = h_tok[0, i]
            for j in range(d):
                rp = (j + 0.5) / float(d)
                pos_up[0, cur + j] = torch.tensor([rp, 1.0 - rp, math.sin(math.pi * rp), math.log1p(d) * 0.25], device=device)
            cur += d

        g = torch.Generator(device=device).manual_seed(seed)
        x_p = 0.50 * torch.randn((1, T94, 2), device=device, generator=g)
        has_emo = bool(emo_vec.abs().max().item() > 1e-4)
        for st in range(4):
            tv = torch.full((1,), st / 4.0, device=device)
            ve = self.pflow(x_p, tv, enc_up, pos_up, cond)
            if has_emo and cfg_emo > 1.01:
                vn = self.pflow(x_p, tv, enc_up, pos_up, cond_neut)
                v = vn + cfg_emo * (ve - vn)
            else:
                v = ve
            x_p = x_p + 0.25 * v

        lf0 = x_p[..., 0].clamp(-3.0, 3.0)
        wb = float(max(0.0, min(1.0, whisper_blend)))
        vuv_s = (1.0 - wb) * x_p[..., 1].clamp(-2.0, 2.0) + wb * (-1.0)
        mel_94 = self.aco(enc_up, pos_up, torch.stack([lf0, vuv_s], dim=-1), cond)

        # Whisper Zero-Click 5-tap Gaussian temporal smoother + low-bin cap <= 1.50
        if wb > 0.05 and T94 >= 3:
            k5 = torch.tensor([[[0.1, 0.2, 0.4, 0.2, 0.1]]], dtype=mel_94.dtype, device=device).expand(N_MELS, 1, 5)
            m_sm = F.conv1d(F.pad(mel_94.transpose(1, 2), (2, 2), mode="replicate"), k5, groups=N_MELS).transpose(1, 2)
            mel_94 = (1.0 - wb) * mel_94 + wb * m_sm
            lo_cap = mel_94[:, :, :24].clamp(max=1.50)
            mel_94 = torch.cat([(1.0 - wb) * mel_94[:, :, :24] + wb * lo_cap, mel_94[:, :, 24:]], dim=-1)

        f0_mu, f0_sd = float(self.f0_stats[0]), float(self.f0_stats[1])
        f0_hz = torch.pow(2.0, lf0 * f0_sd + f0_mu).clamp(50.0, 600.0)
        vuv_01 = (1.0 - wb) * torch.clamp((vuv_s + 0.40) / 0.60, 0.0, 1.0)
        wav = self.voc(mel_94, f0_hz, vuv_01, T94 * HOP, seed=seed)
        return wav[0].cpu().numpy()


LilTTSNanoV74 = LilTTSNanoV76  # backwards-compatible alias
