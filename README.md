# liltts-nano

🌐 **English** · [Українська](README.uk.md)

**Ultra-compact ~1 MB end-to-end Ukrainian expressive Text-to-Speech** (`1.98M` total parameters including its 24 kHz time-domain vocoder) with **12 emotions**, continuous positive/negative emotion mixing, written laughter (`ха-ха-ха`) + adaptive smiling speech, automatic + manual lexical stress (`´`), logical sentence stress (`*word*` + `AutoFocus`), and a **custom `78 KB` freestanding C99 → WebAssembly SIMD (`v128`) engine** that runs **100% locally in the browser** — and even as a **single `1.63 MB` offline HTML file** with zero internet and zero ONNX Runtime!

- **Live In-Browser Demo:** [Hugging Face Space (`skypro1111/liltts-nano`)](https://huggingface.co/spaces/skypro1111/liltts-nano)
- **Model Weights & Offline Bundles:** [Hugging Face (`skypro1111/liltts-nano`)](https://huggingface.co/skypro1111/liltts-nano) (`MIT`)
- **Dataset:** [skypro1111/ukrainian_emotional_dataset](https://huggingface.co/datasets/skypro1111/ukrainian_emotional_dataset)
- **Full-Size Sibling (`liltts v2`, 16.8M, 2 voices):** [github.com/skypro1111/liltts](https://github.com/skypro1111/liltts)

---

## Highlights (`v7.6 Zero-Click True H+N`)

- **`1.02 MB` packed 4-bit weights (`1,977,870` params):** Complete text-to-waveform model — RoPE Transformer Encoder (`AutoFocus` + 3-way focus regions) → 93.75 fps Duration Predictor → 4-step Pitch+VUV Flow (Emotion CFG) → 6-layer Shuffle-ConvNeXt Acoustic Mel Net → 24 kHz **Zero-Click True Harmonic + Multiplicative Noise (H+N) Vocoder**.
- **0% iSTFT, 0% ConvTranspose1d, 0% Nearest, 0% Snake1d:**
  - **Voiced Harmonic Core (`0–4.8 kHz`):** Anti-aliased `Linear 4× + Int4Conv1d(k=9) + pure SiLU` + 3 smooth glottal harmonics + 31-tap Kaiser Low-Pass FIR, smoothly gated by `vuv_gate` (eliminating `-16.5 dB` of `375 Hz` metallic sawtooth and `0%` harmonic leak on whispers!).
  - **Mid-Band Zero-DC LTV Shaper (`0.22–4.8 kHz`):** Bias-free linear-time-varying multiplicative white-noise formant bank + 31-tap Kaiser Band-Pass FIR (`E[y_mid(t) | mel] ≡ 0.0`) + whisper 5-tap mel smoothing → studio-grade ASMR whispers with zero plosive clicks!
  - **High-Band Pure Stochastic Shaper (`4.8–12 kHz`):** Continuous white-noise air shaper through the exact complementary Kaiser High-Pass FIR (`H_lp + H_hp ≡ 1.000000`).
- **Custom `78 KB` Freestanding C99 → WASM SIMD Engine:** Compiled with `zig cc -target wasm32-freestanding -O3 -msimd128` — zero libc, zero ONNX Runtime (`11.2 MB` saved!), zero Web Workers, loads in `< 0.1 s`, runs at **~10× real-time** (**~40× real-time** on whispers!) in Chrome/Safari/Firefox and mobile/Telegram in-app browsers.
- **Single-File Offline HTML:** Pack the entire `78 KB` WASM engine + `1.09 MB` 4-bit weights + Ukrainian phonemizer into one standalone **`1.63 MB` `.html` file** (`8.45 MB` with the full Ukrainian auto-stress dictionary embedded) that opens directly via `file://` with zero internet.

---

## Quick Start (Python)

```bash
git clone https://github.com/skypro1111/liltts-nano && cd liltts-nano
pip install -e ".[stress]"

# Auto-downloads liltts-nano.pt from Hugging Face Hub:
liltts-nano speak --text "Привіт! Я ультрамала українська модель на один мегабайт." --output hello.wav
liltts-nano speak --text "Тихо, нікому не кажи, це наша маленька таємниця." --style whispers --output whisper.wav
liltts-nano speak --text "Я вже тричі тобі казала, що так робити не можна!" --style angry --output angry.wav
liltts-nano speak --text "Ми це зробили, це справжній прорив!" --style "happy:0.7,excited:0.7" --output mix.wav
liltts-nano speak --text "*Я* цього тобі не казала — запитай у нього!" --output focus.wav
liltts-nano speak --text "Ха-ха-ха! Це найсмішніша історія за весь тиждень!" --style laughing --output laugh.wav
```

```python
from liltts_nano import load_model, synthesize, write_wav

model, meta = load_model()  # or load_model("path/to/liltts-nano.pt")
samples, sr = synthesize(model, meta, "За́мок на горі зачинили на новий замо́к.", style="curious")
write_wav("zamok.wav", samples, sr)
```

---

## Build the 78 KB C99 → WASM SIMD Engine & Offline HTML

Requires [`zig`](https://ziglang.org/) (tested with Zig 0.13+/0.14+):

```bash
# 1. Pack 4-bit weights + generate C99 slot header from PyTorch checkpoint
python3 scripts/pack_wasm_weights.py

# 2. Compile 78 KB freestanding C99 -> WASM SIMD (v128) binary
bash c_wasm/build.sh c_wasm/liltts_v76.wasm

# 3. Build single-file offline HTML bundles (1.63 MB lite / 8.45 MB full)
python3 scripts/build_offline_html.py

# 4. (Optional) Export int8-packed opset-17 ONNX graphs (encoder.onnx + decoder.onnx)
python3 scripts/export_onnx.py
```

---

## Repository Layout

```
src/liltts_nano/     Self-contained PyTorch model, Ukrainian G2P frontend, inference API & CLI
c_wasm/              Freestanding C99 + WASM SIMD (v128) engine (`liltts_v76.c`, `liltts_v76_slots.h`, `build.sh`)
scripts/             4-bit WASM weight packer, ONNX exporter, single-file offline HTML builder, v7.6 training script
web/                 Live 78 KB WASM SIMD web demo (`index.html`, `uk-frontend.js`)
```

---

## License

- **Code:** [Apache-2.0](LICENSE)
- **Pretrained weights ([skypro1111/liltts-nano](https://huggingface.co/skypro1111/liltts-nano)):** MIT
