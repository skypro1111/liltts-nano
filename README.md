# liltts-nano

🌐 **English** · [Українська](README.uk.md)

**Ultra-compact ~1 MB end-to-end Ukrainian expressive Text-to-Speech** (`1.97M` total parameters including its 24 kHz time-domain vocoder) with **12 emotions**, continuous positive/negative emotion mixing, written laughter (`ха-ха-ха`), automatic + manual lexical stress (`´`), logical sentence stress (`*word*` + `AutoFocus`), and a **custom `67 KB` freestanding C99 → WebAssembly SIMD (`v128`) engine** that runs **100% locally in the browser** — and even as a **single `1.6 MB` offline HTML file** with zero internet and zero ONNX Runtime!

- **Live In-Browser Demo:** [Hugging Face Space (`skypro1111/liltts-nano`)](https://huggingface.co/spaces/skypro1111/liltts-nano)
- **Model Weights & Offline Bundles:** [Hugging Face (`skypro1111/liltts-nano`)](https://huggingface.co/skypro1111/liltts-nano) (`MIT`)
- **Dataset:** [skypro1111/ukrainian_emotional_dataset](https://huggingface.co/datasets/skypro1111/ukrainian_emotional_dataset)
- **Full-Size Sibling (`liltts v2`, 16.8M, 2 voices):** [github.com/skypro1111/liltts](https://github.com/skypro1111/liltts)

---

## Highlights (`v7.4 Dual-Band`)

- **`1.01 MB` packed 4-bit weights (`1,970,350` params):** Complete text-to-waveform model — RoPE Transformer Encoder (`AutoFocus` + 3-way focus regions) → 93.75 fps Duration Predictor → 4-step Pitch+VUV Flow (Emotion CFG) → 6-layer Shuffle-ConvNeXt Acoustic Mel Net → 24 kHz **Dual-Band Anti-Metallic Time-Domain Vocoder**.
- **0% iSTFT & 0% ConvTranspose1d:**
  - **Low-Band (`0–4.8 kHz`):** `Nearest 4× + Int4Conv1d(k=9)`, `Snake1d` only at low rates (`375/1500 Hz`), `SiLU` at `6/24 kHz` + 31-tap linear-phase Kaiser Low-Pass FIR (`-62 dB` stopband).
  - **High-Band (`4.8–12 kHz`):** Pure 24 kHz stochastic white-noise shaper through the exact complementary Kaiser High-Pass FIR (`H_lp + H_hp ≡ 1.000000`) for silky whispers and sibilants.
- **Custom `67 KB` Freestanding C99 → WASM SIMD Engine:** Compiled with `zig cc -target wasm32-freestanding -O3 -msimd128` — zero libc, zero ONNX Runtime (`11.2 MB` saved!), zero Web Workers, loads in `< 0.1 s`, runs at **~11× real-time** in Chrome/Safari/Firefox and mobile/Telegram in-app browsers.
- **Single-File Offline HTML:** Pack the entire `67 KB` WASM engine + `1.08 MB` 4-bit weights + Ukrainian phonemizer into one standalone **`1.61 MB` `.html` file** (`8.42 MB` with the full Ukrainian auto-stress dictionary embedded) that opens directly via `file://` with zero internet.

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

## Build the 67 KB C99 → WASM SIMD Engine & Offline HTML

Requires [`zig`](https://ziglang.org/) (tested with Zig 0.13+/0.14+):

```bash
# 1. Pack 4-bit weights + generate C99 slot header from PyTorch checkpoint
python3 scripts/pack_wasm_weights.py --checkpoint liltts-nano.pt --out-dir c_wasm

# 2. Compile 67 KB freestanding C99 -> WASM SIMD (v128) binary
bash c_wasm/build.sh c_wasm/liltts_v74.wasm

# 3. Build single-file offline HTML bundles (1.6 MB lite / 8.4 MB full)
python3 scripts/build_offline_html.py

# 4. (Optional) Export int8-packed opset-17 ONNX graphs (encoder.onnx + decoder.onnx)
python3 scripts/export_onnx.py --checkpoint liltts-nano.pt --out-dir onnx_out
```

---

## Repository Layout

```
src/liltts_nano/     Self-contained PyTorch model, Ukrainian G2P frontend, inference API & CLI
c_wasm/              Freestanding C99 + WASM SIMD (v128) engine (`liltts_v74.c`, `build.sh`)
scripts/             4-bit WASM weight packer, ONNX exporter, single-file offline HTML builder, training script
web/                 Live 67 KB WASM SIMD web demo (`index.html`, `uk-frontend.js`)
```

---

## License

- **Code:** [Apache-2.0](LICENSE)
- **Pretrained weights ([skypro1111/liltts-nano](https://huggingface.co/skypro1111/liltts-nano)):** MIT
