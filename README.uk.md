# liltts-nano

[English](README.md) · 🌐 **Українська**

**Ультрамала українська модель синтезу мовлення (~1 МБ)** (`1,97 млн` параметрів разом із часовим вокодером 24 кГц): жіночий голос (`Siren`), **12 емоцій** із неперервним міксуванням (додатні й від'ємні ваги), сміх у тексті (`ха-ха-ха`), автоматичні й ручні наголоси (`´`), логічний акцент (`*слово*` + `AutoFocus`) і **власний 67 КБ C99 → WebAssembly SIMD (`v128`) рушій**, який працює **100% локально у браузері** без ONNX Runtime і без сервера — навіть як **один офлайн HTML-файл на `1,6 МБ`**!

- **Живе демо в браузері:** [HF Space (`skypro1111/liltts-nano`)](https://huggingface.co/spaces/skypro1111/liltts-nano)
- **Ваги моделі та офлайн HTML-файли:** [Hugging Face (`skypro1111/liltts-nano`)](https://huggingface.co/skypro1111/liltts-nano) (`MIT`)
- **Датасет:** [skypro1111/ukrainian_emotional_dataset](https://huggingface.co/datasets/skypro1111/ukrainian_emotional_dataset)
- **Велика модель (`liltts v2`, 16,8M, 2 голоси):** [github.com/skypro1111/liltts](https://github.com/skypro1111/liltts)

---

## Особливості `v7.4 Dual-Band`

- **`1,01 МБ` у 4-бітному пакуванні (`1 970 350` параметрів):** 4-шаровий RoPE-енкодер із `AutoFocus` → предиктор тривалостей `93.75 fps` → 4-кроковий Pitch+VUV Flow (Emotion CFG) → 6-шаровий Shuffle-ConvNeXt → двосмуговий часовий вокодер 24 кГц.
- **0% iSTFT і 0% ConvTranspose1d:**
  - **Нижня смуга (`0–4,8 кГц`):** `Nearest 4× + Int4Conv1d(k=9)`, `Snake1d` лише на низьких частотах (`375/1500 Гц`), `SiLU` на `6/24 кГц` + 31-таповий лінійно-фазовий ФНЧ Кайзера (`-62 дБ`).
  - **Верхня смуга (`4,8–12 кГц`):** чистий стохастичний шумовий шейпер на 24 кГц через комплементарний ФВЧ Кайзера (`H_lp + H_hp ≡ 1.0`) — повітряний шепіт і чисті шиплячі без металевого призвуку.
- **Власний `67 КБ` C99 → WASM SIMD рушій:** компілюється `zig cc -target wasm32-freestanding -O3 -msimd128`, без `libc`, без `11,2 МБ` ONNX Runtime, без Web Workers — завантажується за `< 0,1 с` і генерує **`~11×` швидше реального часу** (у т.ч. на телефонах і вбудованому браузері Telegram).

---

## Швидкий старт (Python)

```bash
git clone https://github.com/skypro1111/liltts-nano && cd liltts-nano
pip install -e ".[stress]"

# Автоматично завантажить liltts-nano.pt з Hugging Face Hub:
liltts-nano speak --text "Привіт! Я ультрамала українська модель на один мегабайт." --output hello.wav
liltts-nano speak --text "Тихо, нікому не кажи, це наша маленька таємниця." --style whispers --output whisper.wav
liltts-nano speak --text "Ми це зробили, це справжній прорив!" --style "happy:0.7,excited:0.7" --output mix.wav
liltts-nano speak --text "*Я* цього тобі не казала — запитай у нього!" --output focus.wav
liltts-nano speak --text "Ха-ха-ха! Це найсмішніша історія за весь тиждень!" --style laughing --output laugh.wav
```

## Збірка C99 → WASM SIMD рушія (67 КБ)

```bash
python3 scripts/pack_wasm_weights.py --checkpoint liltts-nano.pt --out-dir c_wasm
bash c_wasm/build.sh c_wasm/liltts_v74.wasm
python3 scripts/build_offline_html.py
```

## Ліцензія

- **Код:** [Apache-2.0](LICENSE)
- **Ваги моделі:** MIT
