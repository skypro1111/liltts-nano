# liltts-nano

[English](README.md) · 🌐 **Українська**

**Ультрамала українська модель синтезу мовлення (~1 МБ)** (`1,98 млн` параметрів разом із часовим вокодером 24 кГц): жіночий голос (`Siren`), **12 емоцій** із неперервним міксуванням (додатні й від'ємні ваги), сміх у тексті (`ха-ха-ха`) + чиста усміхнена мова, автоматичні й ручні наголоси (`´`), логічний акцент (`*слово*` + `AutoFocus`) і **власний 78 КБ C99 → WebAssembly SIMD (`v128`) рушій**, який працює **100% локально у браузері** без ONNX Runtime і без сервера — навіть як **один офлайн HTML-файл на `1,63 МБ`**!

- **Живе демо в браузері:** [HF Space (`skypro1111/liltts-nano`)](https://huggingface.co/spaces/skypro1111/liltts-nano)
- **Ваги моделі та офлайн HTML-файли:** [Hugging Face (`skypro1111/liltts-nano`)](https://huggingface.co/skypro1111/liltts-nano) (`MIT`)
- **Датасет:** [skypro1111/ukrainian_emotional_dataset](https://huggingface.co/datasets/skypro1111/ukrainian_emotional_dataset)
- **Велика модель (`liltts v2`, 16,8M, 2 голоси):** [github.com/skypro1111/liltts](https://github.com/skypro1111/liltts)

---

## Особливості `v7.6 Zero-Click True H+N`

- **`1,02 МБ` у 4-бітному пакуванні (`1 977 870` параметрів):** 4-шаровий RoPE-енкодер із `AutoFocus` → предиктор тривалостей `93.75 fps` → 4-кроковий Pitch+VUV Flow (Emotion CFG) → 6-шаровий Shuffle-ConvNeXt → трисмуговий часовий H+N вокодер 24 кГц.
- **0% iSTFT, 0% ConvTranspose1d, 0% Nearest, 0% Snake1d (нуль металевої пилки і нуль кліків на шепоті!):**
  - **Гармонічне ядро (`0–4,8 кГц`):** `Linear 4× + Int4Conv1d(k=9) + чистий SiLU` + 3 плавні гармоніки + 31-таповий ФНЧ Кайзера, плавно гейтований по `vuv_gate`.
  - **Середньочастотний zero-DC шейпер (`0,22–4,8 кГц`):** мультиплікативний формантний фільтр білого шуму без зсуву + ФСЧ Кайзера + 5-точкове згладжування mel на шепоті.
  - **Верхня смуга (`4,8–12 кГц`):** чистий стохастичний шумовий шейпер на 24 кГц через комплементарний ФВЧ Кайзера (`H_lp + H_hp ≡ 1.0`).
- **Власний `78 КБ` C99 → WASM SIMD рушій:** компілюється `zig cc -target wasm32-freestanding -O3 -msimd128`, без `libc`, без `11,2 МБ` ONNX Runtime, без Web Workers — завантажується за `< 0,1 с` і генерує **`~10×` швидше реального часу** (шепіт — до **`~40×`**!), у т.ч. на телефонах і вбудованому браузері Telegram.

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

## Збірка C99 → WASM SIMD рушія (78 КБ)

```bash
python3 scripts/pack_wasm_weights.py
bash c_wasm/build.sh c_wasm/liltts_v76.wasm
python3 scripts/build_offline_html.py
```

## Ліцензія

- **Код:** [Apache-2.0](LICENSE)
- **Ваги моделі:** MIT
