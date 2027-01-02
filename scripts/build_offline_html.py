"""Build 100% self-contained single-file offline HTML (`liltts-nano v7`) powered by our own
54 KB freestanding C99 + WASM SIMD (`v128`) engine!

ZERO ONNX Runtime (54 KB vs 11.2 MB!), ZERO Web Worker, ZERO fetch(), ZERO internet!
  - `liltts-nano/offline/liltts-nano-wasm-lite.html` (~1.53 MB!) — instant load (~15 ms), ~20-25x real-time!
  - `liltts-nano/offline/liltts-nano-wasm-full.html` (~8.35 MB!) — same + embedded Ukrainian stress dictionary!
"""

import base64
import json
import os


def build_wasm_html(meta: dict, wasm_b64: str, weights_b64: str, uk_js: str, stress_b64: str | None) -> str:
    has_dict = stress_b64 is not None
    badge = "v7.6 Zero-Click H+N Offline WASM (78 КБ) · автонаголос" if has_dict else "v7.6 Zero-Click H+N Offline WASM (78 КБ) · 1,7 МБ"
    note = (
        "Повна автономна версія <strong>v7.6 Zero-Click H+N</strong> на власному <strong>78 КБ C99→WASM SIMD</strong> рушії з вбудованим словником українських наголосів. Працює без інтернету, без ONNX Runtime і без сервера."
        if has_dict else
        "Ультракомпактна автономна версія <strong>v7.6 Zero-Click H+N</strong> (<strong>~1,7 МБ</strong>) на власному <strong>78 КБ C99→WASM SIMD</strong> рушії (0% ONNX Runtime, 0% інтернету). Для багатоскладових слів ставте наголос кнопкою «´ наголос»."
    )
    stress_line = f'const STRESS_GZ_B64 = "{stress_b64}";' if has_dict else "const STRESS_GZ_B64 = null;"

    return f"""<!doctype html>
<html lang="uk">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1">
<title>liltts-nano — Автономний український TTS (78 КБ WASM SIMD)</title>
<style>
:root {{
  color-scheme: light dark;
  --page: #eef1f5; --surface: #ffffff; --field: #e8ecf2; --line: #d2d8e1; --edge: #77818f;
  --ink: #12161c; --muted: #525c6b; --accent: #2a44c7; --accent-deep: #1e339c; --on-accent: #ffffff;
  --good: #17734a; --shade: rgba(20, 30, 50, 0.13);
  --sans: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --mono: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
}}
@media (prefers-color-scheme: dark) {{
  :root {{
    --page: #0f1216; --surface: #181c23; --field: #232935; --line: #2e3642; --edge: #808a99;
    --ink: #e8ecf2; --muted: #a3acba; --accent: #9fb2ff; --accent-deep: #bcc9ff; --on-accent: #0c1433;
    --good: #6fd3a3; --shade: rgba(0, 0, 0, 0.45);
  }}
}}
*, *::before, *::after {{ box-sizing: border-box; }}
[hidden] {{ display: none !important; }}
body {{ margin: 0; background: var(--page); color: var(--ink); font: 16px/1.5 var(--sans); -webkit-text-size-adjust: 100%; }}
button, input, textarea {{ font: inherit; color: inherit; }}
button {{ cursor: pointer; }}
button:disabled {{ cursor: default; }}
.page {{ max-width: 44rem; margin: 0 auto; padding: clamp(1.2rem, 4vw, 3rem) clamp(0.85rem, 3.5vw, 1.4rem) 3rem; }}
.intro-top {{ display: flex; flex-wrap: wrap; align-items: center; gap: 0.6rem; margin-bottom: 0.8rem; }}
.intro svg {{ display: block; width: 2.2rem; height: 1.55rem; color: var(--ink); }}
.badge {{ display: inline-flex; align-items: center; padding: 0.16rem 0.58rem; border-radius: 999px; background: var(--field); box-shadow: inset 0 0 0 1px var(--line); font: 600 0.76rem var(--mono); }}
h1 {{ margin: 0; font: 750 clamp(1.55rem, 5vw, 2.35rem)/1.12 var(--sans); letter-spacing: -0.03em; }}
h1 span {{ font-size: 0.62em; font-weight: 300; color: var(--muted); white-space: nowrap; }}
.intro p {{ margin: 0.75rem 0 0; color: var(--muted); font-size: 0.94rem; }}
.intro strong {{ color: var(--ink); font-weight: 600; }}
.card, .result {{ background: var(--surface); border-radius: 12px; box-shadow: 0 1px 2px var(--shade), 0 14px 32px -18px var(--shade); }}
.card {{ margin-top: 1.35rem; padding: 1.1rem; }}
textarea {{ display: block; width: 100%; min-height: 8.5rem; padding: 0.85rem 0.95rem; border: 0; border-radius: 8px; background: var(--field); font-size: 1.06rem; line-height: 1.5; resize: vertical; }}
.helper {{ display: flex; flex-wrap: wrap; align-items: center; gap: 0.45rem 0.6rem; margin-top: 0.65rem; }}
.helper span {{ flex: 1 1 14rem; font-size: 0.82rem; color: var(--muted); }}
.row {{ display: flex; flex-wrap: wrap; gap: 0.35rem; margin-top: 1rem; }}
.row > span {{ flex: 0 0 100%; margin-bottom: 0.1rem; font-size: 0.78rem; font-weight: 600; color: var(--muted); }}
.row > button, #mark, #focus-btn, #mix-toggle, .mix-presets > button, .mix-remove {{
  display: inline-flex; align-items: center; gap: 0.45rem; min-height: 2.3rem; padding: 0 0.75rem;
  border: 0; border-radius: 6px; background: transparent; box-shadow: inset 0 0 0 1px var(--line);
  font-size: 0.9rem; white-space: nowrap;
}}
#mark, #focus-btn, #mix-toggle {{ box-shadow: inset 0 0 0 1px var(--edge); font-size: 0.86rem; }}
.row > button[aria-pressed] {{ background: var(--field); box-shadow: none; }}
.row > button[aria-pressed]::before {{ content: ""; width: 0.46rem; height: 0.46rem; border: 1.5px solid currentColor; border-radius: 2px; opacity: 0.5; }}
.row > button[aria-pressed="true"] {{ background: var(--surface); box-shadow: inset 0 0 0 2px var(--ink); }}
.row > button[aria-pressed="true"]::before {{ background: currentColor; opacity: 1; }}
.mix-bar {{ display: flex; flex-wrap: wrap; align-items: center; gap: 0.5rem 0.8rem; margin-top: 0.7rem; }}
.mix-bar span {{ flex: 1 1 14rem; font-size: 0.82rem; color: var(--muted); }}
.mix {{ display: flex; flex-direction: column; gap: 0.6rem; margin-top: 0.6rem; padding: 0.7rem 0.8rem; border-radius: 6px; box-shadow: inset 0 0 0 1px var(--line); }}
.mix-presets {{ display: flex; flex-wrap: wrap; gap: 0.35rem; }}
.mix-presets > button {{ min-height: 1.9rem; padding: 0 0.6rem; font-size: 0.82rem; background: var(--field); box-shadow: none; }}
.mix-row {{ display: grid; grid-template-columns: 7rem minmax(5rem, 1fr) 3rem auto; align-items: center; gap: 0.45rem; }}
.mix-row label {{ font-size: 0.86rem; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
.mix-row input {{ width: 100%; accent-color: var(--ink); }}
.mix-row output {{ text-align: right; font: 0.82rem var(--mono); color: var(--muted); }}
.mix-remove {{ min-height: 1.8rem; padding: 0 0.5rem; }}
.controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 0.8rem 1.4rem; margin: 1.1rem -1.1rem -1.1rem; padding: 0.9rem 1.1rem 1.05rem; border-top: 1px solid var(--line); }}
.slider {{ display: grid; grid-template-columns: 1fr auto; align-items: baseline; flex: 1 1 10rem; max-width: 15rem; }}
.slider label {{ font-size: 0.78rem; font-weight: 600; color: var(--muted); }}
.slider output {{ font: 0.82rem var(--mono); color: var(--muted); }}
.slider input {{ grid-column: 1 / -1; width: 100%; height: 2rem; margin: 0; accent-color: var(--ink); }}
#speak {{ min-width: 9.5rem; min-height: 2.9rem; margin-left: auto; padding: 0 1.4rem; border: 0; border-radius: 8px; background: var(--accent); color: var(--on-accent); font-size: 1rem; font-weight: 650; }}
#speak:disabled {{ background: var(--field); color: var(--muted); }}
.state {{ margin-top: 0.9rem; padding: 0 0.2rem; }}
#status {{ min-height: 1.4em; margin: 0; font-size: 0.92rem; }}
.track {{ display: block; height: 4px; overflow: hidden; border-radius: 2px; background: var(--line); margin-top: 0.45rem; }}
.track > * {{ display: block; width: 0; height: 100%; background: var(--accent); transition: width 0.15s; }}
.result {{ margin-top: 1.15rem; padding: 1rem 1.1rem 0.85rem; }}
.playback {{ display: flex; flex-wrap: wrap; align-items: center; gap: 0.5rem 1rem; }}
audio {{ flex: 1 1 16rem; min-width: 0; width: 100%; height: 2.5rem; }}
#download {{ color: var(--ink); font-size: 0.92rem; text-decoration: underline; }}
dl {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.7rem 1rem; margin: 0.9rem 0 0; }}
dt {{ font-size: 0.74rem; font-weight: 600; color: var(--muted); }}
dd {{ margin: 0.12rem 0 0; font: 0.88rem var(--mono); }}
details {{ margin-top: 0.7rem; }}
summary {{ font-size: 0.85rem; color: var(--muted); cursor: pointer; }}
pre {{ max-height: 12rem; margin: 0.3rem 0 0; padding: 0.75rem; overflow: auto; border-radius: 8px; background: var(--field); font: 0.8rem/1.6 var(--mono); white-space: pre-wrap; }}
footer {{ margin-top: 1.5rem; font-size: 0.84rem; color: var(--muted); }}
code {{ padding: 0.1em 0.32em; border-radius: 4px; background: var(--surface); box-shadow: 0 0 0 1px var(--line); color: var(--ink); font: 0.9em var(--mono); }}
@media (max-width: 40rem) {{
  .slider {{ flex-basis: 100%; max-width: none; }}
  #speak {{ flex: 1 0 100%; margin-left: 0; }}
  dl {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
}}
</style>
<script>
window.onerror = function(msg, src, line) {{
  var el = document.getElementById("status");
  if (el) el.textContent = "Помилка JS (рядок " + line + "): " + msg;
}};
</script>
</head>
<body>
<main class="page">
  <header class="intro">
    <div class="intro-top">
      <svg viewBox="0 0 30 21" aria-hidden="true" fill="currentColor"><rect x="0" y="7.5" width="3" height="6"/><rect x="6.75" y="3" width="3" height="15"/><rect x="13.5" y="5.5" width="3" height="10"/><rect x="20.25" y="0" width="3" height="21"/><rect x="27" y="7.5" width="3" height="6"/></svg>
      <span class="badge">{badge}</span>
    </div>
    <h1>liltts-nano <span>офлайн WASM SIMD</span></h1>
    <p>{note}</p>
  </header>

  <section class="card">
    <textarea id="text" spellcheck="false" lang="uk" aria-label="Текст для озвучення">Приві́т! Я працю́ю у вла́сному п'ятдесятикілоба́йтному ва́см-рушії́ прямо у цьо́му фа́йлі — взагалі́ без інтерне́ту!</textarea>
    <div class="helper">
      <button type="button" id="mark">´ наголос</button>
      <button type="button" id="focus-btn">*фокус*</button>
      <span>Ставте <code>´</code> після наголошеної голосної, а <code>*слово*</code> для логічного акценту.</span>
    </div>
    <div class="row" id="examples"><span>Приклади</span></div>
    <div class="row" id="styles"><span>Емоція</span></div>
    <div class="mix-bar">
      <button type="button" id="mix-toggle" aria-expanded="false">мікс емоцій</button>
      <span>Комбінуйте кілька емоцій з різною вагою.</span>
    </div>
    <div class="mix" id="mix-panel" hidden>
      <div class="mix-presets" id="mix-presets"></div>
      <div id="mix-rows"></div>
    </div>
    <div class="controls">
      <div class="slider">
        <label for="strength">Сила емоції</label>
        <output id="strength-value">1.00</output>
        <input type="range" id="strength" min="0" max="2" step="0.25" value="1" disabled>
      </div>
      <div class="slider">
        <label for="speed">Темп</label>
        <output id="speed-value">1.00</output>
        <input type="range" id="speed" min="0.7" max="1.4" step="0.05" value="1">
      </div>
      <button type="button" id="speak" disabled>Озвучити</button>
    </div>
  </section>

  <div class="state">
    <p id="status">Запускаю WASM SIMD рушій…</p>
    <div class="track" id="bar" hidden><span></span></div>
  </div>

  <section class="result" id="result" hidden>
    <div class="playback">
      <audio id="audio" controls playsinline></audio>
      <a id="download" download="liltts-nano.wav">Завантажити WAV</a>
    </div>
    <dl>
      <div><dt>Аудіо</dt><dd id="m-audio">–</dd></div>
      <div><dt>Час генерації</dt><dd id="m-time">–</dd></div>
      <div><dt>Швидкість</dt><dd id="m-speed">–</dd></div>
      <div><dt>Емоція</dt><dd id="m-style">–</dd></div>
    </dl>
    <details>
      <summary>Фонеми</summary>
      <pre id="phonemes"></pre>
    </details>
  </section>

  <footer>
    <p><code>liltts-nano v7</code> · 1,93M параметрів (1,06 МБ 4-біт) + 54 КБ власний C99→WASM SIMD рушій · 0% зовнішніх запитів · Apache 2.0.</p>
  </footer>
</main>

<script>
{uk_js}
</script>
<script>
const MODEL_META = {json.dumps(meta, ensure_ascii=False)};
const WASM_B64 = "{wasm_b64}";
const WEIGHTS_B64 = "{weights_b64}";
{stress_line}
</script>
<script>
(() => {{
"use strict";

const SR = 24000;
const EXAMPLES = [
  ["Привітання", "Приві́т! Я працю́ю у вла́сному п'ятдесятикілоба́йтному ва́см-рушії́ прямо у цьо́му фа́йлі — взагалі́ без інтерне́ту!", null],
  ["Шепіт", "Ти́хо, ніко́му не кажи́, це на́ша мале́нька таємни́ця.", "whispers"],
  ["Злість", "Я вже три́чі тобі́ каза́ла, що так роби́ти не мо́жна!", "angry"],
  ["Радість", "Ура́, нам наре́шті пого́дили відпу́стку! За́втра ї́демо до мо́ря!", "happy"],
  ["Сміх", "Ха-ха-ха! Це найсмішні́ша істо́рія за весь ти́ждень!", "laughing"],
  ["Та ти шо?!", "Та ти шо?! Воно́ пра́вда працю́є без інтерне́ту у п'ятдесятикілоба́йтному ва́смі?!", "surprised"],
  ["Сум", "На жаль, нам доведе́ться попроща́тися на до́вгий час.", "sad"],
  ["Крик", "Стій! Поверни́ся нега́йно, ти забу́в ключі́!", "shouting"],
  ["За́мок / замо́к", "За́мок на горі́ зачини́ли на нови́й замо́к.", null],
  ["Фокус", "*Я* цьо́го тобі́ не каза́ла — запита́й у ньо́го!", null],
];
const NO_STYLE = "без емоції";
const STYLES = [
  ["happy", "радість"], ["excited", "захват"], ["laughing", "сміх"], ["surprised", "подив"],
  ["curious", "цікавість"], ["thoughtful", "задума"], ["sad", "сум"], ["annoyed", "роздратування"],
  ["angry", "злість"], ["shouting", "крик"], ["sarcastic", "сарказм"], ["whispers", "шепіт"],
];
const MIX_PRESETS = [
  ["злість + шепіт", {{ angry: 0.9, whispers: 0.8 }}, 1.2],
  ["ніжний шепіт", {{ happy: 0.7, whispers: 0.7 }}, 1.2],
  ["радість + захват", {{ happy: 0.7, excited: 0.7 }}, 1.2],
];
const ACUTE = "́";
const at = (id) => document.getElementById(id);
const text = at("text"), speakBtn = at("speak"), strength = at("strength"), speed = at("speed");
const statusLine = at("status"), bar = at("bar"), audioEl = at("audio"), dlEl = at("download");

let wasmEx = null;
let ready = false, busy = false, clipUrl = null;
let styleTag = null, mixMode = false;
const symToId = new Map(MODEL_META.vocab.map((s, i) => [s, i]));
const styleIds = new Map(MODEL_META.styles.map((t, i) => [t, i]));
const whisperIdx = MODEL_META.styles.indexOf("whispers");
const mixWeights = new Map();

function b64ToBytes(b64) {{
  const bin = atob(b64);
  const n = bin.length;
  const out = new Uint8Array(n);
  for (let i = 0; i < n; i++) out[i] = bin.charCodeAt(i);
  return out;
}}

function show(msg, prog) {{
  statusLine.textContent = msg;
  bar.hidden = prog === undefined;
  if (prog !== undefined) bar.firstElementChild.style.width = Math.round(prog * 100) + "%";
}}
function pill(label, fn) {{
  const b = document.createElement("button"); b.type = "button"; b.textContent = label; b.onclick = fn; return b;
}}
function press(btns, chosen) {{
  for (const b of btns) b.setAttribute("aria-pressed", b === chosen ? "true" : "false");
}}
const styleLabel = (tag) => (STYLES.find(([k]) => k === tag) || [tag, tag])[1];
const fmtW = (v) => (v >= 0 ? `+${{v.toFixed(1)}}` : `−${{Math.abs(v).toFixed(1)}}`);

const plainBtn = pill(NO_STYLE, () => chooseStyle(null));
const styleBtns = STYLES.map(([tag, label]) => {{
  const b = pill(label, () => chooseStyle(tag)); b.dataset.tag = tag; return b;
}});
for (const b of [plainBtn, ...styleBtns]) at("styles").append(b);

const mixRows = new Map();
for (const [tag, label] of STYLES) {{
  const row = document.createElement("div"); row.className = "mix-row"; row.hidden = true;
  const lb = document.createElement("label"); lb.textContent = label;
  const sl = document.createElement("input"); sl.type = "range"; sl.min = "-1"; sl.max = "1"; sl.step = "0.1"; sl.value = "1";
  const out = document.createElement("output"); out.textContent = "+1.0";
  sl.oninput = () => {{ const v = Number(sl.value); mixWeights.set(tag, v); out.textContent = fmtW(v); }};
  const rm = pill("×", () => {{ mixWeights.delete(tag); renderMix(); }}); rm.className = "mix-remove";
  row.append(lb, sl, out, rm); at("mix-rows").append(row);
  mixRows.set(tag, {{ row, sl, out }});
}}
function renderMix() {{
  if (!mixMode) return;
  plainBtn.setAttribute("aria-pressed", mixWeights.size === 0 ? "true" : "false");
  for (const b of styleBtns) b.setAttribute("aria-pressed", mixWeights.has(b.dataset.tag) ? "true" : "false");
  for (const [tag, it] of mixRows) {{
    const on = mixWeights.has(tag); it.row.hidden = !on;
    if (on) {{ const v = mixWeights.get(tag); it.sl.value = String(v); it.out.textContent = fmtW(v); }}
  }}
  strength.disabled = mixWeights.size === 0;
}}
function setMixMode(on) {{
  mixMode = Boolean(on);
  at("mix-panel").hidden = !mixMode;
  at("mix-toggle").setAttribute("aria-expanded", String(mixMode));
  if (mixMode) {{ if (mixWeights.size === 0 && styleTag) mixWeights.set(styleTag, 1); renderMix(); }}
  else {{ const first = Array.from(mixWeights.keys())[0] || null; mixWeights.clear(); chooseStyle(first); }}
}}
at("mix-toggle").onclick = () => setMixMode(!mixMode);
for (const [label, wts, lvl] of MIX_PRESETS) {{
  at("mix-presets").append(pill(label, () => {{
    mixWeights.clear();
    for (const [k, v] of Object.entries(wts)) mixWeights.set(k, v);
    strength.value = String(lvl); at("strength-value").textContent = lvl.toFixed(2);
    setMixMode(true);
  }}));
}}
function chooseStyle(tag) {{
  if (mixMode) {{
    if (tag === null) mixWeights.clear();
    else if (mixWeights.has(tag)) mixWeights.delete(tag);
    else mixWeights.set(tag, 1);
    renderMix(); return;
  }}
  styleTag = tag && styleIds.has(tag) ? tag : null;
  strength.disabled = styleTag === null;
  const idx = STYLES.findIndex(([k]) => k === styleTag);
  press([plainBtn, ...styleBtns], idx < 0 ? plainBtn : styleBtns[idx]);
}}
chooseStyle(null);

for (const [label, ex, tag] of EXAMPLES) {{
  at("examples").append(pill(label, () => {{
    text.value = ex; if (mixMode) setMixMode(false); chooseStyle(tag); text.focus();
  }}));
}}
at("mark").onclick = () => {{ text.setRangeText(ACUTE, text.selectionStart, text.selectionEnd, "end"); text.focus(); }};
at("focus-btn").onclick = () => {{
  const s = text.selectionStart, e = text.selectionEnd, sel = text.value.slice(s, e);
  text.setRangeText("*" + sel + "*", s, e, "end");
  if (!sel) text.selectionStart = text.selectionEnd = s + 1;
  text.focus();
}};
strength.oninput = () => {{ at("strength-value").textContent = Number(strength.value).toFixed(2); }};
speed.oninput = () => {{ at("speed-value").textContent = Number(speed.value).toFixed(2); }};

// --- Sentence splitting & tag parsing (ZERO regex lookbehind + preserves laughter inside sentence!) ---
const squeezed = (s) => s.replace(/\\s+/g, "");
const CAP_OR_NUM = /^[A-ZА-ЯІЇЄҐ0-9]/;
const LAUGH_WORD = /^х[ае]?(?:-х[ае]?)*$/i;
function isLaughter(sentence) {{
  const words = sentence.split(" ").map((w) => w.replace(/^[^A-Za-zА-Яа-яІіЇїЄєҐґ]+|[^A-Za-zА-Яа-яІіЇїЄєҐґ]+$/g, "")).filter(Boolean);
  return words.length > 0 && words.every((w) => LAUGH_WORD.test(w));
}}
function splitSentences(raw) {{
  const cleaned = raw.replace(/\\s+/g, " ").trim();
  if (!cleaned) return [];
  const tailStripped = cleaned.replace(/["'”’\\)\\]»*]+$/g, "");
  const closed = /[.!?…,;:]$/.test(tailStripped) ? cleaned : cleaned + ".";
  const words = closed.split(" ");
  const rawSents = []; let cur = [];
  for (let i = 0; i < words.length; i++) {{
    cur.push(words[i]);
    const wClean = words[i].replace(/["'”’\\)\\]»*]+$/g, "");
    const endsSent = /[.!?…]$/.test(wClean);
    const nextW = i + 1 < words.length ? words[i + 1].replace(/^["'(\\[]*\\*?/, "") : "";
    if (endsSent && (i + 1 === words.length || CAP_OR_NUM.test(nextW))) {{
      const s = cur.join(" ").trim();
      if (/[A-Za-zА-Яа-яІіЇїЄєҐґ0-9]/.test(s)) rawSents.push(s);
      cur = [];
    }}
  }}
  if (cur.length) {{
    const s = cur.join(" ").trim();
    if (/[A-Za-zА-Яа-яІіЇїЄєҐґ0-9]/.test(s)) rawSents.push(s);
  }}
  const results = [];
  let prefix = "", joinNext = false;
  for (const s of rawSents) {{
    if (isLaughter(s)) {{
      if (results.length) {{ results[results.length - 1] += " " + s; joinNext = true; }}
      else {{ prefix = prefix ? prefix + " " + s : s; }}
    }} else if (joinNext) {{
      results[results.length - 1] += " " + s; joinNext = false;
    }} else {{
      results.push(prefix ? prefix + " " + s : s); prefix = "";
    }}
  }}
  return results.length || !prefix ? results : [prefix];
}}
function parseTags(raw) {{
  const speedChanges = [], focusChanges = [], stack = [1];
  let plain = "", seen = 0, inFocus = false, last = 0, m;
  const re = /\\[(?:speed=([0-9]*\\.?[0-9]+)|(\\/speed))\\]|\\*/giu;
  while ((m = re.exec(raw)) !== null) {{
    const btw = raw.slice(last, m.index); plain += btw; seen += squeezed(btw).length; last = m.index + m[0].length;
    if (m[0] === "*") {{ inFocus = !inFocus; focusChanges.push([seen, inFocus ? 1 : 0]); }}
    else if (m[2]) {{ if (stack.length > 1) stack.pop(); speedChanges.push([seen, stack[stack.length - 1]]); }}
    else {{ const f = Math.min(4, Math.max(0.25, Number(m[1]) || 1)); stack.push(f); speedChanges.push([seen, f]); }}
  }}
  return {{ plain: plain + raw.slice(last), speedChanges, focusChanges }};
}}
function buildUtterance(piece, first, speedChanges, focusChanges) {{
  const stop = first + squeezed(piece).length;
  const events = [];
  let sp0 = 1, fo0 = 0;
  for (const [atPos, v] of speedChanges) {{ if (atPos <= first) sp0 = v; else if (atPos < stop) events.push({{ at: atPos - first, k: "s", v }}); }}
  for (const [atPos, v] of focusChanges) {{ if (atPos <= first) fo0 = v; else if (atPos < stop) events.push({{ at: atPos - first, k: "f", v }}); }}
  events.sort((a, b) => a.at - b.at);
  let marked = "", cnt = 0, ni = 0; const markEv = [];
  for (const ch of piece) {{
    if (!/\\s/.test(ch)) {{
      while (ni < events.length && events[ni].at === cnt) {{ marked += UkFrontend.MARK; markEv.push(events[ni]); ni++; }}
      cnt++;
    }}
    marked += ch;
  }}
  let ph;
  try {{ ph = UkFrontend.phonemize(marked); }} catch (e) {{ return null; }}
  const Lraw = ph.symbols.length;
  const rSp = new Float32Array(Lraw).fill(sp0), rFo = new Float32Array(Lraw).fill(fo0);
  let cSp = sp0, cFo = fo0, ei = 0;
  const marks = ph.marks || [];
  for (let i = 0; i < Lraw; i++) {{
    while (ei < marks.length && marks[ei] <= i) {{ if (markEv[ei].k === "s") cSp = markEv[ei].v; else cFo = markEv[ei].v; ei++; }}
    rSp[i] = cSp; rFo[i] = cFo;
  }}
  const ids = [], stress = [], focus = [], factors = [], syms = [];
  const spId = MODEL_META.spId;
  for (let i = 0; i < Lraw; i++) {{
    const sym = ph.symbols[i];
    let tid = symToId.get(sym);
    if (tid === undefined) {{
      const base = sym.replace(/[ːʲ]+$/u, "");
      if (base && symToId.has(base)) tid = symToId.get(base);
    }}
    if (tid === undefined) continue;
    if (tid === spId && ids.length > 0 && ids[ids.length - 1] === spId) continue;
    const isSpec = sym === "<bos>" || sym === "<eos>" || sym === "<sp>" || /^[.,!?:—…]$/.test(sym);
    ids.push(tid); stress.push(ph.stress[i] ? 1 : 0); focus.push(isSpec ? 0 : rFo[i]); factors.push(rSp[i]); syms.push(sym);
  }}
  const t = piece.trim().replace(/["'»”)*]+$/g, "");
  const isQ = (t.endsWith("?") || t.endsWith("?!") || t.endsWith("!?")) ? 1 : 0;
  const isE = (t.endsWith("!") || t.endsWith("?!") || t.endsWith("!?")) ? 1 : 0;
  return {{ ids, stress, focus, factors, symbols: syms, isQ, isE }};
}}

function runWasmUtterance(utt, emoVec, globalSpeed, seed) {{
  const L = Math.min(utt.ids.length, 512);
  let mem32 = new Int32Array(wasmEx.memory.buffer);
  let memF = new Float32Array(wasmEx.memory.buffer);
  const pTok = wasmEx.wasm_ptr_toks() >> 2;
  const pStr = wasmEx.wasm_ptr_stress() >> 2;
  const pFoc = wasmEx.wasm_ptr_focus() >> 2;
  const pFac = wasmEx.wasm_ptr_factors() >> 2;
  const pEmo = wasmEx.wasm_ptr_emo() >> 2;
  for (let i = 0; i < L; i++) {{
    mem32[pTok + i] = utt.ids[i];
    mem32[pStr + i] = utt.stress[i];
    memF[pFoc + i] = utt.focus[i];
    memF[pFac + i] = utt.factors[i];
  }}
  for (let i = 0; i < emoVec.length; i++) memF[pEmo + i] = emoVec[i];

  const outPtr = wasmEx.wasm_synthesize(L, utt.isQ, utt.isE, globalSpeed, whisperIdx, seed >>> 0);
  const outLen = wasmEx.wasm_get_out_len();
  // Re-view buffer AFTER wasm_synthesize in case memory.grow happened!
  const view = new Float32Array(wasmEx.memory.buffer, outPtr, outLen);
  return Float32Array.from(view);
}}

function encodeWavBytes(samples, rate) {{
  const buf = new ArrayBuffer(44 + 2 * samples.length);
  const v = new DataView(buf);
  const w4 = (o, s) => {{ for (let i = 0; i < 4; i++) v.setUint8(o + i, s.charCodeAt(i)); }};
  w4(0, "RIFF"); v.setUint32(4, 36 + 2 * samples.length, true); w4(8, "WAVE");
  w4(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, rate, true); v.setUint32(28, 2 * rate, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  w4(36, "data"); v.setUint32(40, 2 * samples.length, true);
  let peak = 0;
  for (let i = 0; i < samples.length; i++) peak = Math.max(peak, Math.abs(samples[i]));
  const gain = peak > 0.99 ? 0.99 / peak : 1.0;
  for (let i = 0; i < samples.length; i++) {{
    const x = Math.max(-1, Math.min(1, samples[i] * gain));
    v.setInt16(44 + 2 * i, Math.trunc(x * 32767), true);
  }}
  return new Uint8Array(buf);
}}

function bytesToDataUrlWav(bytes) {{
  let bin = "";
  for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  return "data:audio/wav;base64," + btoa(bin);
}}

async function synthesize() {{
  if (!ready || busy) return;
  const raw = text.value.trim();
  if (!raw) return;
  busy = true; speakBtn.disabled = true;
  const t0 = performance.now();
  try {{
    const {{ plain, speedChanges, focusChanges }} = parseTags(raw);
    const sentences = splitSentences(plain);
    const flat = squeezed(plain);
    const emoVec = new Float32Array(MODEL_META.styles.length);
    const strVal = Number(strength.value);
    let reqStyle = NO_STYLE;
    if (mixMode && mixWeights.size > 0) {{
      const parts = [];
      for (const [k, v] of mixWeights) {{
        if (styleIds.has(k) && Math.abs(v) > 1e-6) {{ emoVec[styleIds.get(k)] = v * strVal; parts.push(`${{styleLabel(k)}} ${{fmtW(v)}}`); }}
      }}
      if (parts.length) reqStyle = parts.join(", ");
    }} else if (styleTag && styleIds.has(styleTag)) {{
      emoVec[styleIds.get(styleTag)] = strVal;
      reqStyle = styleLabel(styleTag);
    }}

    const laughIdx = styleIds.has("laughing") ? styleIds.get("laughing") : -1;
    const happyIdx = styleIds.has("happy") ? styleIds.get("happy") : -1;
    const hasWrittenLaugh = (s) => /(?:^|[\\s,!.?;:—(«"'])(?:х[ае]?(?:-х[ае]?)+|хаха+|хехе+)/i.test(s);

    const chunks = [], phLines = [];
    let after = 0;
    for (let i = 0; i < sentences.length; i++) {{
      show(`Озвучую речення ${{i + 1}}/${{sentences.length}}…`, i / Math.max(sentences.length, 1));
      await new Promise((r) => setTimeout(r, 0));
      const core = squeezed(sentences[i]);
      let first = flat.indexOf(core, after);
      if (first < 0) first = after;
      after = first + core.length;
      const utt = buildUtterance(sentences[i], first, speedChanges, focusChanges);
      if (!utt) continue;
      phLines.push(utt.symbols.map((s, k) => (utt.stress[k] ? "ˈ" + s : s)).join(" "));
      const sentEmo = new Float32Array(emoVec);
      if (laughIdx >= 0 && sentEmo[laughIdx] > 0.05) {{
        const lv = sentEmo[laughIdx];
        if (hasWrittenLaugh(sentences[i])) {{
          sentEmo[laughIdx] = Math.min(lv * 0.85, 1.05);
          if (happyIdx >= 0) sentEmo[happyIdx] += lv * 0.20;
        }} else {{
          sentEmo[laughIdx] = Math.min(lv * 0.45, 0.55);
          if (happyIdx >= 0) sentEmo[happyIdx] += lv * 0.55;
        }}
      }}
      chunks.push(runWasmUtterance(utt, sentEmo, Number(speed.value), 42 + i * 100));
    }}
    if (!chunks.length) {{ show("У тексті немає українських слів."); return; }}

    const gap = Math.round(0.12 * SR);
    let tot = 0;
    for (let i = 0; i < chunks.length; i++) tot += chunks[i].length + (i > 0 ? gap : 0);
    const full = new Float32Array(tot);
    let off = 0;
    for (let i = 0; i < chunks.length; i++) {{ if (i > 0) off += gap; full.set(chunks[i], off); off += chunks[i].length; }}

    const wavBytes = encodeWavBytes(full, SR);
    if (clipUrl && clipUrl.startsWith("blob:")) URL.revokeObjectURL(clipUrl);
    try {{
      clipUrl = URL.createObjectURL(new Blob([wavBytes], {{ type: "audio/wav" }}));
    }} catch (e) {{
      clipUrl = bytesToDataUrlWav(wavBytes);
    }}
    audioEl.src = clipUrl;
    audioEl.load();
    dlEl.href = clipUrl;
    try {{ const p = audioEl.play(); if (p && p.catch) p.catch(() => {{}}); }} catch (e) {{}}

    const dt = (performance.now() - t0) / 1000;
    const sec = full.length / SR;
    at("m-audio").textContent = `${{sec.toFixed(1)}} с`;
    at("m-time").textContent = `${{dt.toFixed(2)}} с`;
    at("m-speed").textContent = `${{(sec / dt).toFixed(1)}}× реального часу`;
    at("m-style").textContent = reqStyle;
    at("phonemes").textContent = phLines.join("\\n");
    at("result").hidden = false;

    let pk = 0, sq = 0;
    for (let i = 0; i < full.length; i++) {{ pk = Math.max(pk, Math.abs(full[i])); sq += full[i] * full[i]; }}
    window.lastClip = {{ seconds: sec, samples: full.length, peak: pk, rms: Math.sqrt(sq / full.length), genSec: dt, rtf: dt / sec, rtMult: sec / dt, phonemes: phLines }};
    show(`Готово за ${{dt.toFixed(2)}} с (${{(sec / dt).toFixed(1)}}× реального часу).`);
  }} catch (err) {{
    show("Помилка: " + (err && err.message ? err.message : String(err)));
  }} finally {{
    busy = false; speakBtn.disabled = false;
  }}
}}
speakBtn.onclick = synthesize;

async function init() {{
  try {{
    const t0 = performance.now();
    await new Promise((r) => setTimeout(r, 10));
    const wasmBytes = b64ToBytes(WASM_B64);
    const {{ instance }} = await WebAssembly.instantiate(wasmBytes);
    wasmEx = instance.exports;
    const weightBytes = b64ToBytes(WEIGHTS_B64);
    const ptr = wasmEx.wasm_alloc_packed(weightBytes.length);
    new Uint8Array(wasmEx.memory.buffer, ptr, weightBytes.length).set(weightBytes);
    const rc = wasmEx.wasm_load_weights(ptr, weightBytes.length, MODEL_META.f0Mu, MODEL_META.f0Sd, MODEL_META.spId, MODEL_META.styles.length);
    if (rc !== 0) throw new Error("wasm_load_weights rc=" + rc);

    let dictOk = false;
    if (STRESS_GZ_B64 && typeof DecompressionStream !== "undefined") {{
      try {{
        show("Розпаковую словник наголосів…");
        await new Promise((r) => setTimeout(r, 10));
        const gz = b64ToBytes(STRESS_GZ_B64);
        const stream = new Blob([gz]).stream().pipeThrough(new DecompressionStream("gzip"));
        const raw = new Uint8Array(await new Response(stream).arrayBuffer());
        UkFrontend.install(raw);
        dictOk = true;
      }} catch (e) {{ dictOk = false; }}
    }}
    const dt = ((performance.now() - t0) / 1000).toFixed(3);
    ready = true;
    speakBtn.disabled = false;
    window.offlineReady = true;
    window.offlineLoadSec = Number(dt);
    window.offlineDictOk = dictOk;
    show(`Готово за ${{dt}} с (v7.6 Zero-Click H+N · 78 КБ WASM SIMD${{dictOk ? " + автонаголос" : ""}}).`);
  }} catch (err) {{
    show("Помилка запуску WASM: " + (err && err.message ? err.message : String(err)));
  }}
}}
init();
}})();
</script>
</body>
</html>
"""


def main():
    os.makedirs("liltts-nano/offline", exist_ok=True)
    meta = json.load(open("liltts-nano/wasm_engine/v76_meta.json", encoding="utf-8"))
    wasm_b64 = base64.b64encode(open("liltts-nano/wasm_engine/liltts_v76.wasm", "rb").read()).decode("ascii")
    weights_b64 = base64.b64encode(open("liltts-nano/wasm_engine/v76_weights.bin", "rb").read()).decode("ascii")
    uk_js = open("liltts-nano/hf_space_v7_wasm/uk-frontend.js", encoding="utf-8").read()

    lite_p = "liltts-nano/offline/liltts-nano-wasm-lite.html"
    open(lite_p, "w", encoding="utf-8").write(build_wasm_html(meta, wasm_b64, weights_b64, uk_js, None))
    print(f"Wrote {lite_p}: {os.path.getsize(lite_p):,} B ({os.path.getsize(lite_p)/1048576:.2f} MB)")

    stress_b64 = base64.b64encode(open("liltts-nano/hf_space_v7_wasm/model/stress.bin.gz", "rb").read()).decode("ascii")
    full_p = "liltts-nano/offline/liltts-nano-wasm-full.html"
    open(full_p, "w", encoding="utf-8").write(build_wasm_html(meta, wasm_b64, weights_b64, uk_js, stress_b64))
    print(f"Wrote {full_p}: {os.path.getsize(full_p):,} B ({os.path.getsize(full_p)/1048576:.2f} MB)")


if __name__ == "__main__":
    main()
