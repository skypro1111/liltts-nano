"""Command-line interface for `liltts-nano`."""

import argparse
import time

from .speak import load_model, synthesize, write_wav


def main():
    ap = argparse.ArgumentParser(prog="liltts-nano", description="1 MB Ukrainian expressive Text-to-Speech")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("speak", help="Synthesize Ukrainian text to a 24 kHz WAV file")
    sp.add_argument("--checkpoint", type=str, default=None, help="Path to liltts-nano.pt (auto-downloads from HF Hub if omitted)")
    sp.add_argument("--text", type=str, required=True, help="Ukrainian text (supports ´ stress and *focused* words)")
    sp.add_argument("--style", type=str, default=None, help="Emotion name or mix, e.g. 'happy' or 'angry:0.9,whispers:0.8'")
    sp.add_argument("--style-strength", type=float, default=1.0, help="Emotion strength (default 1.0)")
    sp.add_argument("--speed", type=float, default=1.0, help="Speaking rate multiplier (default 1.0)")
    sp.add_argument("--no-auto-stress", action="store_true", help="Disable ukrainian-word-stress dictionary")
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--device", type=str, default="cpu")
    sp.add_argument("--output", "-o", type=str, default="out.wav")

    args = ap.parse_args()
    if args.cmd == "speak":
        model, meta = load_model(args.checkpoint, device=args.device)
        t0 = time.perf_counter()
        wav, sr = synthesize(
            model, meta, args.text,
            style=args.style, strength=args.style_strength, speed=args.speed,
            auto_stress=not args.no_auto_stress, seed=args.seed,
        )
        dt = time.perf_counter() - t0
        write_wav(args.output, wav, sr)
        dur = len(wav) / float(sr)
        print(f"Wrote {args.output} ({dur:.2f}s @ {sr} Hz in {dt:.2f}s = {dur/max(dt,1e-6):.1f}x RT)")


if __name__ == "__main__":
    main()
