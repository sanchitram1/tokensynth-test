from __future__ import annotations

import argparse
import json
from pathlib import Path

import audiofile
import torch
from tokensynth import CLAP, DACDecoder, TokenSynth

ROOT = Path(__file__).resolve().parent
MEDIA = ROOT / "media"
ARTIFACTS = ROOT / "artifacts"

DEFAULT_PROMPT = "warm smooth LoFi bass, dry, mellow attack"
DEFAULT_REFERENCE_AUDIO = MEDIA / "reference_bass.wav"
DEFAULT_REFERENCE_MIDI = MEDIA / "bass_midi.mid"
SAMPLE_RATE = 16000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate TokenSynth audio artifacts for a run.",
    )
    parser.add_argument(
        "-ao",
        "--audio-only",
        action="store_true",
        help="Only run the audio-conditioned experiment.",
    )
    parser.add_argument(
        "-to",
        "--text-only",
        action="store_true",
        help="Only run the text-conditioned experiment.",
    )
    parser.add_argument(
        "-b",
        "--blended",
        action="store_true",
        help="Also run the blended audio+text-conditioned experiment.",
    )
    parser.add_argument(
        "-p",
        "--prompt",
        default=DEFAULT_PROMPT,
        help="Text prompt for text-conditioned generation.",
    )
    parser.add_argument(
        "-a",
        "--reference-audio",
        type=Path,
        default=DEFAULT_REFERENCE_AUDIO,
        help="Path to reference audio file.",
    )
    parser.add_argument(
        "-m",
        "--reference-midi",
        type=Path,
        default=DEFAULT_REFERENCE_MIDI,
        help="Path to reference MIDI file.",
    )
    parser.add_argument(
        "-r",
        "--run-id",
        required=True,
        help="Required run identifier. Outputs are written to artifacts/<run-id>/",
    )
    parser.add_argument(
        "-btw",
        "--blended-text-weight",
        default=0.5,
        help="For blended results, weight to put on the text prompt",
        type=float,
    )
    args = parser.parse_args()

    if args.audio_only and args.text_only:
        parser.error("--audio-only and --text-only are mutually exclusive.")

    return args


def resolve_run_plan(args: argparse.Namespace) -> tuple[bool, bool, bool]:
    if args.audio_only:
        run_audio = True
        run_text = False
    elif args.text_only:
        run_audio = False
        run_text = True
    else:
        run_audio = True
        run_text = True

    run_blended = bool(args.blended)
    return run_audio, run_text, run_blended


def save_audio(
    path: Path, waveform: torch.Tensor, sample_rate: int = SAMPLE_RATE
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    audio_np = waveform.detach().cpu().squeeze().numpy()
    audiofile.write(str(path), audio_np, sample_rate)


def generate_tokensynth_output(
    synth: TokenSynth,
    decoder: DACDecoder,
    timbre_embedding: torch.Tensor,
    midi_path: Path,
    output_path: Path,
    *,
    top_k: int | None = None,
    top_p: float | None = None,
    guidance_scale: float | None = None,
) -> dict:
    synth_kwargs: dict[str, float | int] = {}
    if top_k is not None:
        synth_kwargs["top_k"] = top_k
    if top_p is not None:
        synth_kwargs["top_p"] = top_p
    if guidance_scale is not None:
        synth_kwargs["guidance_scale"] = guidance_scale

    tokens = synth.synthesize(timbre_embedding, str(midi_path), **synth_kwargs)
    token_shape = tuple(tokens.shape)

    if tokens.ndim != 3 or tokens.shape[1] == 0:
        raise ValueError(
            f"TokenSynth returned an invalid token tensor with shape {token_shape}. "
            "This usually means the MIDI produced no usable notes for the package's "
            "5-second preprocessing window."
        )

    waveform = decoder.decode(tokens)
    save_audio(output_path, waveform, SAMPLE_RATE)

    return {
        "output": str(output_path),
        "token_shape": token_shape,
        "sample_rate": SAMPLE_RATE,
        "exists": output_path.exists(),
    }


def build_manifest(
    args: argparse.Namespace,
    run_audio: bool,
    run_text: bool,
    run_blended: bool,
    output_dir: Path,
    outputs: dict,
) -> dict:
    return {
        "run_id": args.run_id,
        "reference_audio": str(args.reference_audio),
        "reference_midi": str(args.reference_midi),
        "prompt": args.prompt,
        "flags": {
            "audio_only": args.audio_only,
            "text_only": args.text_only,
            "blended": args.blended,
            "blended_text_weight": args.blended_text_weight,
        },
        "resolved_plan": {
            "run_audio_conditioned": run_audio,
            "run_text_conditioned": run_text,
            "run_audio_text_conditioned": run_blended,
        },
        "output_dir": str(output_dir),
        "outputs": outputs,
    }


def main() -> None:
    args = parse_args()
    run_audio, run_text, run_blended = resolve_run_plan(args)

    reference_midi = args.reference_midi.resolve()
    reference_audio = args.reference_audio.resolve()
    output_dir = (ARTIFACTS / args.run_id).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not reference_midi.exists():
        raise FileNotFoundError(f"Missing MIDI file: {reference_midi}")

    if (run_audio or run_blended) and not reference_audio.exists():
        raise FileNotFoundError(f"Missing reference audio file: {reference_audio}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    synth = TokenSynth.from_pretrained(aug=True, device=device)
    print("TokenSynth initialized")

    clap = CLAP(device=device)
    print("CLAP initialized")

    decoder = DACDecoder(device=device)
    print("DAC decoder initialized")

    audio_output_path = output_dir / "audio_conditioned.wav"
    text_output_path = output_dir / "text_conditioned.wav"
    blended_output_path = output_dir / "audio_text_conditioned.wav"

    outputs: dict[str, dict] = {}

    with torch.no_grad():
        timbre_audio = None
        timbre_text = None

        if run_audio or run_blended:
            print(f"Encoding reference audio: {reference_audio}")
            timbre_audio = clap.encode_audio(str(reference_audio))

        if run_text or run_blended:
            print(f"Encoding text prompt: {args.prompt}")
            timbre_text = clap.encode_text(args.prompt)

        if run_audio:
            print("Running audio-conditioned generation...")
            outputs["audio_conditioned"] = generate_tokensynth_output(
                synth=synth,
                decoder=decoder,
                timbre_embedding=timbre_audio,
                midi_path=reference_midi,
                output_path=audio_output_path,
                top_k=10,
            )

        if run_text:
            print("Running text-conditioned generation...")
            outputs["text_conditioned"] = generate_tokensynth_output(
                synth=synth,
                decoder=decoder,
                timbre_embedding=timbre_text,
                midi_path=reference_midi,
                output_path=text_output_path,
                top_p=0.6,
                guidance_scale=1.6,
            )

        if run_blended:
            print("Running blended audio+text-conditioned generation...")
            timbre_audio_text = (
                1 - args.blended_text_weight
            ) * timbre_audio + args.blended_text_weight * timbre_text
            outputs["audio_text_conditioned"] = generate_tokensynth_output(
                synth=synth,
                decoder=decoder,
                timbre_embedding=timbre_audio_text,
                midi_path=reference_midi,
                output_path=blended_output_path,
                top_p=0.6,
                guidance_scale=1.6,
            )

    manifest = build_manifest(
        args=args,
        run_audio=run_audio,
        run_text=run_text,
        run_blended=run_blended,
        output_dir=output_dir,
        outputs=outputs,
    )

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\nArtifacts written:")
    for name, data in outputs.items():
        print(f"- {name}: {data['output']}")
    print(f"- manifest: {manifest_path}")
