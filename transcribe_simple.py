import argparse
import warnings
import whisper


def main():
    p = argparse.ArgumentParser(description="Simple Whisper transcription (CPU)")
    p.add_argument("file", help="Path to input WAV file")
    p.add_argument("--model", default="tiny", help="Whisper model name (tiny, base, small, etc.)")
    p.add_argument("--language", default="th", help="Language code (e.g. 'th' for Thai)")
    args = p.parse_args()

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="FP16 is not supported on CPU; using FP32 instead",
        )
        model = whisper.load_model(args.model, device="cpu")

    print(f"Loaded model: {args.model} (device=cpu)")
    print(f"Transcribing {args.file} ...")

    result = model.transcribe(args.file, language=args.language, verbose=False, fp16=False)
    text = result.get("text", "")

    print("\n--- Transcript ---\n")
    print(text.strip())


if __name__ == "__main__":
    main()
