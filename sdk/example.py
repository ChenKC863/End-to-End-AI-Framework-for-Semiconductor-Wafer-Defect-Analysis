"""Run from the repository root with the installed wafer-ai-sdk wheel."""
import argparse
from pathlib import Path

from wafer_ai_sdk import WaferClient, WaferError


def main():
    parser = argparse.ArgumentParser(description="Classify one wafer image")
    parser.add_argument("image", nargs="?", type=Path, default=Path("java_client/test.jpg"))
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--variant", type=str.upper, choices=("S", "M"),
                        help="Select S or M for this request (default: server configuration)")
    parser.add_argument("--llm", action="store_true", help="Request optional Ollama commentary")
    args = parser.parse_args()
    base_url = args.url.rstrip("/")
    if args.variant:
        base_url += f"/models/{args.variant}"
    try:
        with WaferClient(base_url, timeout=30, llm_timeout=240) as client:
            health = client.health()
            if args.variant and health.variant != args.variant:
                parser.exit(1, f"Expected {args.variant}, server reported {health.variant}\n")
            print("Variant:", health.variant)
            if args.llm:
                result = client.predict_with_llm(args.image)
                print(result.commentary_error or result.llm_analysis)
            else:
                result = client.predict(args.image)
            print("Predicted class:", result.predicted_class)
            print(f"Confidence: {result.confidence:.2%}")
    except (WaferError, OSError) as exc:
        parser.exit(1, f"{type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    main()
