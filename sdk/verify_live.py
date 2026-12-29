"""Compare an installed SDK with the direct server responses."""
import argparse
import json
import platform
from dataclasses import asdict
from pathlib import Path

import httpx
from wafer_ai_sdk import WaferClient, __version__


def check(url, variant, image):
    with httpx.Client(base_url=url, timeout=90) as direct, WaferClient(url) as sdk:
        health = sdk.health()
        raw_health = direct.get("/health").raise_for_status().json()
        if health.variant != variant or health.status != "ok" or asdict(health) != raw_health:
            raise ValueError("Server health or variant mismatch")
        with image.open("rb") as stream:
            expected = direct.post("/predict", files={"file": stream}).raise_for_status().json()
        result = sdk.predict(image)
        report = sdk.predict_with_llm(image)
        if asdict(result) != expected or any(getattr(report, k) != v for k, v in expected.items()):
            raise ValueError("Prediction differs from direct POST /predict")
        return dict(python=platform.python_version(), sdk=__version__, variant=variant,
                    size=health.target_size, image=image.name, predicted_class=result.predicted_class,
                    confidence=result.confidence, direct_match=True,
                    commentary="unavailable" if report.commentary_error else "returned")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("variant", choices=["S", "M"])
    parser.add_argument("--image", type=Path, default=Path("java_client/test.jpg"))
    args = parser.parse_args()
    print(json.dumps(check(args.url, args.variant, args.image)))
