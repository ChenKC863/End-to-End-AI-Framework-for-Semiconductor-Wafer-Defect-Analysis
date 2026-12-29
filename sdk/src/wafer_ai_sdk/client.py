from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx


class WaferError(Exception):
    """Base class for SDK errors."""


class ImageNotFound(WaferError, FileNotFoundError):
    pass


class WaferTimeout(WaferError):
    pass


class WaferConnectionError(WaferError):
    pass


class WaferHTTPError(WaferError):
    def __init__(self, status_code: int, detail: Any):
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"HTTP {status_code}: {detail}")


class InvalidResponse(WaferError):
    """The service returned an unexpected payload."""


@dataclass(frozen=True)
class Health:
    status: str
    variant: str
    target_size: int


@dataclass(frozen=True)
class Prediction:
    predicted_class: str
    confidence: float
    probabilities: dict[str, float]


@dataclass(frozen=True)
class CommentaryPrediction(Prediction):
    llm_analysis: str | None
    commentary_error: str | None


def _text(value: Any, key: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InvalidResponse(f"Expected nonempty text for {key}")
    return value


def _score(value: Any) -> float:
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise InvalidResponse("Expected a probability in [0, 1]")
    return float(value)


def _prediction(data: dict[str, Any]) -> Prediction:
    label = _text(data.get("predicted_class"), "predicted_class")
    scores = data.get("probabilities")
    if not isinstance(scores, dict) or label not in scores:
        raise InvalidResponse("Missing predicted class in probabilities")
    return Prediction(label, _score(data.get("confidence")), {
        _text(k, "class label"): _score(v) for k, v in scores.items()
    })


class WaferClient:
    """Synchronous HTTP client. Use a context manager or call close()."""

    def __init__(self, base_url: str = "http://127.0.0.1:8000",
                 timeout: float = 30, *, llm_timeout: float = 90,
                 transport: httpx.BaseTransport | None = None):
        self._http = httpx.Client(base_url=base_url, timeout=timeout, transport=transport)
        self._llm_timeout = llm_timeout

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> WaferClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _request(self, method: str, route: str, **kwargs: Any) -> dict[str, Any]:
        try:
            response = self._http.request(method, route, **kwargs)
        except httpx.TimeoutException as exc:
            raise WaferTimeout(f"{route} timed out") from exc
        except httpx.RequestError as exc:
            raise WaferConnectionError(str(exc)) from exc

        if not response.is_success:
            try:
                body = response.json()
            except ValueError:
                body = response.text
            detail = body.get("detail", body) if isinstance(body, dict) else body
            raise WaferHTTPError(response.status_code, detail)
        try:
            data = response.json()
        except ValueError as exc:
            raise InvalidResponse("Invalid JSON") from exc
        if not isinstance(data, dict):
            raise InvalidResponse("Expected a JSON object")
        return data

    def health(self) -> Health:
        data = self._request("GET", "/health")
        size = data.get("target_size")
        if type(size) is not int or size <= 0:
            raise InvalidResponse("Invalid target_size")
        return Health(_text(data.get("status"), "status"),
                      _text(data.get("variant"), "variant"), size)

    def _upload(self, path: str | Path, route: str, **kwargs: Any) -> dict[str, Any]:
        image = Path(path)
        if not image.is_file():
            raise ImageNotFound(str(image))
        with image.open("rb") as stream:
            return self._request("POST", route, files={"file": (image.name, stream)}, **kwargs)

    def predict(self, path: str | Path) -> Prediction:
        return _prediction(self._upload(path, "/predict"))

    def predict_with_llm(self, path: str | Path) -> CommentaryPrediction:
        data = self._upload(path, "/predict_with_llm", timeout=self._llm_timeout)
        result = _prediction(data)
        text = data.get("llm_analysis")
        if text is not None and not isinstance(text, str):
            raise InvalidResponse("Expected text for llm_analysis")
        analysis = (text or "").strip()
        error = None
        if not analysis:
            error = "No commentary returned"
        elif analysis.startswith("LLM 呼叫失敗"):
            error = analysis
        return CommentaryPrediction(result.predicted_class, result.confidence,
                                    result.probabilities, None if error else analysis, error)
