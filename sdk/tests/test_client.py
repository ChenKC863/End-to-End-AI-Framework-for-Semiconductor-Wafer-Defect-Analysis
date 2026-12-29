import httpx
import pytest

from wafer_ai_sdk import (
    WaferClient, WaferTimeout, WaferHTTPError, WaferConnectionError,
    InvalidResponse, ImageNotFound, Health,
)


PRED = dict(predicted_class="Center", confidence=0.9,
            probabilities={"Center": 0.9, "Donut": 0.1})


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "sample.jpg"
    path.write_bytes(b"sample-image")
    return path


def client(handler):
    return WaferClient(transport=httpx.MockTransport(handler), timeout=5, llm_timeout=75)


def test_health():
    def handler(req):
        assert req.method == "GET" and req.url.path == "/health"
        return httpx.Response(200, json=dict(status="ok", variant="M", target_size=480))

    with client(handler) as sdk:
        assert sdk.health() == Health("ok", "M", 480)


@pytest.mark.parametrize("route", ["predict", "predict_with_llm"])
def test_upload(route, image):
    def handler(req):
        assert req.method == "POST" and req.url.path == "/" + route
        assert req.extensions["timeout"]["read"] == (5 if route == "predict" else 75)
        assert req.headers["content-type"].startswith("multipart/form-data")
        assert b'name="file"; filename="sample.jpg"' in req.content
        assert b"sample-image" in req.content
        return httpx.Response(200, json={**PRED, "llm_analysis": "Inspect the center."})

    with client(handler) as sdk:
        result = getattr(sdk, route)(image)
        assert result.predicted_class == "Center"
        assert result.confidence == result.probabilities["Center"] == 0.9
        if route == "predict_with_llm":
            assert result.llm_analysis == "Inspect the center."
            assert result.commentary_error is None
    image.unlink()


@pytest.mark.parametrize("extra", [{}, {"llm_analysis": None}, {"llm_analysis": " "},
                                   {"llm_analysis": "LLM 呼叫失敗: timeout"}])
def test_commentary_failure(image, extra):
    with client(lambda req: httpx.Response(200, json={**PRED, **extra})) as sdk:
        report = sdk.predict_with_llm(image)
        assert report.llm_analysis is None and report.commentary_error
        assert report.probabilities == PRED["probabilities"]


@pytest.mark.parametrize("method", ["health", "predict", "predict_with_llm"])
@pytest.mark.parametrize("cause,expected", [
    (httpx.ReadTimeout, WaferTimeout),
    (httpx.ConnectError, WaferConnectionError),
])
def test_transport(method, cause, expected, image):
    def fail(req):
        raise cause("failed", request=req)

    with client(fail) as sdk, pytest.raises(expected):
        getattr(sdk, method)(*(() if method == "health" else (image,)))
    image.unlink()


def test_missing_image(tmp_path):
    with client(lambda req: pytest.fail("unexpected HTTP")) as sdk, pytest.raises(ImageNotFound):
        sdk.predict(tmp_path / "missing.jpg")


@pytest.mark.parametrize("response,detail", [
    (httpx.Response(422, json={"detail": [{"msg": "bad upload"}]}), [{"msg": "bad upload"}]),
    (httpx.Response(500, text="unavailable"), "unavailable"),
])
def test_http_error(response, detail, image):
    with client(lambda req: response) as sdk, pytest.raises(WaferHTTPError) as exc:
        sdk.predict(image)
    assert exc.value.status_code == response.status_code and exc.value.detail == detail
    image.unlink()


@pytest.mark.parametrize("body", [
    {}, [], {**PRED, "confidence": True}, {**PRED, "confidence": -1},
    {**PRED, "probabilities": {}}, {**PRED, "probabilities": {"Center": 2}},
    {**PRED, "llm_analysis": []},
])
def test_bad_fields(image, body):
    with client(lambda req: httpx.Response(200, json=body)) as sdk, pytest.raises(InvalidResponse):
        sdk.predict_with_llm(image)


@pytest.mark.parametrize("body", [b"bad json", b'{"status":"ok","variant":"S","target_size":0}'])
def test_bad_health(body):
    with client(lambda req: httpx.Response(200, content=body)) as sdk, pytest.raises(InvalidResponse):
        sdk.health()
