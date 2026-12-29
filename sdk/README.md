# Wafer AI SDK

Version 1.0.0 is a synchronous HTTP client for the image inference service.
It runs on Python 3.10–3.12 and requires a running server. Model weights,
TensorFlow, ONNX Runtime and Ollama stay on the server. The query API on
port 8001 has a different contract.

## Install

From the repository root, use a clean Python environment. To build the wheel locally:

```powershell
python -m pip install build
python -m build --wheel --outdir dist sdk
python -m pip install .\dist\wafer_ai_sdk-1.0.0-py3-none-any.whl
```

To use a wheel you already have, run just the last command with its path.
The wheel is local. No package registry installation is assumed.

## Use

Supply your own wafer image at `java_client/test.jpg` or pass an image path to the example. The validation image is not distributed.

Start the inference server as in section 4 of the project README. Restart an
older server with the updated inference_api.py for in-memory image handling.
Use the Python environment that contains the wheel in a second terminal.

```python
from wafer_ai_sdk import WaferClient

with WaferClient(base_url="http://127.0.0.1:8000", timeout=30, llm_timeout=90) as client:
    print(client.health().variant)
    result = client.predict("java_client/test.jpg")
    print(result.predicted_class, result.confidence)
    print(result.probabilities)

    # Optional. The server needs a configured Ollama model for commentary.
    report = client.predict_with_llm("java_client/test.jpg")
    print(report.predicted_class, report.confidence)
    print(report.commentary_error or report.llm_analysis)
```

The context manager closes the HTTP client. Otherwise call `client.close()`.
Timeouts are in seconds per HTTP operation. A timeout without a response
raises WaferTimeout. For a prediction without Ollama, call predict separately.

## Server compatibility

The [initial test report](validation.json) identifies the server used in the
original compatibility tests. The current [server](../inference_api.py) also
supports per-request model selection. Use `python sdk/example.py --variant M`
or add `--llm` for commentary. To select S or M in Python, set the client
base URL to `http://127.0.0.1:8000/models/S` or `http://127.0.0.1:8000/models/M`.

| Method | Request | Result |
| --- | --- | --- |
| health | GET /health | Health with status, variant and target_size |
| predict | POST /predict | Prediction with predicted_class, confidence and probabilities |
| predict_with_llm | POST /predict_with_llm | CommentaryPrediction adds llm_analysis and commentary_error |

Both POST methods upload one file under multipart field `file`. The server selects S or M.
Missing, null, blank or failed (`LLM 呼叫失敗`) commentary sets commentary_error
and retains classification. Review generated text before using it.

Catch WaferError for SDK failures or handle ImageNotFound, WaferTimeout,
WaferConnectionError, WaferHTTPError (status_code and detail), and InvalidResponse
separately. Other local filesystem errors propagate as OSError.

## Validation

Install the wheel in a fresh environment for each supported Python minor version.
From the project root, run:

```powershell
python -m pip install "pytest>=8,<10"
python -m pytest -q sdk/tests
python sdk/verify_live.py http://127.0.0.1:8000 S
```

Repeat the last step against an M server with its URL and M as the argument.
The script compares the same image through direct HTTP and the installed client,
including classification from the commentary route. It does not grade generated text.
See [CHANGELOG.md](CHANGELOG.md) for the versioning policy.
