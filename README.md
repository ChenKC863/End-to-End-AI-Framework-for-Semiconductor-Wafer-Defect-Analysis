# End-to-End AI Framework for Semiconductor Wafer Defect Analysis

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Docker Pulls](https://img.shields.io/docker/pulls/steven710382/wafer-model)](https://hub.docker.com/r/steven710382/wafer-model)

An end-to-end AI framework for semiconductor wafer defect analysis, integrating EfficientNetV2-S/M classification, class-wise PCA/Isolation Forest anomaly detection, ONNX Runtime deployment, SQLite analytics, FastAPI services, AI-generated defect commentary, natural-language queries with local LLMs, RAG/AI Agent workflows, and a React-based user interface.

## Dataset

- **Source**: [Multi‑class Semiconductor Wafer Image Dataset](https://www.kaggle.com/datasets/drtawfikrrahman/multi-class-semiconductor-wafer-image-dataset)  
  *Note: The dataset is used under the Kaggle Dataset Terms of Service for non‑commercial purposes.*

## 📌 Overview

This project combines semiconductor wafer defect classification,
anomaly analysis, and natural-language access to stored results.
It includes:

- **Deep learning classification** using EfficientNetV2-S and
  EfficientNetV2-M, with coordinate-channel augmentation and
  two-phase training.
- **ONNX model conversion** for inference with ONNX Runtime.
- **Per-class anomaly detection** using PCA and Isolation Forest,
  with classification and anomaly results stored in SQLite.
- **Image inference API** using FastAPI and ONNX Runtime.
- [**AI-generated content (AIGC)**](#dynamic-model-selection-and-aigc-commentary) using a local language model through Ollama to explain predicted defect classes.
- **Java REST client** demonstrating cross-language API access.
- [**Wafer AI SDK v1.0.0 for Python**](#wafer-ai-sdk-v100-for-python), built and tested locally against both inference models.
- **Natural-language database queries** through Streamlit and a
  React/FastAPI interface, supporting English and Traditional Chinese.
- **Document-based RAG** using Ollama embeddings and a local Qdrant
  vector store, with source references and source-excerpt fallback
  when generated explanations fail validation.
- **A bounded Agent workflow** that selects document retrieval,
  read-only SQL queries, or both.
- **Automated tests and live validation tools** for checking API
  behavior, recording model responses, and comparing SQL results
  against SQLite baselines.
- **Docker packaging and a GitHub Actions workflow** for the image
  inference service.

Model artifacts matching `.onnx`, `.keras`, and `.pkl` are managed
with Git LFS. Source code, documentation, and selected validation
reports use regular Git version control.

Generated explanations and SQL queries require review. Passing
automated checks does not guarantee semantic correctness.

## 📁 Project Structure

The following tree highlights the main source files, model artifacts,
databases, and validation resources. Generated files and local working
documents are omitted.

```text
SEMICONDUCTOR_WAFER/
├── .github/
│   └── workflows/
│       └── docker-build.yml       # Docker image build/publish workflow
├── src/
│   ├── preprocess.py              # Image preprocessing and coordinate channels
│   ├── train.py                   # Training script
│   ├── predict.py                 # Prediction script
│   └── anomaly.py                 # Anomaly detection
├── model/
│   ├── S/
│   │   ├── best_model.keras       # Keras model, managed with Git LFS
│   │   ├── best_model.onnx        # ONNX inference model
│   │   ├── label_encoder.pkl      # Class-label encoder
│   │   └── variant.txt            # Model variant identifier
│   └── M/
│       ├── best_model.keras
│       ├── best_model.onnx
│       ├── label_encoder.pkl
│       └── variant.txt
├── frontend/
│   ├── src/
│   │   ├── main.jsx               # React query interface
│   │   ├── AssistantPanel.jsx     # RAG and Agent interface
│   │   ├── translations.js        # Interface translations
│   │   └── styles.css             # Interface styles
│   ├── index.html
│   ├── package.json
│   ├── package-lock.json
│   └── vite.config.js             # Development server and API proxy
├── wafer_llm_query/
│   ├── app.py                     # Streamlit query application
│   ├── llm_client.py              # Ollama client for Streamlit
│   ├── sql_executor.py            # SQL execution for Streamlit
│   ├── react_api.py               # Query API, SQL guards, and static hosting
│   ├── assistant_api.py           # RAG/Agent routes and answer validation
│   ├── knowledge_store.py         # Embeddings and local Qdrant retrieval
│   ├── build_knowledge.py         # Knowledge-index build command
│   └── docs-language.js           # Swagger UI customization
├── knowledge/
│   ├── anomaly-scores.md          # Score interpretation and comparison limits
│   ├── database-schema.md         # SQLite schema
│   ├── query-limits.md            # Query rules and limitations
│   └── local-operation.md         # Local operation guidance
├── scripts/
│   └── verify_knowledge_live.py   # Live API tests and SQLite baseline checks
├── tests/
│   ├── test_react_api.py
│   ├── test_assistant_api.py
│   └── test_verify_knowledge_live.py
├── docs/                          # Guides, slide drafts, and validation reports
├── java_client/
│   └── WaferDefectClient.java     # Java REST API client source
├── sdk/
│   ├── src/wafer_ai_sdk/          # Python HTTP client and typed results
│   ├── tests/                     # Mocked HTTP tests
│   ├── pyproject.toml             # Package metadata and build settings
│   ├── example.py                 # Choose S or M and optional commentary
│   ├── verify_live.py             # Compare SDK and direct HTTP responses
│   ├── validation.json            # Initial compatibility report
│   └── README.md                  # SDK setup and examples
├── dist/wafer_ai_sdk-1.0.0-py3-none-any.whl
├── wafer_features_classwise_S.db  # Dataset S query database
├── wafer_features_classwise_M.db  # Dataset M query database
├── inference_api.py               # ONNX inference API with Ollama integration
├── infer.py                       # Command-line ONNX inference
├── Dockerfile                     # Container for inference_api.py
├── requirements.txt              # Existing inference/application dependencies
├── requirements-react.in         # React-facing API dependencies
├── requirements-rag.in           # RAG dependencies, including React API requirements
├── REACT_DEMO.md                  # React demonstration instructions
├── .gitignore
├── .gitattributes                 # Git LFS tracking rules
├── LICENSE
└── README.md
```

Local environments, `frontend/node_modules/`, `frontend/dist/`,
and `.wafer_vectors/` are excluded from version control.

The inference container and the React/FastAPI knowledge assistant are
separate execution paths. The current Dockerfile packages the inference
API; it does not package the React frontend or RAG/Agent services.

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/ChenKC863/End-to-End-AI-Framework-for-Semiconductor-Wafer-Defect-Analysis.git
```

### 2. Set up Python environment
```bash
python -m venv venv
source venv/bin/activate      # Linux/macOS
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

### 3. Run local inference by using the ONNX model (without Docker)
```bash
python infer.py /path/to/wafer_image.jpg # please change the directory of image 
```
Model Variants

- **S** – input size 384×384  
- **M** – input size 480×480  

To use a specific variant, set the environment variable `MODEL_VARIANT=S` or `MODEL_VARIANT=M` before running, or build with `--build-arg MODEL_VARIANT=S` or `--build-arg MODEL_VARIANT=M`.

**Note**:

• `preprocess.py` is a module imported by `infer.py`, providing image preprocessing and coordinate channel generation functions.

• During inference, `infer.py` calls functions such as `preprocess_image_pil`. If `preprocess.py` is missing, inference will fail.

### 4. Start the image inference API and Java client

This service classifies uploaded images using ONNX models. It is separate from the SQLite query and RAG/Agent API in section 7.

Run commands from the repository root. The examples below use Windows PowerShell and the `venv` environment created in section 2, with `requirements.txt` installed. Ensure Git LFS model files have been downloaded and the selected variant's model, encoder, and `variant.txt` are present.

**Server — PowerShell**

If your inference environment is named `.venv`, use `.\.venv\Scripts\python.exe` in the last command below. Leave this terminal running while you test the client in a second terminal.

```powershell
$variant = 'S'  # Choose S or M
$env:ONNX_MODEL_PATH = "model/$variant/best_model.onnx"
$env:LABEL_ENCODER_PATH = "model/$variant/label_encoder.pkl"
$env:VARIANT_PATH = "model/$variant/variant.txt"
$env:OLLAMA_URL = 'http://127.0.0.1:11434/api/generate'
$env:OLLAMA_MODEL = 'llama3.2:3b'

.\venv\Scripts\python.exe -m uvicorn inference_api:app --host 127.0.0.1 --port 8000
```

Both prediction endpoints process uploads in memory. `/predict` runs classification alone. `/predict_with_llm` also requests commentary from Ollama. The server returns the classification even if commentary fails.

API documentation: http://127.0.0.1:8000/docs.

**Test image for Java, curl and Python**

Provide your own wafer image at `java_client/test.jpg` or pass its path explicitly. The original validation image is not included. Results will vary with the image.

**Java client — another PowerShell terminal**

Use a JDK (JDK 11 or later recommended). Run `java -version` and `javac -version` in the second terminal. If PowerShell cannot find `javac`, ensure the JDK’s `bin` directory is on `PATH` and restart the terminal or IDE. Then compile and run from the project root.

```powershell
javac -encoding UTF-8 java_client/WaferDefectClient.java
java -cp java_client WaferDefectClient java_client/test.jpg http://127.0.0.1:8000/predict
```

Replace `java_client/test.jpg` with an existing image path if that sample is unavailable. The classpath points Java to the directory containing the compiled class.

Alternatively:

```powershell
curl.exe -X POST -F "file=@java_client/test.jpg" http://127.0.0.1:8000/predict
```

A successful request returns HTTP 200 and JSON containing `predicted_class`, `confidence`, and `probabilities`. Values depend on the supplied image and model.

#### Cross-Language Wafer Defect Inference Using FastAPI and Java

![Panel (a) shows the FastAPI server logging POST /predict. Panel (b) shows the Java client receiving HTTP 200 and the Center prediction.](docs/images/java-inference-s-4634dd9d.png)

**(a) Server.** The Python FastAPI server runs EfficientNetV2-S through ONNX Runtime to classify wafer images. **(b) Client.** The Java REST API client submitted `java_client/test.jpg` via `POST /predict` and received **HTTP 200**. The server predicted **Center** with **96.22% confidence**.

The Java result matched the curl result for the same image. The confidence applies to this single prediction. The server also reported a scikit-learn version mismatch between the saved label encoder (1.6.1) and the runtime (1.6.0).

#### Wafer AI SDK v1.0.0 for Python

The Python SDK sends wafer images to the same FastAPI service as the Java client. The client depends on `httpx`. The server runs ONNX inference and optionally calls Ollama.

[SDK source and build instructions](sdk/README.md) · [Download the v1.0.0 wheel](dist/wafer_ai_sdk-1.0.0-py3-none-any.whl?raw=true) · [Initial validation report](sdk/validation.json)

##### Wheel installation in a clean environment

The wheel is included in `dist/`. Run these commands from the project root in a second PowerShell terminal. Using the new environment’s interpreter directly keeps the SDK separate from the inference and React environments.

```powershell
py -3.10 -m venv .venv-sdk-demo
.\.venv-sdk-demo\Scripts\python.exe -m pip install .\dist\wafer_ai_sdk-1.0.0-py3-none-any.whl
.\.venv-sdk-demo\Scripts\python.exe -m pip show wafer-ai-sdk
```

In the recorded run, pip installed the wheel and its dependencies. `pip show` confirmed `wafer-ai-sdk` version `1.0.0` in the new environment’s `site-packages` directory.

##### Classify a wafer image

Keep the inference server running on port 8000. Start Python with `.\.venv-sdk-demo\Scripts\python.exe` and replace `wafer.jpg` with the path to your image.

```python
from wafer_ai_sdk import WaferClient

with WaferClient(base_url="http://127.0.0.1:8000", timeout=30, llm_timeout=90) as client:
    print("Variant:", client.health().variant)
    result = client.predict("wafer.jpg")
    print("Predicted class:", result.predicted_class)
    print(f"Confidence: {result.confidence:.2%}")
```

The clean-environment demo ran `python sdk/example.py` with the local image `java_client/test.jpg` and returned:

```text
Variant: S
Predicted class: Center
Confidence: 96.22%
```

| SDK method | Endpoint | Result |
| --- | --- | --- |
| `client.health()` | `GET /health` | Service status, model variant and input size. This request skips inference. |
| `client.predict(path)` | `POST /predict` | Predicted class, confidence and per-class probabilities. |
| `client.predict_with_llm(path)` | `POST /predict_with_llm` | Prediction plus `llm_analysis` or a `commentary_error` describing unavailable commentary. |

Both prediction methods upload the image in the multipart field `file`. The SDK distinguishes missing files, timeouts, connection failures, HTTP errors and malformed responses. `WaferHTTPError` exposes `status_code` and `detail`.

##### Validation results and limits

The installed wheel passed the same 25 mocked tests on Python 3.10.6, 3.11.9 and 3.12.14 (75 test executions). The tests covered uploads, response validation, timeouts, transport errors and commentary failures.

Separately, all six live combinations of Python version and model matched the direct `POST /predict` response for the same test image.

| Model | Input size | Predicted class | Confidence |
| --- | --- | --- | ---: |
| EfficientNetV2-S | 384 × 384 | Center | 96.22% |
| EfficientNetV2-M | 480 × 480 | Center | 98.67% |

These confidence values describe one image. They cannot establish which model is more accurate.

During the initial compatibility tests, Ollama had no generation model installed. The SDK preserved the prediction and reported that commentary was unavailable. Successful generation was mocked in those tests. The separate live run below used an installed model.

#### Dynamic model selection and AIGC commentary

In the local Windows demo, the Python SDK selected EfficientNetV2-M and then EfficientNetV2-S on the same FastAPI server without a restart. With `--llm`, the server also asked `llama3.2:3b` through Ollama to generate Traditional Chinese commentary about the predicted class.

**What the model sees.** ONNX Runtime classifies the image. The server prompt gives the language model only the predicted class label. The SDK displays classification confidence separately. The language model receives no image, process measurements or yield records. This workflow does not use the document retrieval or SQL tools in section 7.

**Select a model per request.** The [server](inference_api.py) uses the startup model by default. Prefix `/health`, `/predict` or `/predict_with_llm` with `/models/S` or `/models/M` to select a specific model. For example, `GET /models/M/health` loads M and reports its input size. Run `git lfs pull` before startup so both variants have their ONNX models and label encoders.

##### Run the local demo

Start the updated server as described in section 4 with `OLLAMA_MODEL` set to `llama3.2:3b`. With Ollama running, use a second PowerShell terminal in the project root.

```powershell
# Download once if the model is missing, then warm it up.
ollama pull llama3.2:3b
ollama run llama3.2:3b "簡短介紹半導體晶圓缺陷"

# Choose a classifier for each request.
.\.venv-sdk-demo\Scripts\python.exe sdk/example.py --variant M
.\.venv-sdk-demo\Scripts\python.exe sdk/example.py --variant S

# Request commentary for the M prediction.
.\.venv-sdk-demo\Scripts\python.exe sdk/example.py --variant M --llm
```

Omit `--variant` to use the server default. The first request for another variant loads its model into memory. The server retains both models for subsequent requests.

##### Live result and limitations

For `java_client/test.jpg`, the M run returned **Center (98.67%)** and generated commentary covering the typical pattern, a hypothesis to investigate, possible yield impact and suggested checks. The response acknowledged that yield data was missing, but used the unsupported term “中心流失”. Treat proposed causes as hypotheses requiring engineering review. **The 98.67% score applies only to image classification.** It gives no measure of confidence in a cause, a yield estimate or a recommendation.

An earlier S request exceeded the server’s 30-second Ollama read timeout. The SDK still returned **Center (96.22%)**. After model warm-up, a retry produced commentary. The SDK example allows 240 seconds for the SDK request, but the server’s own 30-second timeout still applies. Check `commentary_error` even when the API returns HTTP 200.

### 5. Run the image inference API with Docker

The current Dockerfile launches Uvicorn on port 8000. Run it as an API service and upload an image by HTTP; do not append an image path to `docker run`.

**Build from the checked-out source — PowerShell**

```powershell
git lfs pull
docker build --build-arg MODEL_VARIANT=S -t wafer-model:S .
docker run --rm -p 127.0.0.1:8000:8000 wafer-model:S
```

Stop any existing service on port 8000 before starting this container. For M, change both the build argument and image tag to M. Send a request from another terminal using the section 4 Java or `curl.exe` command. An image bind mount is unnecessary for HTTP uploads.

Published images can be inspected at [Docker Hub](https://hub.docker.com/r/steven710382/wafer-model/tags). Verify the selected published tag's command and provenance before assuming it matches the current source:

```powershell
docker pull steven710382/wafer-model:S
docker image inspect steven710382/wafer-model:S --format 'Entrypoint={{json .Config.Entrypoint}} Cmd={{json .Config.Cmd}}'
```

If the image starts the API service described above, run:

```powershell
docker run --rm -p 127.0.0.1:8000:8000 steven710382/wafer-model:S
```

This image does not include the React frontend, query API, or Qdrant knowledge index. Image publication alone is not runtime verification. The current build workflow also needs LFS checkout/download configured before it can reliably build with actual LFS model contents.

### 6. Launch the Streamlit query interface

This interface queries existing SQLite records; it does not classify an uploaded image. Run from the project root with both S/M SQLite files present.

Ensure Ollama is running. Run `ollama serve` only if an existing Ollama service or desktop application is not already serving requests. Download the generation model you intend to use:

```powershell
ollama pull llama3.2:3b
# Optional alternative model:
ollama pull qwen2.5-coder:7b

.\venv\Scripts\python.exe -m streamlit run wafer_llm_query/app.py
```

Open http://127.0.0.1:8501 and select the database, Ollama model, and response language.

Use an explicit question, for example:

> Among records where both true_label and pred_label are Donut, list the five lowest anomaly_score values with image_path and anomaly_score.



### 7. Launch the React query interface and RAG/Agent assistant

This application uses FastAPI on port 8001, SQLite for wafer data, Ollama for generation and embeddings, and Qdrant local mode for curated document retrieval. It does not need the ONNX inference API on port 8000.

| Terminal | Responsibility |
|---|---|
| A | Ollama, if started manually |
| B | React-facing FastAPI service on port 8001 |
| C | Vite development server, when using development mode |
| D | Installation, index building, frontend builds, and validation |

**First-time setup — Terminal D, project root**

Use a Python version compatible with the dependencies and a Node.js version supported by the installed Vite release. Create the environment only if it does not already exist:

```powershell
py -m venv .venv-react
.\.venv-react\Scripts\python.exe -m pip install -r requirements-rag.in
ollama pull embeddinggemma
ollama pull llama3.2:3b
ollama pull qwen2.5-coder:7b
```

`requirements-rag.in` includes the React API requirements. Ollama must be running before building the index. With the query API stopped, build from `knowledge/*.md`:

```powershell
$env:OLLAMA_NUM_GPU = '0'
.\.venv-react\Scripts\python.exe -m wafer_llm_query.build_knowledge
```

This example uses CPU inference. Rebuild after changing curated documents or the embedding model; do not rebuild during concurrent API access. The index is generated locally under `.wafer_vectors/` and is not included in Git.

**Build the frontend — Terminal D**

```powershell
cd frontend
npm.cmd ci
npm.cmd run build
cd ..
```

**Start the query API — Terminal B, project root**

```powershell
$env:OLLAMA_NUM_GPU = '0'
$env:OLLAMA_MODEL = 'llama3.2:3b'
.\.venv-react\Scripts\python.exe -m uvicorn wafer_llm_query.react_api:app --host 127.0.0.1 --port 8001
```

Use one API worker for the Qdrant local demonstration. Environment variables set in Terminal D do not automatically apply to Terminal B.

- Built React application: http://127.0.0.1:8001/
- Swagger API documentation: http://127.0.0.1:8001/docs
- Knowledge-index status: http://127.0.0.1:8001/api/knowledge/status

Select S or M, a generation model, and English or Traditional Chinese. Use the SQL query interface for records, RAG for document questions, or Agent for document retrieval and/or SQL. Explicit model selections in requests take precedence over applicable backend defaults.

For frontend development, start Vite in Terminal C instead:

```powershell
cd frontend
npm.cmd run dev
```

Open the URL printed by Vite (normally http://127.0.0.1:5173/); its API proxy targets port 8001. FastAPI and Ollama remain necessary. The built mode does not require Vite. Rebuild after frontend changes and restart the API after backend changes; these API commands do not enable automatic reload.

#### 1.) React query demonstrations

These browser examples show selected datasets, models, prompts,
generated SQL, and returned records. They are separate from the
automated live-validation reports.

##### (i.) Chinese React queries

<img width="1155" height="636" alt="image" src="https://github.com/user-attachments/assets/992af4f3-bb71-46c8-95ef-b0a98a09d440" />
<img width="892" height="789" alt="image" src="https://github.com/user-attachments/assets/6924aa39-95a7-4187-aba4-ce7078db58ed" />
<img width="1145" height="634" alt="image" src="https://github.com/user-attachments/assets/6c8f5c3b-c2a7-45ff-a5de-8800c07c1950" />
<img width="828" height="778" alt="image" src="https://github.com/user-attachments/assets/8e81f616-d1af-4d0e-97f0-c201f25dad5c" />
<img width="1131" height="642" alt="image" src="https://github.com/user-attachments/assets/7349ea7f-0ed9-4ebc-89e0-2dff176703c9" />
<img width="817" height="773" alt="image" src="https://github.com/user-attachments/assets/0c76c101-157f-43c0-a501-e9727a60e567" />
<img width="1127" height="631" alt="image" src="https://github.com/user-attachments/assets/c97e4cb6-f22f-4bad-936c-404557dd10c8" />
<img width="816" height="772" alt="image" src="https://github.com/user-attachments/assets/557ac92b-7464-4d8f-9ad7-8d5cb47d0117" />

##### (ii.) English React queries

<img width="1128" height="631" alt="image" src="https://github.com/user-attachments/assets/f0ea8c86-3833-44b6-afbc-6aa55092bb9e" />
<img width="825" height="777" alt="image" src="https://github.com/user-attachments/assets/5977fbec-27ce-4550-9a71-9a1d4faa7730" />
<img width="1125" height="633" alt="image" src="https://github.com/user-attachments/assets/f319bc8f-e143-47be-bc2c-8711d5d1b77e" />
<img width="823" height="772" alt="image" src="https://github.com/user-attachments/assets/da3e9fde-a608-4318-a8aa-670b1f088222" />
<img width="1122" height="633" alt="image" src="https://github.com/user-attachments/assets/2d6a9dae-34b2-4a3f-8803-3def9707c8d6" />
<img width="814" height="775" alt="image" src="https://github.com/user-attachments/assets/95221ea8-fe79-4131-bdf9-0f8a3d2298eb" />
<img width="1124" height="631" alt="image" src="https://github.com/user-attachments/assets/a85ff3d1-6c57-4310-ac02-6eff6cdad8ef" />
<img width="814" height="774" alt="image" src="https://github.com/user-attachments/assets/d4957c86-6ab6-48fa-ad1b-00c8a3ca6edb" />

##### (iii.) The example of explicit query for the class of Donut

<img width="1547" height="609" alt="image" src="https://github.com/user-attachments/assets/3941d666-8d37-47fd-9326-e14aefd7d114" />
<img width="1302" height="800" alt="image" src="https://github.com/user-attachments/assets/542b80b7-5e44-4ae1-8138-223197694772" />

#### 2.) Swagger API demonstrations

##### Swagger endpoint overview

<img width="1522" height="664" alt="image" src="https://github.com/user-attachments/assets/3872cfbf-b4b4-47c9-b975-35b059cca86c" />

##### (i.) `/api/health` request and response

<img width="1347" height="747" alt="image" src="https://github.com/user-attachments/assets/ead2ae6f-55ee-44d6-b57b-77be1b6942b3" />
<img width="1316" height="933" alt="image" src="https://github.com/user-attachments/assets/a50557ac-3c0b-44d9-a8db-c91af97146af" />

The health response reports API status and model information. `inference_checked: false` means this request did not test model inference.

##### (ii.) `/api/overview` request and response

<img width="1481" height="244" alt="image" src="https://github.com/user-attachments/assets/f6567f04-9575-4de6-92c8-198f45731d6e" />
<img width="1473" height="1127" alt="image" src="https://github.com/user-attachments/assets/b8c7945d-d728-4bdb-95b8-2a8665e00eb6" />

##### (iii.) `/api/query` request and response

<img width="1458" height="994" alt="image" src="https://github.com/user-attachments/assets/ff211ddc-e91c-464c-a0b8-1ca10fad9ce6" />
<img width="1456" height="747" alt="image" src="https://github.com/user-attachments/assets/fe4b8bb9-6823-4514-827b-a5626ee036a9" />

#### 3.) RAG — document explanation

Example question:

> What does a negative anomaly_score mean? Can anomaly_score values
> from S and M be directly compared? Explain the limitations and
> cite the retrieved sources.

The following browser examples show generated answers, retrieved
sources, and any validation warnings or fallback outcomes.
These are separate runs from the automated live-validation report.

##### (i.) English RAG using Llama

<img width="1694" height="633" alt="image" src="https://github.com/user-attachments/assets/dcf42897-6d0a-4348-87b9-b69ed76944e8" />
<img width="1461" height="1023" alt="image" src="https://github.com/user-attachments/assets/2f8ca614-6839-4242-a576-d01fee18f817" />

##### (ii.) English RAG using Qwen

<img width="1681" height="661" alt="image" src="https://github.com/user-attachments/assets/4f4d523e-5839-453f-804b-4d76f3ca74b0" />
<img width="1464" height="1020" alt="image" src="https://github.com/user-attachments/assets/ef31460a-3bc0-43a0-bc3d-a4a40562a66f" />

##### (iii.) Traditional Chinese RAG using Llama — fallback

<img width="1558" height="586" alt="image" src="https://github.com/user-attachments/assets/bc7cb6f4-f880-4ebf-9495-655af7543fae" />
<img width="1336" height="1222" alt="image" src="https://github.com/user-attachments/assets/4515bd82-4ca5-4198-89af-1069f8595b37" />

##### (iv.) Traditional Chinese RAG using Qwen

<img width="1561" height="597" alt="image" src="https://github.com/user-attachments/assets/59703590-ead8-48ac-87e5-04768ca5580f" />
<img width="1339" height="1127" alt="image" src="https://github.com/user-attachments/assets/6832b26e-5d33-4c47-816f-84c149410bfc" />

#### 4.) Agent — record count

Example question:

> Please determine the total number of records in the `wafers`
> table for the currently selected dataset and provide the SQL
> query as evidence.

##### (i.) English Agent count using Llama: answer and SQL evidence

<img width="1553" height="661" alt="image" src="https://github.com/user-attachments/assets/96532dc7-2167-4be7-8434-fa8fc32f3ccc" />
<img width="1331" height="922" alt="image" src="https://github.com/user-attachments/assets/8532c74f-e9fc-48d0-beac-bcee1d1e06d6" />

##### (ii.) English Agent count using Qwen: answer and SQL evidence

<img width="1558" height="650" alt="image" src="https://github.com/user-attachments/assets/6e55da22-0a8d-480f-8076-e775acec54f7" />
<img width="1334" height="920" alt="image" src="https://github.com/user-attachments/assets/2f66c5f1-8ffe-4dea-a198-ae67828218d3" />

#### 5.) Agent — records and document explanation

Example question:

> List the five lowest anomaly_score values where true_label and
> pred_label are both Donut, showing image_path and anomaly_score.
> Explain what a negative anomaly score means.

The reference SQL for the data portion is:

```sql
SELECT image_path, anomaly_score
FROM wafers
WHERE LOWER(true_label) = 'donut'
  AND LOWER(pred_label) = 'donut'
ORDER BY anomaly_score ASC
LIMIT 5;
```

This reference query defines the intended filtering and ordering;
the model-generated SQL must still be checked against it.

Lower Isolation Forest decision-function values indicate greater
model-assessed abnormality within the same trained class-specific
model. Scores are not probabilities or measurements of physical
defect severity. They should not be used to compare severity
directly across classes or S/M models.

The screenshots below retain the actual prompts used in each
browser run; their wording may differ from the compact example above.

##### (i.) Llama combined query: answer, document sources, and SQL results

<img width="1580" height="656" alt="image" src="https://github.com/user-attachments/assets/aa7186d1-8fa8-4ce1-9ee5-7955dd79a232" />
<img width="1352" height="1045" alt="image" src="https://github.com/user-attachments/assets/39aff425-79ac-4173-a9b6-667fe94b44bf" />
<img width="1358" height="1127" alt="image" src="https://github.com/user-attachments/assets/5b21fbab-9bb8-41db-8ea6-dcb32523e3ec" />

**Note** Actual query execution evidence is shown in `[SQL1]`. The generated explanation’s attribution of SQL text to `[K3]` is a citation limitation.

##### (ii.) Qwen combined query: document sources, SQL results, and tool execution record

<img width="1580" height="641" alt="image" src="https://github.com/user-attachments/assets/dcb8be88-240b-4e7b-9fec-e27bcc0d45af" />
<img width="1353" height="1064" alt="image" src="https://github.com/user-attachments/assets/c5d8d7c1-31dd-4d53-8634-77f3b514fd9f" />
<img width="1339" height="1127" alt="image" src="https://github.com/user-attachments/assets/c9db693d-c406-4327-86f5-9a8e07c104ed" />
<img width="1333" height="414" alt="image" src="https://github.com/user-attachments/assets/79c4f600-1e7a-484c-a0d3-3e6f4f4e73d9" />


### 8. Validate application logic and live model results

Run each command separately in Terminal D from the project root. The live stage requires the port 8001 API, Ollama, and a ready knowledge index.

```powershell
$dataset = 'S'                 # Choose S or M
$model = 'llama3.2:3b'         # Or qwen2.5-coder:7b
$modelTag = $model.Replace(':', '-')
$report = "docs/knowledge-live-$dataset-$modelTag-run01.json"

.\.venv-react\Scripts\python.exe -m unittest discover -s tests -v
.\.venv-react\Scripts\python.exe scripts/verify_knowledge_live.py --url http://127.0.0.1:8001 --database $dataset --model $model --output $report
.\.venv-react\Scripts\python.exe scripts/verify_knowledge_live.py --check-only --database $dataset --model $model --output $report
```

Unit tests use mocked model responses and temporary stores. Each live execution sends four prompts for one dataset/model combination: English RAG, Traditional Chinese RAG, English Agent count, and an English Agent combined Donut/document question.

Check-only mode does not call Ollama. It evaluates 12 evidence checks, including count and ordered-row comparisons with the selected SQLite baseline. Keep failures and fallback states in the report. Use a new filename for each recorded run because reusing a path overwrites its contents.

Passing checks does not establish semantic correctness. In particular, `extractive_fallback` is an accepted explicit state: it indicates that source excerpts replaced a rejected or unavailable generated explanation. Browser interaction tests and Linux/deployment tests require separate evidence.


## Recorded validation evidence and limits

The saved report `docs/knowledge-live-validation.json` records dataset S with `llama3.2:3b`. The Agent returned a count of 7,011 and five ordered Donut rows matching the SQLite baseline. Both standalone RAG cases used source-excerpt fallback: the English candidate omitted the requested S/M comparison, and the Chinese candidate repeated the question. 
All 12 automated evidence checks passed, although both standalone RAG generation candidates were rejected. Separate browser demonstrations using Llama and Qwen are not results from this report.

## Training

The model was trained on Kaggle using dual Tesla T4 GPUs. The training notebook (`the-defect-analysis-of-wafer.ipynb`) is included in this repository for reference.

 
