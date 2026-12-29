import os
from pathlib import Path
from threading import Lock
from typing import Literal
import numpy as np
import joblib
import onnxruntime as ort
from fastapi import FastAPI, UploadFile, File, HTTPException
from starlette.concurrency import run_in_threadpool
import io
import sys
import requests


sys.path.append(os.path.dirname(__file__))
from src.preprocess import preprocess_image_pil

app = FastAPI(title="Wafer Defect Classifier with LLM")

# ---------- Loading ONNX Model ----------
ONNX_PATH = os.environ.get("ONNX_MODEL_PATH")
ENCODER_PATH = os.environ.get("LABEL_ENCODER_PATH")
VARIANT_PATH = os.environ.get("VARIANT_PATH")

if not ONNX_PATH or not ENCODER_PATH or not VARIANT_PATH:
    raise RuntimeError("Missing required environment variables")

ModelVariant = Literal["S", "M"]
_model_lock = Lock()


def load_model(model_path, encoder_path, metadata_path, expected=None):
    with open(metadata_path, encoding="utf-8") as metadata:
        name = metadata.readline().strip()
        size = int(metadata.readline().strip())
    if name not in ("S", "M") or (expected and name != expected):
        raise ValueError(f"Unexpected model variant in {metadata_path}")
    print(f"Loading {name} ONNX model from {model_path}")
    session = ort.InferenceSession(str(model_path))
    labels = joblib.load(encoder_path).classes_.tolist()
    return name, size, session, labels


_default = load_model(ONNX_PATH, ENCODER_PATH, VARIANT_PATH)
variant = _default[0]
_models = {variant: _default}


def get_model(name: ModelVariant):
    # Load each variant once. Never change the default for other requests.
    with _model_lock:
        if name not in _models:
            folder = Path(__file__).resolve().parent / "model" / name
            paths = (folder / "best_model.onnx", folder / "label_encoder.pkl", folder / "variant.txt")
            if not all(path.is_file() for path in paths):
                raise HTTPException(status_code=503, detail=f"Model {name} is unavailable")
            _models[name] = load_model(*paths, expected=name)
        return _models[name]


# ---------- Ollama Setting ----------
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3")

def ask_ollama(prompt: str) -> str:
    try:
        resp = requests.post(OLLAMA_URL, json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False
        }, timeout=30)
        resp.raise_for_status()
        return resp.json().get("response", "")
    except Exception as e:
        return f"LLM 呼叫失敗: {str(e)}"

# ---------- API Endpoints ----------
@app.get("/models/{model_variant}/health")
@app.get("/health")
def health(model_variant: ModelVariant = variant):
    variant_name, target_size, _, _ = get_model(model_variant)
    return {"status": "ok", "variant": variant_name, "target_size": target_size}

def classify(contents: bytes, model_variant: ModelVariant):
    _, target_size, sess, classes = get_model(model_variant)
    with io.BytesIO(contents) as image:
        tensor = preprocess_image_pil(image, target_size)
    probs = sess.run(None, {"input": tensor})[0][0]
    idx = int(np.argmax(probs))
    return {
        "predicted_class": classes[idx],
        "confidence": float(probs[idx]),
        "probabilities": {cls: float(probs[i]) for i, cls in enumerate(classes)}
    }


@app.post("/models/{model_variant}/predict")
@app.post("/predict")
async def predict(file: UploadFile = File(...), model_variant: ModelVariant = variant):
    try:
        return await run_in_threadpool(classify, await file.read(), model_variant)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/models/{model_variant}/predict_with_llm")
@app.post("/predict_with_llm")
async def predict_with_llm(file: UploadFile = File(...), model_variant: ModelVariant = variant):
    result = await predict(file, model_variant)
    pred_class = result["predicted_class"]
    # Keep the classification score in the API response only.
    prompt = f"""你是半導體晶圓缺陷分析助理。影像分類模型預測的類別為「{pred_class}」。
你只收到類別名稱，沒有原始影像、製程參數、量測紀錄或良率資料。
分類信心度只適用於影像分類，不能用來判定成因、預測良率或評估建議的可靠性。
請勿提供信心度、百分比或虛構的製程參數、量測數據及良率數據。

請使用繁體中文與台灣半導體產業常用術語，以四行作答，全文含標題限 300 字以內。
圖樣特徵：說明此類別的一般特徵，避免聲稱已檢視本片影像。
待驗證假設：最多提出一項可能的製程成因，明確標示為假設。資料不足時請說明，勿推定根因。
潛在良率影響：僅以條件式描述，說明缺少哪些資料，不能斷定本片良率已下降。
檢查與驗證：提出具體的比對方法，說明哪些證據可支持或排除上述假設。"""
    result["llm_analysis"] = await run_in_threadpool(ask_ollama, prompt)
    return result

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)