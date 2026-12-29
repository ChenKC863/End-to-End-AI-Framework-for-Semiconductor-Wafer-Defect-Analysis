from importlib.metadata import version

from .client import (
    WaferClient, Health, Prediction, CommentaryPrediction,
    WaferError, WaferTimeout, WaferConnectionError, WaferHTTPError,
    InvalidResponse, ImageNotFound,
)

__version__ = version("wafer-ai-sdk")
__all__ = [
    "WaferClient", "Health", "Prediction", "CommentaryPrediction",
    "WaferError", "WaferTimeout", "WaferConnectionError", "WaferHTTPError",
    "InvalidResponse", "ImageNotFound", "__version__",
]
