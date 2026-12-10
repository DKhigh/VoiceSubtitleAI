from typing import Optional
from pydantic import BaseModel, Field

DEFAULT_MODEL_ID = "CohereLabs/cohere-transcribe-2.0@4bit"

MODEL_CATALOG = {
    "CohereLabs/cohere-transcribe-2.0@4bit": {
        "repoId": "CohereLabs/cohere-transcribe-2.0",
        "quantization": "4bit",
        "label": "Cohere Transcribe 2 (2B · 4-bit 절약)",
        "shortName": "Cohere Transcribe 2 (2B 4-bit)",
        "cudaBatchSize": 2,
    },
    "CohereLabs/cohere-transcribe-2.0": {
        "repoId": "CohereLabs/cohere-transcribe-2.0",
        "quantization": None,
        "label": "Cohere Transcribe 2 (2B · 원본 고정확도)",
        "shortName": "Cohere Transcribe 2 (2B)",
        "cudaBatchSize": 2,
    },
    "CohereLabs/cohere-transcribe-2.0-nano": {
        "repoId": "CohereLabs/cohere-transcribe-2.0-nano",
        "quantization": None,
        "label": "Cohere Transcribe 2 Nano (450M · 빠름)",
        "shortName": "Cohere Transcribe 2 Nano",
        "cudaBatchSize": 4,
    },
}


def get_model_info(target_model_id: Optional[str]) -> dict:
    if target_model_id and target_model_id in MODEL_CATALOG:
        return MODEL_CATALOG[target_model_id]
    return MODEL_CATALOG[DEFAULT_MODEL_ID]


def get_batch_size_for_model(target_model_id: Optional[str]) -> int:
    return int(get_model_info(target_model_id)["cudaBatchSize"])


class ClientRegRequest(BaseModel):
    client_id: str = Field(..., min_length=1, max_length=64)
    pid: Optional[int] = None


class SwitchModelRequest(BaseModel):
    model_id: str = Field(..., min_length=1)
