"""What a prepared model directory is, read from metadata only.

``status`` in :mod:`src.workbench.local_models` answers "are the files complete".
That is a different question from "can this be fine-tuned as a base": a complete
embedding model or MLX-format conversion is ``available`` and still not a candidate.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

LANGUAGE_MODEL = "language_model"
EMBEDDING = "embedding"
MLX = "mlx"
UNKNOWN = "unknown"

KIND_LABELS = {
    LANGUAGE_MODEL: "语言模型",
    EMBEDDING: "嵌入模型",
    MLX: "MLX 格式",
    UNKNOWN: "未识别类型",
}
KIND_REASONS = {
    EMBEDDING: "嵌入模型输出向量，不能作为微调基座。",
    MLX: "MLX 格式权重，本产品的训练与推理走 transformers，读不了它。",
}
_EMBEDDING_LAYOUT = ("modules.json", "sentence_bert_config.json")
_CAUSAL_SUFFIXES = ("ForCausalLM", "ForConditionalGeneration")


def classify_model(directory: Path, config: Mapping | None) -> tuple[str, str | None]:
    """Return ``(kind, kind_reason)`` without opening any weight file.

    ``kind_reason`` is ``None`` for the kinds that stay selectable: the language
    models, and the ones the rules below do not recognise.
    """
    if any((directory / name).exists() for name in _EMBEDDING_LAYOUT):
        return EMBEDDING, KIND_REASONS[EMBEDDING]
    architectures = (config or {}).get("architectures")
    names = (
        [item for item in architectures if isinstance(item, str)]
        if isinstance(architectures, list)
        else []
    )
    if names and all(name in {"BertModel", "XLMRobertaModel"} for name in names):
        return EMBEDDING, KIND_REASONS[EMBEDDING]
    quantization = (config or {}).get("quantization")
    if isinstance(quantization, Mapping) and "mode" in quantization:
        return MLX, KIND_REASONS[MLX]
    if any(name.endswith(_CAUSAL_SUFFIXES) for name in names):
        return LANGUAGE_MODEL, None
    return UNKNOWN, None
