"""MLflow tracking integration for experiment management."""

from importlib import import_module
from typing import Any

from src.tracking.eval_logger import log_eval_to_mlflow
from src.tracking.mlflow_tracker import MLflowTracker, get_tracker
from src.tracking.registry import register_trained_model
from src.tracking.runner import TrainingRunner

# MLflowTrainCallback 会连带加载 transformers（torch / peft），本机要 3 秒左右。
# 界面页只为了读登记便签、查运行状态而导入本包，所以这一个名字改为用到时再加载（R288）；
# 包里其余模块都是轻依赖。
_LAZY: dict[str, tuple[str, str]] = {
    "MLflowTrainCallback": ("src.tracking.callback", "MLflowTrainCallback"),
}


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    return getattr(import_module(module_name), attribute)


__all__ = [
    "MLflowTracker",
    "get_tracker",
    "MLflowTrainCallback",
    "TrainingRunner",
    "log_eval_to_mlflow",
    "register_trained_model",
]
