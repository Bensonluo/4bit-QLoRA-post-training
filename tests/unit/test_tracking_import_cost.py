"""R288：界面页只为了读一条登记便签而导入 `src.tracking`，不该连带加载 transformers / peft。

真实浏览器里注册表页等几秒才出内容，大头就是这条导入链（本机实测约 3 秒，改后 0.65 秒）。
用子进程量，因为当前测试进程早就加载了这些库。
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# R289：torch 也算重型——它原本经 `src.utils` 包（platform_utils 顶部导入）被加载。
HEAVY = ("transformers", "peft", "trl", "bitsandbytes", "torch")


def _modules_after(code: str) -> set[str]:
    probe = f"import sys; {code}; print('\\n'.join(m.split('.')[0] for m in sys.modules))"
    out = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", probe],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    return set(out.stdout.split())


def test_reading_a_registry_note_does_not_load_training_libraries() -> None:
    loaded = _modules_after("import src.tracking.registry")
    assert not set(HEAVY) & loaded, sorted(set(HEAVY) & loaded)


def test_merging_through_the_registry_module_still_works() -> None:
    """registry.merge_adapter_to_dir 改成转发函数；真合并时拿到的仍是 merger 里的那个。"""
    import src.models.merger as merger
    import src.tracking.registry as registry

    calls: list[tuple] = []
    real = merger.merge_adapter_to_dir
    monkey = lambda *a, **k: calls.append((a, k)) or "merged-dir"  # noqa: E731
    merger.merge_adapter_to_dir = monkey
    try:
        assert registry.merge_adapter_to_dir("a", out_dir="b") == "merged-dir"
    finally:
        merger.merge_adapter_to_dir = real
    assert calls == [(("a",), {"out_dir": "b"})]


def test_importing_the_tracking_package_does_not_load_training_libraries() -> None:
    loaded = _modules_after("import src.tracking")
    assert not set(HEAVY) & loaded, sorted(set(HEAVY) & loaded)


def test_package_attributes_are_still_available_after_a_lazy_import() -> None:
    out = subprocess.run(
        [
            sys.executable,
            "-W",
            "ignore",
            "-c",
            "import src.tracking as t; "
            "print(t.MLflowTrainCallback.__name__, t.get_tracker.__name__, "
            "t.register_trained_model.__name__)",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    assert out.stdout.split() == ["MLflowTrainCallback", "get_tracker", "register_trained_model"]
