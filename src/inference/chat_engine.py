"""加载模型并对话：底座 + LoRA adapter（可选）→ 合并 → chat template 生成。

对齐 LLaMA-Factory WebUI Chat 的默认形态（HF 引擎，
``model_name_or_path`` + ``adapter_name_or_path``）：底座走本仓库平台感知的
``load_model_and_tokenizer``，adapter 用 peft 包装后 ``merge_and_unload``
（等效「合并导出后部署」，生成更快）。

生成走 **流式**（HF ``TextIteratorStreamer`` + 后台线程，Streamlit
``st.write_stream`` 的标准接法，见官方 docs 与 streamers.py 源码）：
``stream_reply`` 逐块 yield 新增文本，``skip_prompt=True`` 由 streamer
负责只给生成段——chat template 时代不再需要字符串前缀剥离。

重依赖（torch/transformers/peft）一律在函数内延迟导入：模块本身可被
无 GPU 环境与单测安全 import（与 ``src/data/preflight.py`` 同一守卫约定）。
"""

from __future__ import annotations

import csv
import re
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def load_chat_model(base_model: str, adapter_path: str | None = None) -> tuple[Any, Any]:
    """加载底座（不量化，方便合并）+ 可选 adapter，返回 (model, tokenizer）。"""
    from pathlib import Path

    from peft import PeftModel

    from config.base import ModelConfig
    from src.models.loader import load_model_and_tokenizer
    from src.utils.hf_refs import expand_user_ref

    adapter_ref: str | None = None
    if adapter_path:
        # adapter 路径 ~ 展开（R115 obs-2 → R116 收口；先例
        # domains/medical_entity/eval/models.py RealFinetunedModel._load）：
        # 手输 ~/... 不展开会被 PeftModel 当 repo id 拒收；HF 名逐字节透传无损。
        adapter_ref = expand_user_ref(adapter_path)
        # 绝对路径 = 本机目录引用 → 预检 fail-fast（R117）：底座下载/加载是
        # 分钟级等待，坏 adapter 路径必须在它之前报错（st.cache_resource 不
        # 缓存失败，重试每次重付等待）。仅用 Path 做谓词（is_absolute/is_dir/
        # exists），不做字符串变异——R115 教训：str(Path(x)) 会毁 HF repo id。
        # 非绝对路径（HF repo id/相对路径）透传不检查，迟到报错维持。
        local_ref = Path(adapter_ref)
        if local_ref.is_absolute():
            if not local_ref.is_dir():
                # 「或不是目录」：用户可能粘贴的是文件(如 adapter_model.safetensors)
                # 而非 adapter 目录——r117-reviewer nit-2 文案精确性采纳
                raise FileNotFoundError(
                    f"LoRA adapter 路径不存在或不是目录：{adapter_path}"
                    " —— 请检查手输路径，或回到上方列表选择本机训练产物。"
                )
            if not (local_ref / "adapter_config.json").exists():
                raise ValueError(
                    f"该目录不是 LoRA adapter（缺 adapter_config.json）：{adapter_path}"
                    " —— 已合并的完整模型请改填「底座模型」框，不填 adapter。"
                )

    # ~ 展开成 home；HF 名逐字节透传（不过 Path()——Windows 下 / 会被换成 \
    # 毁 repo id，R115 expand_user_ref）
    base_ref = expand_user_ref(base_model)
    config = ModelConfig(name=base_ref, quantization_bits=None)
    model, tokenizer = load_model_and_tokenizer(config)

    if adapter_ref:
        peft_model: Any = PeftModel.from_pretrained(model, adapter_ref)
        model = peft_model.merge_and_unload()

    model.eval()
    return model, tokenizer


def stream_reply(
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, str]],
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
    enable_thinking: bool = False,
    timeout: float = 300.0,
    prompt_text: str | None = None,
) -> Iterator[str]:
    """流式一轮对话生成：逐块 yield 新增文本，结束即返回。

    ``prompt_text`` 给出时直接 tokenize 这段文本,不套对话模板——用于按
    「指令→答案」格式(如 Alpaca)训练的模型,保证输入格式与训练时一致。

    ``enable_thinking`` 透传给 chat template（Qwen3 系列支持；其他模板
    的 jinja 会忽略未使用变量，安全）。``timeout`` 是 streamer 队列的取数
    超时——生成线程若异常死亡，队列永远收不到停止信号，靠它打破僵局
    （transformers streamers.py 文档明示该用途）。
    """
    import queue
    import threading

    from transformers import TextIteratorStreamer

    # 新版 transformers 默认 return_dict=True：返回 BatchEncoding（dict-like），
    # 直接 .shape 会走 __getattr__ 抛空消息 AttributeError——必须按键取值
    if prompt_text is None:
        encoded = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            enable_thinking=enable_thinking,
            return_dict=True,
        )
    else:
        encoded = tokenizer(prompt_text, return_tensors="pt")
    input_ids = encoded["input_ids"].to(model.device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(model.device)

    streamer = TextIteratorStreamer(
        tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=timeout
    )
    thread_error: list[BaseException] = []

    def _worker() -> None:
        import torch

        try:
            with torch.no_grad():
                model.generate(
                    input_ids,
                    attention_mask=attention_mask,
                    streamer=streamer,
                    max_new_tokens=max_new_tokens,
                    do_sample=temperature > 0,
                    temperature=temperature if temperature > 0 else None,
                    top_p=top_p,
                    pad_token_id=tokenizer.pad_token_id,
                )
        except BaseException as exc:  # 线程内异常不会自己传到主线程——记录供诊断
            thread_error.append(exc)

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    try:
        yield from streamer
    except queue.Empty:
        reason = (
            repr(thread_error[0]) if thread_error else f"Generation timed out after {timeout:.0f}s"
        )
        raise RuntimeError(f"生成失败：{reason}") from None
    finally:
        thread.join(timeout=1.0)
    if thread_error:
        # 迭代结束但线程标记了异常（如 generate 尾部抛错）——如实上报
        raise RuntimeError(f"生成失败：{thread_error[0]!r}")


def generate_reply(
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, str]],
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
    enable_thinking: bool = False,
) -> str:
    """非流式便捷封装：拼接 ``stream_reply`` 的全部文本块。"""
    return "".join(
        stream_reply(
            model,
            tokenizer,
            messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            enable_thinking=enable_thinking,
        )
    )


BATCH_TRIAL_CAP = 10


def parse_batch_lines(text: str, limit: int = BATCH_TRIAL_CAP) -> list[str]:
    """批量试用的输入:每行一条,去掉首尾空白和空行,最多 ``limit`` 条。"""
    lines = [line.strip() for line in text.splitlines()]
    return [line for line in lines if line][: max(limit, 0)]


def split_expected(line: str) -> tuple[str, str | None]:
    """拆开批量试用的一行:``输入 | 期望答案``(半角、全角竖线都认)。

    只按第一个竖线拆,期望答案里可以再出现竖线;没写或写空时期望为 None。
    """
    _input, _sep, _rest = line.replace("｜", "|").partition("|")
    expected = _rest.strip() or None
    return _input.strip(), expected


_BATCH_COLUMNS = ("输入", "模型输出", "期望答案", "对得上吗")


def rows_to_csv(rows: list[dict[str, Any]], meta: Mapping[str, object] | None = None) -> str:
    """批量试用结果转 CSV。

    ``meta`` 是这批结果的生成条件(模型、共用任务说明、生成长度、温度),放在最前面的列,
    每行都带——拿到文件的人不看页面也知道这批是在什么条件下跑的。
    内部字段(下划线开头)不导出。
    """
    import csv
    import io

    conditions = list(meta or {})
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\r\n")
    writer.writerow([*conditions, *_BATCH_COLUMNS])
    for row in rows:
        cells = [str(meta.get(c, "")) if meta else "" for c in conditions]
        writer.writerow(
            [
                *cells,
                *["" if row.get(c) is None else str(row.get(c)) for c in _BATCH_COLUMNS],
            ]
        )
    return buffer.getvalue()


def save_batch_csv(project_root: Path, csv_text: str, now: Callable[[], str] | None = None) -> Path:
    """把一批试用结果存到 ``outputs/trials/batch-trial-<时间>.csv``,返回路径。

    ``now`` 给出 ``YYYYmmdd-HHMMSS`` 形式的时间(可注入,便于测试);同一秒再存一次时
    在文件名后加序号,不覆盖已有的文件。
    """
    from datetime import datetime

    stamp = now() if now else datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = project_root / "outputs" / "trials"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"batch-trial-{stamp}.csv"
    serial = 1
    while path.exists():
        serial += 1
        path = folder / f"batch-trial-{stamp}-{serial}.csv"
    path.write_bytes(csv_text.encode("utf-8-sig"))
    return path


@dataclass(frozen=True)
class SavedTrial:
    """一份已保存的批量试用结果的概要。"""

    path: Path
    stamp: str
    n_rows: int
    same: int
    graded: int
    model: str


def list_saved_trials(project_root: Path, limit: int = 10) -> list[SavedTrial]:
    """``outputs/trials/`` 里已保存的批量试用,新的在前,最多 ``limit`` 份。

    按文件名里的时间排序;读不了或不是批量试用格式的文件跳过。
    """
    folder = project_root / "outputs" / "trials"
    try:
        paths = sorted(folder.glob("batch-trial-*.csv"), reverse=True)[: max(limit, 0)]
    except OSError:
        return []
    trials: list[SavedTrial] = []
    for path in paths:
        try:
            rows, meta = load_saved_trial(path)
        except (OSError, UnicodeError, csv.Error, ValueError):
            continue
        graded = [row for row in rows if row["_expected"] is not None]
        trials.append(
            SavedTrial(
                path=path,
                stamp=_trial_stamp(path.stem),
                n_rows=len(rows),
                same=sum(1 for row in graded if row["对得上吗"] == "✅ 一致"),
                graded=len(graded),
                model=str(meta.get("模型", "")),
            )
        )
    return trials


def load_saved_trial(path: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """读回一份已保存的批量试用:返回 (结果表的行, 生成条件)。格式不对时抛 ValueError。"""
    import csv

    with open(path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        names = reader.fieldnames or []
        missing = [c for c in _BATCH_COLUMNS if c not in names]
        if missing:
            raise ValueError(f"不是批量试用结果文件,缺少列: {missing}")
        raw = list(reader)
    first = list(_BATCH_COLUMNS)
    extra = [n for n in names if n not in first and n]
    rows = [
        {
            **{c: (record.get(c) or "") for c in first},
            "_expected": (record.get("期望答案") or "") or None,
        }
        for record in raw
    ]
    meta = {n: str(record.get(n) or "") for n in extra for record in raw[:1]}
    return rows, meta


def delete_saved_trial(path: Path, project_root: Path) -> bool:
    """删除一份已保存的批量试用;只认 ``outputs/trials/`` 里面的文件。

    路径不在该目录内(含 ``..`` 逃逸)或文件已不存在时返回 False,不动任何东西。
    """
    folder = (project_root / "outputs" / "trials").resolve()
    target = path.resolve()
    if target.parent != folder or not target.name.startswith("batch-trial-"):
        return False
    try:
        target.unlink()
    except OSError:
        return False
    return True


def compare_trials(
    rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]]
) -> tuple[list[dict[str, str]], str]:
    """把两份批量试用按「输入」对齐,逐题并排。

    返回 (对比表的行, 一句合计)。两份里出现过的每条输入各占一行,甲的顺序在前、乙多出来的接在后面;
    某一边没有这条时写「（没有这条）」。合计里的 a / n 只算各自写了期望的题。
    """
    by_a = {str(r["输入"]): r for r in rows_a}
    by_b = {str(r["输入"]): r for r in rows_b}
    order = list(dict.fromkeys([*by_a, *by_b]))
    missing = "（没有这条）"
    table = [
        {
            "输入": ask,
            "甲 输出": str(by_a[ask]["模型输出"]) if ask in by_a else missing,
            "甲 对得上吗": str(by_a[ask]["对得上吗"]) if ask in by_a else missing,
            "乙 输出": str(by_b[ask]["模型输出"]) if ask in by_b else missing,
            "乙 对得上吗": str(by_b[ask]["对得上吗"]) if ask in by_b else missing,
        }
        for ask in order
    ]

    def _tally(rows: list[dict[str, Any]]) -> str:
        graded = [r for r in rows if r["_expected"] is not None]
        same = sum(1 for r in graded if r["对得上吗"] == "✅ 一致")
        return f"{same} / {len(graded)}"

    summary = f"完全一致：甲 {_tally(rows_a)}，乙 {_tally(rows_b)}（只算各自写了期望的题）"
    return table, summary


_STAMP_PATTERN = re.compile(r"^(\d{8}-\d{6})(?:-\d+)?$")


def _trial_stamp(stem: str) -> str:
    """文件名里的时间:``batch-trial-20261219-014000-2`` → ``20261219-014000``。"""
    matched = _STAMP_PATTERN.match(stem.removeprefix("batch-trial-"))
    return matched.group(1) if matched else stem.removeprefix("batch-trial-")
