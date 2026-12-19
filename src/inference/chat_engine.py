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
import json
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


def table_to_csv(rows: list[dict[str, Any]], meta: Mapping[str, object] | None = None) -> str:
    """任意结果表转 CSV:列 = 第一行的键(保持顺序),内部字段(下划线开头)不导出。

    ``meta`` 同 ``rows_to_csv``:生成条件放最前面的列,每行都带。
    """
    import csv
    import io

    columns = [k for k in (rows[0] if rows else {}) if not str(k).startswith("_")]
    conditions = list(meta or {})
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\r\n")
    writer.writerow([*conditions, *columns])
    for row in rows:
        cells = [str(meta.get(c, "")) if meta else "" for c in conditions]
        writer.writerow([*cells, *["" if row.get(c) is None else str(row.get(c)) for c in columns]])
    return buffer.getvalue()


_WRONG_MARKS = ("❌", "⚠️")
_SHEET_COLUMNS = ("输入", "模型现在的输出", "期望答案（如有）", "正确答案（请填写）")
_SHEET_OPTIONAL = ("模型", "记下时间")  # 有行带这两项时才加列
_SAME, _PARTIAL, _DIFFERENT, _UNGRADED = (
    "✅ 一致",
    "⚠️ 包含期望答案，但不完全一致",
    "❌ 不一致",
    "（没写期望）",
)
_EDGE_PUNCT = ".,;:!?。，；：！？、\"'"


def _norm_answer(text: str) -> str:
    """比对前先抹平不影响答案的写法:首尾空白、句末标点、连续空格、大小写。"""
    return " ".join(text.strip().strip(_EDGE_PUNCT).casefold().split())


def grade_row(output: str, expected: str | None) -> str:
    """给一条输出判级:一致 / 包含但不完全一致 / 不一致 / 没写期望。

    「一致」忽略首尾空格、句末标点和大小写——``L8。`` 与 ``L8`` 算同一答案;
    「包含」仍然按原文字面比,不给宽松。
    """
    if expected is None:
        return _UNGRADED
    if _norm_answer(output) == _norm_answer(expected):
        return _SAME
    if expected in output:
        return _PARTIAL
    return _DIFFERENT


def wrong_rows_sheet(rows: list[dict[str, Any]]) -> str:
    """答错或答得不完全的题,做成交给填写人核对的清单。

    只有「❌ 不一致」「⚠️ 包含期望答案，但不完全一致」的行进清单;末列「正确答案（请填写）」留空,
    由了解业务的人来填。没写期望的行不进——它们还不知道对错。
    行里带「模型」「记下时间」时,清单末尾加这两列。
    """
    import csv
    import io

    wrong = [row for row in rows if str(row.get("对得上吗", "")).startswith(_WRONG_MARKS)]
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\r\n")
    extra = [k for k in _SHEET_OPTIONAL if any(k in row for row in wrong)]
    writer.writerow([*_SHEET_COLUMNS, *extra])
    for row in wrong:
        expected = row.get("_expected")
        # 批量试用的行叫「模型输出」,对话里记下的行叫「模型现在的输出」
        output = row["模型现在的输出"] if "模型现在的输出" in row else row.get("模型输出", "")
        writer.writerow(
            [
                str(row.get("输入", "")),
                str(output),
                "" if expected is None else str(expected),
                "",
                *[str(row.get(k, "")) for k in extra],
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

    按文件名里的 (时间, 同一秒内的序号) 从新到旧;读不了或不是批量试用格式的文件跳过。
    """
    folder = project_root / "outputs" / "trials"
    try:
        # 按 (时间, 同一秒内的序号) 倒序:同一秒存的第 2 份比「.csv」更新,按文件名倒序会排错
        paths = sorted(folder.glob("batch-trial-*.csv"), key=_trial_sort_key, reverse=True)[
            : max(limit, 0)
        ]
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


NOTED_WRONG_NOTE = "noted-wrong.json"
_NOTED_FIELDS = ("输入", "模型现在的输出")


def load_noted_wrong(project_root: Path) -> list[dict[str, Any]]:
    """读回记下的答错题;文件不存在或读不懂时当空的。回复编号不落盘(下次打开时回复已不在)。"""
    path = Path(project_root) / "outputs" / "trials" / NOTED_WRONG_NOTE
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [
        {
            "输入": str(item.get("输入", "")),
            "模型现在的输出": str(item.get("模型现在的输出", "")),
            "_expected": None,
            "对得上吗": "❌ 不一致",
            "_noted_at": str(item.get("_noted_at", "")),
            "_模型": str(item.get("_模型", "")),
            "_指令": str(item.get("_指令", "")),
            "_输入": str(item.get("_输入", "")),
        }
        for item in raw
        if isinstance(item, dict) and all(item.get(k) for k in _NOTED_FIELDS)
    ]


def save_noted_wrong(
    project_root: Path, notes: list[dict[str, Any]], now: Callable[[], str] | None = None
) -> Path:
    """把记下的答错题整份写到 ``outputs/trials/noted-wrong.json``;空列表 = 删掉记录。

    写失败抛出去,由页面提示(没存上盘不该悄悄过)。每条题各自的记下时间保留,新记的用本次时间。
    """
    path = Path(project_root) / "outputs" / "trials" / NOTED_WRONG_NOTE
    from datetime import datetime

    stamp = now() if now else datetime.now().strftime("%Y%m%d-%H%M%S")
    payload = [
        {k: str(note.get(k, "")) for k in (*_NOTED_FIELDS, "_noted_at", "_模型", "_指令", "_输入")}
        | {"_noted_at": str(note.get("_noted_at") or stamp)}
        for note in notes
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


_GENERIC_LEAVES = ("model", "checkpoint")


def _safe_stem(name: str) -> str:
    """模型路径 → 能当文件名的一段:取末级目录名,只留字母数字和 ``- _ .``。

    末级是泛称(训练页产物都在 ``…/<训练编号>/model`` 下)时带上上一级,免得不同训练挤进同一个文件;
    checkpoint-123 这类带编号的也算泛称。
    """
    path = Path(str(name))
    stem = path.name or "model"
    if stem == "model" or stem.startswith("checkpoint"):
        stem = f"{path.parent.name}-{stem}" if path.parent.name else stem
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-") or "model"
    return cleaned


def corrections_path(project_root: Path, model_label: str) -> Path:
    """某个模型的补充训练数据文件:``outputs/corrections/<模型>.json``。"""
    return Path(project_root) / "outputs" / "corrections" / f"{_safe_stem(model_label)}.json"


def load_corrections(path: Path) -> list[dict[str, str]]:
    """读回一个补充训练数据文件(Alpaca 列表的 JSON);不存在或读不懂时当空的。"""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [dict(item) for item in raw if isinstance(item, dict)] if isinstance(raw, list) else []


def append_correction(project_root: Path, model_label: str, row: dict[str, str]) -> Path:
    """把一道改对的题追加到 ``outputs/corrections/<模型>.json``(Alpaca 格式,训练页可直接用)。

    一行 = 指令 / 输入 / 输出;输出为空的行不收(还没改对,不该进训练数据)。
    写失败抛出去,由页面提示。
    """
    instruction, source, output = (
        str(row.get(k, "")).strip() for k in ("instruction", "input", "output")
    )
    if not output:
        raise ValueError("正确答案为空：还没填答案的题不能补进训练数据")
    record = {"instruction": instruction, "input": source, "output": output}
    path = Path(project_root) / "outputs" / "corrections" / f"{_safe_stem(model_label)}.json"
    rows = [*load_corrections(path), record]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def replace_correction(
    project_root: Path, model_label: str, row: dict[str, str]
) -> tuple[list[dict[str, str]], int]:
    """用 ``row`` 替换同一道题答案不同的行:返回 (整个文件, 拿掉了几行)。

    这道题答案相同的行不动;答案为空时报错,文件不变。
    """
    record = {k: str(row.get(k, "")).strip() for k in ("instruction", "input", "output")}
    if not record["output"]:
        raise ValueError("正确答案为空：还没填答案的题不能补进训练数据")
    path = Path(project_root) / "outputs" / "corrections" / f"{_safe_stem(model_label)}.json"
    rows = load_corrections(path)
    same_question = [
        r
        for r in rows
        if (r["instruction"], r["input"]) == (record["instruction"], record["input"])
    ]
    kept = [r for r in rows if r not in same_question or r["output"] == record["output"]]
    kept.append(record)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(kept, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return kept, len(rows) - (len(kept) - 1)


def has_correction(path: Path, row: dict[str, str]) -> bool:
    """这个补充数据文件里是否已有一模一样的一行(指令 / 输入 / 输出三项都相同)。"""
    target = {k: str(row.get(k, "")).strip() for k in ("instruction", "input", "output")}
    return any(
        {k: str(item.get(k, "")) for k in target} == target for item in load_corrections(path)
    )


def remove_correction(path: Path, index: int) -> list[dict[str, str]]:
    """删掉补充数据文件里的第 index 行,返回剩下的行;删到空时把文件也拿掉。下标越界时什么都不动。"""
    rows = load_corrections(path)
    if not 0 <= index < len(rows):
        return rows
    kept = [r for _i, r in enumerate(rows) if _i != index]
    if kept:
        path.write_text(json.dumps(kept, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        path.unlink()
    return kept


def update_correction(path: Path, index: int, output: str) -> list[dict[str, str]]:
    """把第 index 行的答案换成 output,返回整个文件;下标越界时什么都不动,答案为空时报错。"""
    answer = output.strip()
    if not answer:
        raise ValueError("答案不能为空")
    rows = load_corrections(path)
    if not 0 <= index < len(rows):
        return rows
    kept = [{**r, "output": answer} if _i == index else r for _i, r in enumerate(rows)]
    path.write_text(json.dumps(kept, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return kept


def conflicting_answer(path: Path, row: dict[str, str], skip: int | None = None) -> str:
    """同一道题(指令 / 输入相同)在这个文件里存过的不一样的答案;没有冲突时为空串。

    ``skip`` 是正在改的那一行的下标:改答案时要跳过它自己,不然它自己就算「另一个答案」。
    """
    question = ("instruction", "input")
    target = {k: str(row.get(k, "")).strip() for k in question}
    output = str(row.get("output", "")).strip()
    for _i, item in enumerate(load_corrections(path)):
        if _i == skip:
            continue
        if {k: str(item.get(k, "")) for k in question} == target and str(
            item.get("output", "")
        ).strip() != output:
            return str(item.get("output", ""))
    return ""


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
            # 末列:两边输出是否相同(去首尾空白后比;某边没有这条算不同)
            "两边一样吗": (
                "一样"
                if ask in by_a
                and ask in by_b
                and str(by_a[ask]["模型输出"]).strip() == str(by_b[ask]["模型输出"]).strip()
                else "不一样"
            ),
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


def _trial_sort_key(path: Path) -> tuple[str, int]:
    """文件 → (时间, 同一秒内的序号);没有序号的当第 1 份。"""
    body = path.stem.removeprefix("batch-trial-")
    matched = _STAMP_PATTERN.match(body)
    if not matched:
        return ("", 0)
    serial = re.search(r"-(\d+)$", body[matched.end(1) :])
    return (matched.group(1), int(serial.group(1)) if serial else 1)


def _trial_stamp(stem: str) -> str:
    """文件名里的时间:``batch-trial-20261219-014000-2`` → ``20261219-014000``。"""
    matched = _STAMP_PATTERN.match(stem.removeprefix("batch-trial-"))
    return matched.group(1) if matched else stem.removeprefix("batch-trial-")
