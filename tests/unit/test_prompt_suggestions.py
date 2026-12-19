"""模型试用页的起步提示(R204):从模型自己训练用的数据里取输入当示例问题。

纯文件系统、不加载模型;拿不到就返回空,页面照旧不出提示。
"""

import json
from pathlib import Path

from src.inference.prompt_suggestions import (
    Suggestion,
    expected_rows,
    suggest_prompts,
    training_protocol_for,
)


def _labels(result):
    return result[0] and [s.label for s in result[0]]


def _run(root: Path, run_id: str, dataset: Path, out: Path | None = None, merged=False):
    out = out or root / "outputs" / "sft" / run_id
    out.mkdir(parents=True, exist_ok=True)
    cfg = root / "outputs" / "configs" / f"{run_id}.yaml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(
        "model:\n  name: Qwen/Qwen2.5-0.5B-Instruct\n"
        f"training:\n  output_dir: {out if not merged else 'outputs/merged/' + run_id}\n"
        f"data:\n  dataset_name: {dataset}\n",
        encoding="utf-8",
    )
    meta_path = root / "outputs" / ".run_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta[run_id] = {"technique": "sft", "config_path": str(cfg), "returncode": 0}
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    return out


def test_alpaca_dataset_yields_instruction_prompts(tmp_path: Path):
    ds = tmp_path / "data" / "train.jsonl"
    ds.parent.mkdir()
    ds.write_text(
        "\n".join(
            json.dumps(r, ensure_ascii=False)
            for r in (
                {"instruction": "供应商「华为技术有限公司」对应哪个标准名？", "output": "华为"},
                {"instruction": "Same question", "output": "b"},
                {"instruction": "Same question", "output": "c"},
                {"instruction": "", "output": "d"},
                {"instruction": "第三个不同的输入", "output": "e"},
                {"instruction": "第四个不同的输入", "output": "f"},
            )
        ),
        encoding="utf-8",
    )
    out = _run(tmp_path, "run-a", ds)
    prompts, source = suggest_prompts(out, tmp_path)
    assert _labels((prompts, source)) == [
        "供应商「华为技术有限公司」对应哪个标准名？",
        "Same question",
        "第三个不同的输入",
    ], "最多 3 条、去重、跳过空输入、保持数据顺序"
    assert source == "train.jsonl"


def test_messages_dataset_yields_first_user_turn(tmp_path: Path):
    ds = tmp_path / "data" / "train.json"
    ds.parent.mkdir()
    ds.write_text(
        json.dumps(
            [
                {
                    "messages": [
                        {"role": "system", "content": "系统提示"},
                        {"role": "user", "content": "帮我查工单 GD-001"},
                        {"role": "assistant", "content": "GD-001"},
                    ]
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    out = _run(tmp_path, "run-a", ds)
    prompts, _ = suggest_prompts(out, tmp_path)
    assert prompts == [Suggestion("帮我查工单 GD-001", "帮我查工单 GD-001")], (
        "只取用户那一轮,不带系统提示和答案"
    )


def test_checkpoint_subdir_and_merged_dir_resolve_to_the_run(tmp_path: Path):
    ds = tmp_path / "data" / "train.jsonl"
    ds.parent.mkdir()
    ds.write_text(json.dumps({"instruction": "问题一", "output": "a"}) + "\n", encoding="utf-8")
    out = _run(tmp_path, "run-a", ds)
    ckpt = out / "checkpoint-10"
    ckpt.mkdir()
    assert _labels(suggest_prompts(ckpt, tmp_path)) == ["问题一"], (
        "checkpoint-* 子目录也归到同一次训练"
    )
    _run(tmp_path, "run-b", ds, merged=True)
    merged = tmp_path / "outputs" / "merged" / "run-b"
    merged.mkdir(parents=True)
    assert _labels(suggest_prompts(merged, tmp_path)) == ["问题一"], "合并产物按 run_id 找回源训练"


def test_nothing_usable_returns_empty(tmp_path: Path):
    ds = tmp_path / "data" / "train.jsonl"
    ds.parent.mkdir()
    ds.write_text(json.dumps({"output": "只有答案"}) + "\n", encoding="utf-8")
    out = _run(tmp_path, "run-a", ds)
    assert suggest_prompts(out, tmp_path) == ([], "")
    assert suggest_prompts(tmp_path / "outputs" / "unknown-model", tmp_path) == ([], "")
    hub = _run(tmp_path, "run-c", Path("yahma/alpaca-cleaned"))
    assert suggest_prompts(hub, tmp_path) == ([], ""), "HF 数据集名不是本地文件,不去猜"


def test_huge_or_broken_dataset_is_skipped(tmp_path: Path):
    ds = tmp_path / "data" / "train.jsonl"
    ds.parent.mkdir()
    ds.write_bytes(b"{not json}\n" * 10)
    out = _run(tmp_path, "run-a", ds)
    assert suggest_prompts(out, tmp_path) == ([], "")
    big = tmp_path / "data" / "big.jsonl"
    big.write_bytes(b" " * (21 * 1024 * 1024))
    out = _run(tmp_path, "run-b", big)
    assert suggest_prompts(out, tmp_path) == ([], ""), "过大的数据文件不读,页面不被拖慢"


def test_does_not_import_torch():
    import ast

    source = (
        Path(__file__).resolve().parents[2] / "src/inference/prompt_suggestions.py"
    ).read_text(encoding="utf-8")
    tree = ast.parse(source)
    names = {n.names[0].name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)} | {
        n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module
    }
    assert not names & {"torch", "transformers", "peft"}, names


def test_shared_long_instruction_labels_by_the_differing_input(tmp_path: Path):
    """真机形态(工作台生成的训练集):一条很长的共用指令 + 一条很短的输入。
    发送的是完整原题;按钮只显示各自的输入,首行不同就用首行。"""
    instruction = (
        "这是开发者集成用的合成分类任务：根据 signal 字段，从训练标签学习固定的 route 映射。" * 2
    )
    ds = tmp_path / "data" / "train.jsonl"
    ds.parent.mkdir()
    ds.write_text(
        "\n".join(
            json.dumps(
                {
                    "instruction": instruction,
                    "input": f"signal: {s}\nnote: 批次 NX-01",
                    "output": "L8",
                },
                ensure_ascii=False,
            )
            for s in ("amber", "birch", "cobalt")
        ),
        encoding="utf-8",
    )
    out = _run(tmp_path, "run-a", ds)
    prompts, _ = suggest_prompts(out, tmp_path)
    assert [s.label for s in prompts] == ["signal: amber", "signal: birch", "signal: cobalt"]
    assert all(
        s.text == f"{instruction}\n\nsignal: {name}\nnote: 批次 NX-01"
        for s, name in zip(prompts, ("amber", "birch", "cobalt"))
    ), "发送的必须是模型训练时见过的完整输入,不截断"


def test_repeated_first_lines_fall_back_to_shortened_input_on_one_line(tmp_path: Path):
    instruction = "根据披露预测未来价格。" * 8
    ds = tmp_path / "data" / "train.jsonl"
    ds.parent.mkdir()
    ds.write_text(
        "\n".join(
            json.dumps(
                {
                    "instruction": instruction,
                    "input": f"公司代码: SYN\n披露时间: 2023-01-0{i}",
                    "output": "up",
                },
                ensure_ascii=False,
            )
            for i in (3, 5)
        ),
        encoding="utf-8",
    )
    out = _run(tmp_path, "run-a", ds)
    prompts, _ = suggest_prompts(out, tmp_path)
    labels = [s.label for s in prompts]
    assert len(labels) == 2 and labels[0] != labels[1], labels
    assert all("\n" not in label for label in labels), "按钮标签折成一行"


def test_long_input_without_shared_instruction_is_shortened_with_ellipsis(tmp_path: Path):
    ds = tmp_path / "data" / "train.jsonl"
    ds.parent.mkdir()
    ds.write_text(
        json.dumps({"instruction": "第一句很长。" * 30, "output": "a"}, ensure_ascii=False)
        + "\n"
        + json.dumps({"instruction": "完全不同的第二条。", "output": "b"}, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    out = _run(tmp_path, "run-a", ds)
    prompts, _ = suggest_prompts(out, tmp_path)
    assert prompts[0].label.endswith("…") and len(prompts[0].label) <= 70
    assert prompts[1].label == "完全不同的第二条。"
    assert prompts[0].text.startswith("第一句很长。") and len(prompts[0].text) == 180


def test_suggestion_keeps_instruction_and_input_for_exact_rendering(tmp_path: Path):
    instruction, extra = "根据 signal 输出 route。", "signal: amber"
    ds = tmp_path / "data" / "train.jsonl"
    ds.parent.mkdir()
    ds.write_text(
        json.dumps({"instruction": instruction, "input": extra, "output": "L8"}, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    out = _run(tmp_path, "run-a", ds)
    (suggestion,) = suggest_prompts(out, tmp_path)[0]
    assert (suggestion.instruction, suggestion.input) == (instruction, extra)


def test_training_protocol_of_the_run(tmp_path: Path):
    from src.data.sft_protocol import LEGACY_PROTOCOL, NATIVE_PROTOCOL

    ds = tmp_path / "data" / "train.jsonl"
    ds.parent.mkdir()
    ds.write_text(json.dumps({"instruction": "问", "output": "a"}) + "\n", encoding="utf-8")
    out = _run(tmp_path, "run-a", ds)  # 配置没写 sft_protocol → 默认 Alpaca 完整提示
    assert training_protocol_for(out, tmp_path) == LEGACY_PROTOCOL
    native = _run(tmp_path, "run-native", ds)
    cfg = tmp_path / "outputs" / "configs" / "run-native.yaml"
    cfg.write_text(
        cfg.read_text(encoding="utf-8")
        + "  sft_protocol: native_chat_answer_only_v1\n"
        + "  format: alpaca\n",
        encoding="utf-8",
    )
    assert training_protocol_for(native, tmp_path) == NATIVE_PROTOCOL
    ckpt = native / "checkpoint-5"
    ckpt.mkdir()
    assert training_protocol_for(ckpt, tmp_path) == NATIVE_PROTOCOL
    assert training_protocol_for(tmp_path / "outputs" / "not-a-run", tmp_path) is None, (
        "不是本机训练产物 → None(页面照常用对话模板)"
    )


def test_merged_dir_with_a_source_note_finds_its_training_run(tmp_path: Path):
    """合并目录不叫 run_id 时(如脚本合并到 outputs/merged/r59-merge-demo),
    靠合并时留下的来源记录找回源训练,进而拿到训练数据和输入格式。"""
    ds = tmp_path / "data" / "train.jsonl"
    ds.parent.mkdir()
    ds.write_text(
        json.dumps({"instruction": "问题一", "input": "甲", "output": "a"}) + "\n", encoding="utf-8"
    )
    out = _run(tmp_path, "run-a", ds)
    merged = tmp_path / "outputs" / "merged" / "release-1"
    merged.mkdir(parents=True)
    (merged / "merge_source.json").write_text(
        json.dumps({"adapter_dir": str(out), "base_model": "Qwen/Qwen2.5-0.5B-Instruct"}),
        encoding="utf-8",
    )
    assert _labels(suggest_prompts(merged, tmp_path)) == ["问题一 甲"], "按来源记录找回源训练"
    assert training_protocol_for(merged, tmp_path) == "alpaca_full_prompt_v1"


def test_source_note_pointing_at_a_deleted_adapter_is_ignored(tmp_path: Path):
    merged = tmp_path / "outputs" / "merged" / "release-1"
    merged.mkdir(parents=True)
    (merged / "merge_source.json").write_text('{"adapter_dir": 5}', encoding="utf-8")
    assert suggest_prompts(merged, tmp_path) == ([], ""), "坏记录不当成匹配"


def test_expected_rows_pair_each_input_with_its_answer(tmp_path: Path):
    """批量试用的预填:每行「输入 | 期望答案」;没有答案、输入里带竖线的不要。"""
    ds = tmp_path / "data" / "train.jsonl"
    ds.parent.mkdir()
    ds.write_text(
        "\n".join(
            json.dumps(r, ensure_ascii=False)
            for r in [
                {"instruction": "杯子破了", "output": "补发\n一个"},
                {"instruction": "a | b", "output": "x"},
                {"instruction": "没答案", "output": ""},
                {"instruction": "信号灯", "input": "amber", "output": "L8"},
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out = _run(tmp_path, "run-a", ds)
    lines, source, shared = expected_rows(out, tmp_path, limit=5)
    # 题目各不相同、没有共用任务说明:每行就是各自的指令
    assert lines == ["杯子破了 | 补发 一个", "信号灯 amber | L8"]
    assert (source, shared) == ("train.jsonl", "")


def test_expected_rows_lift_the_shared_instruction_out_of_the_lines(tmp_path: Path):
    """训练集里每条都是「同一段长说明 + 不同的小输入」时,说明单独给出,
    每行只放小输入——这样发给模型的仍是训练时的「指令 + 空行 + 输入」。"""
    ds = tmp_path / "data" / "train.jsonl"
    ds.parent.mkdir()
    long = "你是某公司的售后助理，请根据工单内容判断应该转给哪个处理组。"
    ds.write_text(
        "\n".join(
            json.dumps(r, ensure_ascii=False)
            for r in [
                {"instruction": long, "input": "杯子破损", "output": "补发"},
                {"instruction": long, "input": "物流慢", "output": "催单"},
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out = _run(tmp_path, "run-a", ds)
    lines, _, shared = expected_rows(out, tmp_path)
    assert lines == ["杯子破损 | 补发", "物流慢 | 催单"]
    assert shared == long


def test_expected_rows_empty_without_a_local_dataset(tmp_path: Path):
    out = _run(tmp_path, "run-a", tmp_path / "nope" / "train.jsonl")
    out.mkdir(parents=True, exist_ok=True)
    assert expected_rows(out, tmp_path) == ([], "", "")
