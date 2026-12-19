"""可对话模型发现（src/inference/discovery.py）与聊天引擎延迟导入守卫的单元测试。

覆盖：adapter 发现（含嵌套 checkpoint、坏配置降级）、merged 目录识别、
mtime 排序、limit 截断、空 outputs、重模块零导入守卫。
"""

from __future__ import annotations

import contextlib
import json
import os
import queue
import sys
import time
import types
from pathlib import Path

import pytest

from src.inference.chat_engine import generate_reply, stream_reply
from src.inference.discovery import (
    ChatModelOption,
    base_label,
    discover_chat_models,
    looks_merged,
    unique_labels,
)


def _make_adapter(out_dir: Path, base: str | None = "Qwen/Qwen2.5-0.5B-Instruct") -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {"base_model_name_or_path": base} if base else {"alpha_pattern": {}}
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (out_dir / "adapter_model.safetensors").write_bytes(b"x")
    return out_dir


def _make_merged(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text("{}", encoding="utf-8")
    (out_dir / "model.safetensors").write_bytes(b"x")
    return out_dir


class TestDiscoverChatModels:
    def test_adapter_found_with_base(self, tmp_path) -> None:
        adapter = _make_adapter(tmp_path / "outputs" / "run-a", base="Qwen/Qwen3-1.7B")
        result = discover_chat_models(tmp_path)
        assert len(result) == 1
        assert result[0].kind == "adapter"
        assert result[0].path == adapter.resolve()
        assert result[0].base_model == "Qwen/Qwen3-1.7B"

    def test_nested_checkpoint_adapter_found(self, tmp_path) -> None:
        _make_adapter(tmp_path / "outputs" / "run-b" / "checkpoint-100")
        result = discover_chat_models(tmp_path)
        assert [o.path.name for o in result] == ["checkpoint-100"]

    def test_corrupted_adapter_config_lists_with_base_none(self, tmp_path) -> None:
        d = tmp_path / "outputs" / "run-c"
        d.mkdir(parents=True)
        (d / "adapter_config.json").write_text("{not json", encoding="utf-8")
        result = discover_chat_models(tmp_path)
        assert len(result) == 1
        assert result[0].base_model is None  # 条目仍在（UI 会要求手动补底座）

    def test_merged_dir_detected(self, tmp_path) -> None:
        merged = _make_merged(tmp_path / "outputs" / "merged" / "run-d")
        result = discover_chat_models(tmp_path)
        assert len(result) == 1
        assert result[0].kind == "merged"
        assert result[0].path == merged.resolve()
        assert result[0].base_model is None

    def test_config_without_weights_not_merged(self, tmp_path) -> None:
        d = tmp_path / "outputs" / "merged" / "empty"
        d.mkdir(parents=True)
        (d / "config.json").write_text("{}", encoding="utf-8")
        assert discover_chat_models(tmp_path) == []

    def test_pytorch_bin_counts_as_weights(self, tmp_path) -> None:
        d = tmp_path / "outputs" / "merged" / "legacy"
        d.mkdir(parents=True)
        (d / "config.json").write_text("{}", encoding="utf-8")
        (d / "pytorch_model.bin").write_bytes(b"x")
        assert discover_chat_models(tmp_path)[0].kind == "merged"

    def test_empty_outputs_returns_empty(self, tmp_path) -> None:
        (tmp_path / "outputs").mkdir()
        assert discover_chat_models(tmp_path) == []

    def test_missing_outputs_returns_empty(self, tmp_path) -> None:
        assert discover_chat_models(tmp_path) == []

    def test_sorted_newest_first(self, tmp_path) -> None:
        old = _make_adapter(tmp_path / "outputs" / "old-run")
        new = _make_adapter(tmp_path / "outputs" / "new-run")
        past = time.time() - 10000
        os.utime(old, (past, past))
        result = discover_chat_models(tmp_path)
        assert [p.name for p in [o.path for o in result]] == [
            new.name,
            old.name,
        ]

    def test_limit_caps_results(self, tmp_path) -> None:
        for i in range(5):
            _make_adapter(tmp_path / "outputs" / f"run-{i}")
        result = discover_chat_models(tmp_path, limit=3)
        assert len(result) == 3


class TestChatModelOptionLabel:
    def test_adapter_label_shows_base(self) -> None:
        opt = ChatModelOption(
            kind="adapter", path=Path("/x/outputs/test-quick"), base_model="Qwen/Qwen3-1.7B"
        )
        assert opt.label == "🔧 test-quick（底座 Qwen/Qwen3-1.7B）"

    def test_merged_label_no_base(self) -> None:
        opt = ChatModelOption(kind="merged", path=Path("/x/outputs/merged/run"), base_model=None)
        assert opt.label == "📦 run"


class TestLooksMerged:
    """Training Lab 一键合并的幂等判定与 Chat 页发现共用 looks_merged。"""

    def test_config_plus_safetensors_is_merged(self, tmp_path) -> None:
        d = tmp_path / "merged"
        d.mkdir()
        (d / "config.json").write_text("{}", encoding="utf-8")
        (d / "model.safetensors").write_bytes(b"x")
        assert looks_merged(d) is True

    def test_config_plus_pytorch_bin_is_merged(self, tmp_path) -> None:
        d = tmp_path / "merged"
        d.mkdir()
        (d / "config.json").write_text("{}", encoding="utf-8")
        (d / "pytorch_model.bin").write_bytes(b"x")
        assert looks_merged(d) is True

    def test_config_without_weights_not_merged(self, tmp_path) -> None:
        d = tmp_path / "partial"
        d.mkdir()
        (d / "config.json").write_text("{}", encoding="utf-8")
        assert looks_merged(d) is False

    def test_weights_without_config_not_merged(self, tmp_path) -> None:
        d = tmp_path / "orphan"
        d.mkdir()
        (d / "model.safetensors").write_bytes(b"x")
        assert looks_merged(d) is False

    def test_adapter_dir_with_config_and_weights_not_merged(self, tmp_path) -> None:
        """adapter 目录也可能有 config.json——adapter_config.json 在则不是合并模型。"""
        d = tmp_path / "adapter"
        d.mkdir()
        (d / "config.json").write_text("{}", encoding="utf-8")
        (d / "model.safetensors").write_bytes(b"x")
        (d / "adapter_config.json").write_text("{}", encoding="utf-8")
        assert looks_merged(d) is False

    def test_missing_dir_not_merged(self, tmp_path) -> None:
        assert looks_merged(tmp_path / "nope") is False


class _FakeStreamer:
    """镜像 transformers.TextIteratorStreamer 的最小 API（queue + stop 信号）。"""

    stop_signal = None

    def __init__(self, tokenizer, skip_prompt=False, timeout=None, **decode_kwargs):
        self.text_queue = queue.Queue()
        self.timeout = timeout

    def on_finalized_text(self, text, stream_end=False):
        self.text_queue.put(text)
        if stream_end:
            self.text_queue.put(self.stop_signal)

    def __iter__(self):
        return self

    def __next__(self):
        value = self.text_queue.get(timeout=self.timeout)
        if value == self.stop_signal:
            raise StopIteration()
        return value


class _FakeModel:
    def __init__(self, chunks: list[str] | None = None, error: Exception | None = None):
        self.device = "cpu"
        self._chunks = chunks
        self._error = error

    def generate(self, *args, **kwargs):
        if self._error is not None:
            raise self._error
        streamer = kwargs["streamer"]
        # 真实 generate 的最后一块文本随 stream_end=True 一起下发
        for chunk in self._chunks[:-1]:
            streamer.on_finalized_text(chunk)
        streamer.on_finalized_text(self._chunks[-1], stream_end=True)


class _FakeTensor:
    def __init__(self, n: int):
        self.shape = (1, n)

    def to(self, device):
        return self


class _FakeTokenizer:
    pad_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        return {"input_ids": _FakeTensor(7), "attention_mask": _FakeTensor(7)}


class TestStreamReply:
    def _patch_heavy(self, monkeypatch):
        """stream_reply 在函数内 import torch / transformers——换成可控假件。"""
        fake_transformers = types.ModuleType("transformers")
        fake_transformers.TextIteratorStreamer = _FakeStreamer
        monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
        fake_torch = types.SimpleNamespace(no_grad=lambda: contextlib.nullcontext())
        monkeypatch.setitem(sys.modules, "torch", fake_torch)

    def test_stream_reply_yields_chunks_in_order(self, monkeypatch) -> None:
        self._patch_heavy(monkeypatch)
        model = _FakeModel(chunks=["你好", "，", "世界"])
        out = list(stream_reply(model, _FakeTokenizer(), [{"role": "user", "content": "hi"}]))
        assert out == ["你好", "，", "世界"]

    def test_generate_reply_joins_chunks(self, monkeypatch) -> None:
        self._patch_heavy(monkeypatch)
        model = _FakeModel(chunks=["你好", "，", "世界"])
        text = generate_reply(model, _FakeTokenizer(), [{"role": "user", "content": "hi"}])
        assert text == "你好，世界"

    def test_prompt_text_bypasses_the_chat_template(self, monkeypatch) -> None:
        """按「指令→答案」格式训练的模型:调用方给出原样的 prompt 文本,
        引擎直接 tokenize,不再套对话模板(否则输入格式与训练时不一致)。"""
        self._patch_heavy(monkeypatch)
        seen: list[str] = []

        class _Tok(_FakeTokenizer):
            def apply_chat_template(self, messages, **kwargs):  # pragma: no cover
                raise AssertionError("给了 prompt_text 就不该再套对话模板")

            def __call__(self, text, **kwargs):
                seen.append(text)
                return {"input_ids": _FakeTensor(5), "attention_mask": _FakeTensor(5)}

        model = _FakeModel(chunks=["ok"])
        out = list(
            stream_reply(
                model,
                _Tok(),
                [{"role": "user", "content": "占位"}],
                prompt_text="### Instruction:\n问\n\n### Response:\n",
            )
        )
        assert out == ["ok"]
        assert seen == ["### Instruction:\n问\n\n### Response:\n"]

    def test_thread_death_raises_runtime_error_with_cause(self, monkeypatch) -> None:
        """生成线程异常死掉时队列收不到停止信号——靠 timeout 打破并带出原因。"""
        self._patch_heavy(monkeypatch)
        model = _FakeModel(error=RuntimeError("boom"))
        with pytest.raises(RuntimeError, match="boom"):
            list(
                stream_reply(
                    model, _FakeTokenizer(), [{"role": "user", "content": "hi"}], timeout=0.3
                )
            )


class TestNoHeavyImports:
    def test_discovery_module_imports_no_ml_stack(self) -> None:
        """discovery 必须保持纯标准库——UI 页面 import 它时不拉 torch。"""
        import subprocess
        import sys as _sys

        code = (
            "import sys; import src.inference.discovery; "
            "heavy = {'torch', 'transformers', 'peft', 'datasets'} & set(sys.modules); "
            "print('HEAVY:' + ','.join(sorted(heavy)) if heavy else 'CLEAN')"
        )
        out = subprocess.run(
            [_sys.executable, "-c", code],
            capture_output=True,
            text=True,
            cwd=Path(__file__).resolve().parents[2],
            check=True,
        )
        assert out.stdout.strip().endswith("CLEAN")

    def test_chat_engine_module_import_is_lazy(self) -> None:
        """chat_engine 模块级 import 不得拉 torch/transformers/peft。"""
        import subprocess
        import sys as _sys

        code = (
            "import sys; import src.inference.chat_engine; "
            "heavy = {'torch', 'transformers', 'peft'} & set(sys.modules); "
            "print('HEAVY:' + ','.join(sorted(heavy)) if heavy else 'CLEAN')"
        )
        out = subprocess.run(
            [_sys.executable, "-c", code],
            capture_output=True,
            text=True,
            cwd=Path(__file__).resolve().parents[2],
            check=True,
        )
        assert out.stdout.strip().endswith("CLEAN")


class TestParseBatchLines:
    def test_one_input_per_line_blank_lines_dropped_and_capped(self) -> None:
        from src.inference.chat_engine import parse_batch_lines

        text = "  signal: amber \n\n信号灯变红\n   \nsignal: green\n"
        assert parse_batch_lines(text, limit=10) == ["signal: amber", "信号灯变红", "signal: green"]

    def test_over_the_cap_only_the_first_lines_run(self) -> None:
        from src.inference.chat_engine import parse_batch_lines

        lines = [f"第 {i} 条" for i in range(25)]
        assert parse_batch_lines("\n".join(lines), limit=10) == lines[:10]

    def test_nothing_usable(self) -> None:
        from src.inference.chat_engine import parse_batch_lines

        assert parse_batch_lines("  \n \n", limit=10) == []


class TestSplitExpected:
    def test_half_and_full_width_bar_split_input_from_expected(self) -> None:
        from src.inference.chat_engine import split_expected

        assert split_expected("signal: amber | L8") == ("signal: amber", "L8")
        assert split_expected("信号灯变红 ｜ R6") == ("信号灯变红", "R6")

    def test_without_expected_the_whole_line_is_the_input(self) -> None:
        from src.inference.chat_engine import split_expected

        assert split_expected("杯子破损怎么办") == ("杯子破损怎么办", None)

    def test_expected_may_itself_contain_a_bar(self) -> None:
        from src.inference.chat_engine import split_expected

        assert split_expected("a | b | c") == ("a", "b | c")


class TestRowsToCsv:
    def test_visible_columns_one_row_each_quoted(self) -> None:
        import csv
        import io

        from src.inference.chat_engine import rows_to_csv

        text = rows_to_csv(
            [
                {
                    "输入": "杯子, 破了",
                    "模型输出": '答"案\n第二行',
                    "期望答案": None,
                    "对得上吗": "（没写期望）",
                    "_expected": None,
                }
            ]
        )
        rows = list(csv.reader(io.StringIO(text)))
        assert rows == [
            ["输入", "模型输出", "期望答案", "对得上吗"],
            ["杯子, 破了", '答"案\n第二行', "", "（没写期望）"],
        ]

    def test_empty_rows_give_header_only(self) -> None:
        from src.inference.chat_engine import rows_to_csv

        assert rows_to_csv([]) == "输入,模型输出,期望答案,对得上吗\r\n"


class TestRowsToCsvMeta:
    def test_run_conditions_lead_each_row_when_given(self) -> None:
        import csv
        import io

        from src.inference.chat_engine import rows_to_csv

        meta = {
            "模型": "run-a",
            "共用任务说明": "根据 signal 输出",
            "任务说明（System prompt）": "只输出标准名",
            "生成长度": 64,
            "温度": 0.2,
        }
        rows = list(
            csv.reader(io.StringIO(rows_to_csv([{"输入": "甲", "模型输出": "L8"}], meta=meta)))
        )
        assert rows[0] == [
            "模型",
            "共用任务说明",
            "任务说明（System prompt）",
            "生成长度",
            "温度",
            "输入",
            "模型输出",
            "期望答案",
            "对得上吗",
        ]
        assert rows[1] == [
            "run-a",
            "根据 signal 输出",
            "只输出标准名",
            "64",
            "0.2",
            "甲",
            "L8",
            "",
            "",
        ]


class TestSaveBatchCsv:
    def test_writes_under_outputs_trials_with_a_time_stamped_name(self, tmp_path) -> None:
        from src.inference.chat_engine import save_batch_csv

        path = save_batch_csv(tmp_path, "输入,模型输出\r\n甲,L8\r\n", now=lambda: "20261219-014000")

        assert path == tmp_path / "outputs" / "trials" / "batch-trial-20261219-014000.csv"
        assert path.read_bytes().decode("utf-8-sig") == "输入,模型输出\r\n甲,L8\r\n"

    def test_a_second_save_in_the_same_second_does_not_overwrite(self, tmp_path) -> None:
        from src.inference.chat_engine import save_batch_csv

        first = save_batch_csv(tmp_path, "a", now=lambda: "20261219-014000")
        second = save_batch_csv(tmp_path, "b", now=lambda: "20261219-014000")

        assert first.read_bytes().decode("utf-8-sig") == "a"
        assert second.read_bytes().decode("utf-8-sig") == "b"
        assert first != second


class TestSavedTrials:
    def _csv(self) -> str:
        from src.inference.chat_engine import rows_to_csv

        rows = [
            {
                "输入": "甲",
                "模型输出": "L8",
                "期望答案": "L8",
                "对得上吗": "✅ 一致",
                "_expected": "L8",
            },
            {
                "输入": "乙",
                "模型输出": "L9",
                "期望答案": "L6",
                "对得上吗": "❌ 不一致",
                "_expected": "L6",
            },
            {
                "输入": "丙",
                "模型输出": "x",
                "期望答案": None,
                "对得上吗": "（没写期望）",
                "_expected": None,
            },
        ]
        return rows_to_csv(rows, {"模型": "run-a", "生成长度": 64})

    def test_newest_first_with_counts_and_model(self, tmp_path) -> None:
        from src.inference.chat_engine import list_saved_trials, save_batch_csv

        save_batch_csv(tmp_path, self._csv(), now=lambda: "20261219-014000")
        save_batch_csv(tmp_path, self._csv(), now=lambda: "20261219-015000")

        trials = list_saved_trials(tmp_path, limit=10)

        assert [t.stamp for t in trials] == ["20261219-015000", "20261219-014000"]
        assert (trials[0].n_rows, trials[0].same, trials[0].graded, trials[0].model) == (
            3,
            1,
            2,
            "run-a",
        )

    def test_empty_when_folder_missing_and_capped(self, tmp_path) -> None:
        from src.inference.chat_engine import list_saved_trials, save_batch_csv

        assert list_saved_trials(tmp_path) == []
        for minute in range(15):
            save_batch_csv(tmp_path, self._csv(), now=lambda m=minute: f"20261219-01{m:02d}00")
        assert len(list_saved_trials(tmp_path, limit=10)) == 10

    def test_a_serialised_name_still_shows_its_time(self, tmp_path) -> None:
        """同一秒的第二份文件名带序号,概要里的时间仍要认出来。"""
        from src.inference.chat_engine import list_saved_trials, save_batch_csv

        save_batch_csv(tmp_path, self._csv(), now=lambda: "20261219-014000")
        save_batch_csv(tmp_path, self._csv(), now=lambda: "20261219-014000")

        assert [t.stamp for t in list_saved_trials(tmp_path)] == [
            "20261219-014000",
            "20261219-014000",
        ]

    def test_reload_restores_the_rows_for_the_table(self, tmp_path) -> None:
        from src.inference.chat_engine import list_saved_trials, load_saved_trial, save_batch_csv

        save_batch_csv(tmp_path, self._csv(), now=lambda: "20261219-014000")
        trial = list_saved_trials(tmp_path)[0]

        rows, meta = load_saved_trial(trial.path)

        assert [r["对得上吗"] for r in rows] == ["✅ 一致", "❌ 不一致", "（没写期望）"]
        assert rows[2]["_expected"] is None and rows[0]["_expected"] == "L8"
        assert meta == {"模型": "run-a", "生成长度": "64"}


class TestDeleteSavedTrial:
    def test_removes_only_that_file(self, tmp_path) -> None:
        from src.inference.chat_engine import delete_saved_trial, save_batch_csv

        keep = save_batch_csv(tmp_path, "a", now=lambda: "20261219-014000")
        gone = save_batch_csv(tmp_path, "b", now=lambda: "20261219-015000")

        assert delete_saved_trial(gone, tmp_path) is True

        assert keep.exists() and not gone.exists()

    def test_refuses_paths_outside_outputs_trials(self, tmp_path) -> None:
        from src.inference.chat_engine import delete_saved_trial

        outside = tmp_path / "outputs" / "sft" / "run-a" / "adapter_model.bin"
        outside.parent.mkdir(parents=True)
        outside.write_bytes(b"x")

        assert delete_saved_trial(outside, tmp_path) is False
        assert (
            delete_saved_trial(tmp_path / "outputs" / "trials" / ".." / "x.csv", tmp_path) is False
        )
        assert outside.exists()


def _trial_csv(outputs: list[str], expected: list[object]) -> str:
    """构造一份批量试用 CSV:每条题目的输出和期望答案由参数给出。"""
    from src.inference.chat_engine import rows_to_csv

    def _verdict(out: str, exp: object) -> str:
        if exp is None:
            return "（没写期望）"
        return "✅ 一致" if out == exp else "❌ 不一致"

    return rows_to_csv(
        [
            {
                "输入": f"题{i}",
                "模型输出": out,
                "期望答案": exp,
                "对得上吗": _verdict(out, exp),
            }
            for i, (out, exp) in enumerate(zip(outputs, expected, strict=True))
        ]
    )


class TestCompareSavedTrials:
    def test_join_on_input_and_summarise_each_side(self, tmp_path) -> None:
        from src.inference.chat_engine import compare_trials, load_saved_trial, save_batch_csv

        a = save_batch_csv(
            tmp_path,
            _trial_csv(["L8", "L9", "x"], ["L8", "L6", None]),
            now=lambda: "20261219-014000",
        )
        b = save_batch_csv(
            tmp_path,
            _trial_csv(["L8", "L6", "x", "y"], ["L8", "L6", None, "Z"]),
            now=lambda: "20261219-015000",
        )
        rows_a, _ = load_saved_trial(a)
        rows_b, _ = load_saved_trial(b)

        table, summary = compare_trials(rows_a, rows_b)

        assert [t["输入"] for t in table] == ["题0", "题1", "题2", "题3"]
        assert [t["甲 输出"] for t in table] == ["L8", "L9", "x", "（没有这条）"]
        assert [t["甲 对得上吗"] for t in table] == [
            "✅ 一致",
            "❌ 不一致",
            "（没写期望）",
            "（没有这条）",
        ]
        assert [t["乙 输出"] for t in table] == ["L8", "L6", "x", "y"]
        assert [t["乙 对得上吗"] for t in table] == [
            "✅ 一致",
            "✅ 一致",
            "（没写期望）",
            "❌ 不一致",
        ]
        assert summary == "完全一致：甲 1 / 2，乙 2 / 3（只算各自写了期望的题）"

    def test_only_inputs_both_sides_have_are_compared_line_by_line(self, tmp_path) -> None:
        from src.inference.chat_engine import compare_trials, load_saved_trial, save_batch_csv

        a = save_batch_csv(tmp_path, _trial_csv(["a"], ["a"]), now=lambda: "20261219-014000")
        rows_a, _ = load_saved_trial(a)

        table, summary = compare_trials(rows_a, [])

        assert [t["输入"] for t in table] == ["题0"]
        assert summary == "完全一致：甲 1 / 1，乙 0 / 0（只算各自写了期望的题）"


class TestCompareTrialsDiffColumn:
    def test_marks_rows_whose_outputs_differ(self, tmp_path) -> None:
        from src.inference.chat_engine import compare_trials, load_saved_trial, save_batch_csv

        a = save_batch_csv(
            tmp_path,
            _trial_csv(["L8", "L9", "x"], ["L8", "L6", None]),
            now=lambda: "20261219-014000",
        )
        b = save_batch_csv(
            tmp_path,
            _trial_csv(["L8", "L6", "x"], ["L8", "L6", None]),
            now=lambda: "20261219-015000",
        )
        rows_a, _ = load_saved_trial(a)
        rows_b, _ = load_saved_trial(b)

        table, _ = compare_trials(rows_a, rows_b)

        assert [t["两边一样吗"] for t in table] == ["一样", "不一样", "一样"]

    def test_a_row_missing_on_one_side_counts_as_different(self, tmp_path) -> None:
        from src.inference.chat_engine import compare_trials, load_saved_trial, save_batch_csv

        a = save_batch_csv(tmp_path, _trial_csv(["a"], ["a"]), now=lambda: "20261219-014000")
        rows_a, _ = load_saved_trial(a)

        table, _ = compare_trials(rows_a, [])

        assert [t["两边一样吗"] for t in table] == ["不一样"]


def test_table_to_csv_keeps_whatever_columns_the_table_has() -> None:
    import csv
    import io

    from src.inference.chat_engine import table_to_csv

    rows = list(
        csv.reader(
            io.StringIO(
                table_to_csv(
                    [{"输入": "甲", "甲 输出": "L8", "两边一样吗": "一样"}],
                    {"甲": "run-a", "乙": "run-b"},
                )
            )
        )
    )
    assert rows == [
        ["甲", "乙", "输入", "甲 输出", "两边一样吗"],
        ["run-a", "run-b", "甲", "L8", "一样"],
    ]


class TestWrongRowsSheet:
    def test_only_wrong_rows_with_a_blank_column_for_the_answer(self) -> None:
        import csv
        import io

        from src.inference.chat_engine import wrong_rows_sheet

        rows = [
            {"输入": "甲", "模型输出": "L8", "_expected": "L8", "对得上吗": "✅ 一致"},
            {"输入": "乙", "模型输出": "L9", "_expected": "L6", "对得上吗": "❌ 不一致"},
            {
                "输入": "丙",
                "模型输出": "答案是 L8。",
                "_expected": "L8",
                "对得上吗": "⚠️ 包含期望答案，但不完全一致",
            },
            {"输入": "丁", "模型输出": "x", "_expected": None, "对得上吗": "（没写期望）"},
        ]
        table = list(csv.reader(io.StringIO(wrong_rows_sheet(rows))))
        assert table == [
            ["输入", "模型现在的输出", "期望答案（如有）", "正确答案（请填写）"],
            ["乙", "L9", "L6", ""],
            ["丙", "答案是 L8。", "L8", ""],
        ]

    def test_model_and_time_columns_appear_only_when_a_row_has_them(self) -> None:
        import csv
        import io

        from src.inference.chat_engine import wrong_rows_sheet

        # 对话里记下的题用的是「模型现在的输出」这一列名(没有「模型输出」)
        plain = {"输入": "乙", "模型现在的输出": "L9", "_expected": "L6", "对得上吗": "❌ 不一致"}
        with_meta = plain | {"模型": "run-b", "记下时间": "2026-12-19 16:02"}
        table = list(csv.reader(io.StringIO(wrong_rows_sheet([with_meta, plain]))))
        assert [r[1] for r in table[1:]] == ["L9", "L9"]
        assert table[0] == [
            "输入",
            "模型现在的输出",
            "期望答案（如有）",
            "正确答案（请填写）",
            "模型",
            "记下时间",
        ]
        assert table[1][-2:] == ["run-b", "2026-12-19 16:02"] and table[2][-2:] == ["", ""]
        assert wrong_rows_sheet([plain]).splitlines()[0].endswith("正确答案（请填写）")

    def test_header_only_when_nothing_is_wrong(self) -> None:
        from src.inference.chat_engine import wrong_rows_sheet

        rows = [{"输入": "甲", "模型输出": "L8", "_expected": "L8", "对得上吗": "✅ 一致"}]
        assert wrong_rows_sheet(rows).count("\r\n") == 1


class TestGradeRow:
    def test_ignores_outer_spaces_case_and_sentence_end_punctuation(self) -> None:
        from src.inference.chat_engine import grade_row

        for output, expected in [
            (" L8 ", "L8"),
            ("l8", "L8"),
            ("L8。", "L8"),
            ("L8!", "L8"),
            ("Air Waybill", "air  waybill"),
            ("L8；", "L8"),
        ]:
            assert grade_row(output, expected) == "✅ 一致", (output, expected)

    def test_keeps_the_other_levels(self) -> None:
        from src.inference.chat_engine import grade_row

        assert grade_row("答案是 L8", "L8") == "⚠️ 包含期望答案，但不完全一致"
        assert grade_row("L9", "L6") == "❌ 不一致"
        assert grade_row("x", None) == "（没写期望）"


class TestNotedWrongStore:
    def _note(self, ask: str, reply: str) -> dict:
        return {
            "输入": ask,
            "模型现在的输出": reply,
            "_expected": None,
            "对得上吗": "❌ 不一致",
            "_note_key": 3,
        }

    def test_each_note_keeps_its_own_time_and_model(self, tmp_path) -> None:
        from src.inference.chat_engine import load_noted_wrong, save_noted_wrong

        first = self._note("a", "b") | {"_noted_at": "20261219-100000", "_模型": "run-a"}
        save_noted_wrong(tmp_path, [first], now=lambda: "t-ignored")
        save_noted_wrong(
            tmp_path, [first, self._note("c", "d") | {"_模型": "run-b"}], now=lambda: "t2"
        )
        assert load_noted_wrong(tmp_path) == [
            {
                "输入": "a",
                "模型现在的输出": "b",
                "_expected": None,
                "对得上吗": "❌ 不一致",
                "_noted_at": "20261219-100000",
                "_模型": "run-a",
                "_指令": "",
                "_输入": "",
            },
            {
                "输入": "c",
                "模型现在的输出": "d",
                "_expected": None,
                "对得上吗": "❌ 不一致",
                "_noted_at": "t2",
                "_模型": "run-b",
                "_指令": "",
                "_输入": "",
            },
        ]

    def test_empty_list_clears_the_store(self, tmp_path) -> None:
        from src.inference.chat_engine import load_noted_wrong, save_noted_wrong

        save_noted_wrong(tmp_path, [self._note("a", "b")])
        save_noted_wrong(tmp_path, [])
        assert load_noted_wrong(tmp_path) == []

    def test_missing_or_broken_store_reads_as_empty(self, tmp_path) -> None:
        from src.inference.chat_engine import load_noted_wrong, save_noted_wrong

        assert load_noted_wrong(tmp_path) == []
        save_noted_wrong(tmp_path, [self._note("a", "b")])
        (tmp_path / "outputs" / "trials" / "noted-wrong.json").write_text("{not json", "utf-8")
        assert load_noted_wrong(tmp_path) == []


class TestCorrectionsStore:
    def test_rows_accumulate_in_one_alpaca_file_per_model(self, tmp_path) -> None:
        from src.inference.chat_engine import append_correction, load_corrections

        path = append_correction(
            tmp_path,
            "run-x",
            {"instruction": "根据 signal 输出 route。", "input": "s", "output": "L6"},
        )
        assert path == tmp_path / "outputs" / "corrections" / "run-x.json"
        append_correction(
            tmp_path, "run-x", {"instruction": "只输出标准名", "input": "", "output": "甲"}
        )
        assert load_corrections(path) == [
            {"instruction": "根据 signal 输出 route。", "input": "s", "output": "L6"},
            {"instruction": "只输出标准名", "input": "", "output": "甲"},
        ]

    def test_unsafe_model_names_become_a_plain_file_name(self, tmp_path) -> None:
        from src.inference.chat_engine import append_correction

        path = append_correction(
            tmp_path, "/a/b/../../evil run", {"instruction": "x", "input": "", "output": "y"}
        )
        assert path.parent == tmp_path / "outputs" / "corrections"
        assert set(path.name) <= set(
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_."
        )

    def test_a_row_without_output_is_rejected(self, tmp_path) -> None:
        from src.inference.chat_engine import append_correction

        with pytest.raises(ValueError):
            append_correction(tmp_path, "run-x", {"instruction": "x", "input": "", "output": "  "})
        assert not (tmp_path / "outputs" / "corrections").exists()


class TestCorrectionsFileName:
    def test_a_generic_leaf_like_model_is_told_apart_by_its_parent(self, tmp_path) -> None:
        """训练页的产物都在 …/<训练编号>/model 下:只取末级会全挤进同一个 model.json。"""
        from src.inference.chat_engine import append_correction

        row = {"instruction": "x", "input": "", "output": "y"}
        a = append_correction(tmp_path, "/p/outputs/workbench/training/wb-12/model", row)
        b = append_correction(tmp_path, "/p/outputs/workbench/training/wb-13/model", row)
        assert a.name == "wb-12-model.json" and b.name == "wb-13-model.json"
        assert append_correction(tmp_path, "/p/outputs/merged/run-a", row).name == "run-a.json"

    def test_tells_whether_an_identical_row_is_already_there(self, tmp_path) -> None:
        from src.inference.chat_engine import append_correction, has_correction

        row = {"instruction": "x", "input": "", "output": "y"}
        path = append_correction(tmp_path, "run-x", row)
        assert has_correction(path, row)
        assert not has_correction(path, row | {"output": "z"})
        assert not has_correction(path, row | {"input": "s"})
        assert not has_correction(tmp_path / "nope.json", row)

    def test_a_different_answer_for_the_same_question_is_reported(self, tmp_path) -> None:
        from src.inference.chat_engine import append_correction, conflicting_answer

        path = append_correction(
            tmp_path, "run-x", {"instruction": "x", "input": "s", "output": "y"}
        )
        assert conflicting_answer(path, {"instruction": "x", "input": "s", "output": "y2"}) == "y"
        assert conflicting_answer(path, {"instruction": "x", "input": "s", "output": "y"}) == ""
        assert conflicting_answer(path, {"instruction": "x", "input": "", "output": "y2"}) == ""
        assert (
            conflicting_answer(
                tmp_path / "nope.json", {"instruction": "x", "input": "s", "output": "y2"}
            )
            == ""
        )


class TestRemoveCorrection:
    def test_removes_only_the_row_at_that_index(self, tmp_path) -> None:
        from src.inference.chat_engine import append_correction, load_corrections, remove_correction

        a = append_correction(tmp_path, "run-x", {"instruction": "i", "input": "", "output": "a"})
        append_correction(tmp_path, "run-x", {"instruction": "i", "input": "", "output": "b"})
        assert remove_correction(a, 0) == [{"instruction": "i", "input": "", "output": "b"}]
        assert load_corrections(a) == [{"instruction": "i", "input": "", "output": "b"}]

    def test_an_index_out_of_range_changes_nothing(self, tmp_path) -> None:
        from src.inference.chat_engine import append_correction, remove_correction

        path = append_correction(
            tmp_path, "run-x", {"instruction": "i", "input": "", "output": "a"}
        )
        assert remove_correction(path, 5) == [{"instruction": "i", "input": "", "output": "a"}]
        assert not remove_correction(tmp_path / "nope.json", 0)

    def test_removing_the_last_row_takes_the_file_away(self, tmp_path) -> None:
        from src.inference.chat_engine import append_correction, remove_correction

        path = append_correction(
            tmp_path, "run-x", {"instruction": "i", "input": "", "output": "a"}
        )
        remove_correction(path, 0)
        assert not path.exists()


class TestConflictingAnswerSkip:
    def test_the_row_being_edited_is_not_a_conflict_with_itself(self, tmp_path) -> None:
        from src.inference.chat_engine import append_correction, conflicting_answer

        path = append_correction(
            tmp_path, "run-x", {"instruction": "i", "input": "", "output": "a"}
        )
        append_correction(tmp_path, "run-x", {"instruction": "i", "input": "", "output": "b"})
        edited = {"instruction": "i", "input": "", "output": "c"}
        assert conflicting_answer(path, edited, skip=0) == "b"
        assert (
            conflicting_answer(
                path,
                edited,
                skip=0,
            )
            == "b"
        )
        only = tmp_path / "one.json"
        only.write_text('[{"instruction": "i", "input": "", "output": "a"}]', encoding="utf-8")
        assert conflicting_answer(only, edited, skip=0) == ""


class TestLoadMergeSource:
    def test_reads_the_note_next_to_a_merged_model(self, tmp_path) -> None:
        from src.inference.discovery import load_merge_source

        (tmp_path / "merge_source.json").write_text(
            '{"adapter_dir": "/o/sft/run-a", "base_model": "Qwen/Qwen3-1.7B"}', encoding="utf-8"
        )
        assert load_merge_source(tmp_path) == {
            "adapter_dir": "/o/sft/run-a",
            "base_model": "Qwen/Qwen3-1.7B",
        }

    def test_missing_or_broken_notes_read_as_none(self, tmp_path) -> None:
        from src.inference.discovery import load_merge_source

        assert load_merge_source(tmp_path) is None
        (tmp_path / "merge_source.json").write_text("{not json", encoding="utf-8")
        assert load_merge_source(tmp_path) is None
        (tmp_path / "merge_source.json").write_text("[1, 2]", encoding="utf-8")
        assert load_merge_source(tmp_path) is None


class TestReplaceConflicting:
    def test_keeps_the_edited_row_and_drops_other_answers_to_the_same_question(
        self, tmp_path
    ) -> None:
        from src.inference.chat_engine import (
            append_correction,
            load_corrections,
            replace_correction,
        )

        path = append_correction(
            tmp_path, "run-x", {"instruction": "i", "input": "", "output": "a"}
        )
        append_correction(tmp_path, "run-x", {"instruction": "j", "input": "", "output": "x"})
        append_correction(tmp_path, "run-x", {"instruction": "i", "input": "", "output": "b"})
        kept, dropped = replace_correction(tmp_path, "run-x", {"instruction": "i", "output": " c "})
        assert kept == [
            {"instruction": "j", "input": "", "output": "x"},
            {"instruction": "i", "input": "", "output": "c"},
        ]
        assert dropped == 2
        assert load_corrections(path) == kept

    def test_an_empty_answer_is_refused_and_nothing_is_written(self, tmp_path) -> None:
        import pytest

        from src.inference.chat_engine import (
            append_correction,
            load_corrections,
            replace_correction,
        )

        path = append_correction(
            tmp_path, "run-x", {"instruction": "i", "input": "", "output": "a"}
        )
        append_correction(tmp_path, "run-x", {"instruction": "i", "input": "", "output": "b"})
        with pytest.raises(ValueError):
            replace_correction(tmp_path, "run-x", {"instruction": "i", "output": ""})
        assert len(load_corrections(path)) == 2


class TestUpdateCorrection:
    def test_changes_only_the_answer_of_that_row(self, tmp_path) -> None:
        from src.inference.chat_engine import append_correction, load_corrections, update_correction

        path = append_correction(
            tmp_path, "run-x", {"instruction": "i", "input": "", "output": "a"}
        )
        append_correction(tmp_path, "run-x", {"instruction": "j", "input": "", "output": "b"})
        assert update_correction(path, 0, " c ") == [
            {"instruction": "i", "input": "", "output": "c"},
            {"instruction": "j", "input": "", "output": "b"},
        ]
        assert load_corrections(path)[0]["output"] == "c"

    def test_an_empty_answer_is_refused_and_an_index_out_of_range_changes_nothing(
        self, tmp_path
    ) -> None:
        import pytest

        from src.inference.chat_engine import append_correction, update_correction

        path = append_correction(
            tmp_path, "run-x", {"instruction": "i", "input": "", "output": "a"}
        )
        with pytest.raises(ValueError):
            update_correction(path, 0, "   ")
        assert update_correction(path, 5, "c") == [{"instruction": "i", "input": "", "output": "a"}]


class TestSavedTrialOrder:
    def test_same_second_saves_are_listed_newest_first(self, tmp_path) -> None:
        """同一秒存的两份:按文件名倒序会把第 2 份排到前面「.csv」的后面,要按 (时间, 序号) 排。"""
        from src.inference.chat_engine import list_saved_trials, rows_to_csv, save_batch_csv

        def _csv(n: int) -> str:
            return rows_to_csv(
                [{"输入": f"题{i}", "模型输出": "o", "_expected": None} for i in range(n)]
            )

        save_batch_csv(tmp_path, _csv(1), now=lambda: "20261219-100000")
        save_batch_csv(tmp_path, _csv(2), now=lambda: "20261219-100000")
        save_batch_csv(tmp_path, _csv(3), now=lambda: "20261219-100001")
        assert [(t.stamp, t.n_rows, t.path.name) for t in list_saved_trials(tmp_path)] == [
            ("20261219-100001", 3, "batch-trial-20261219-100001.csv"),
            ("20261219-100000", 2, "batch-trial-20261219-100000-2.csv"),
            ("20261219-100000", 1, "batch-trial-20261219-100000.csv"),
        ]


class TestReadAdapterBase:
    """公开的底座读取器(R248):合并、交接都走同一个,不再引用私有函数。"""

    def test_reads_the_base_from_the_adapter_dir(self, tmp_path: Path) -> None:
        from src.inference.discovery import read_adapter_base

        (tmp_path / "adapter_config.json").write_text(
            '{"base_model_name_or_path": "Qwen/Qwen3-1.7B"}', encoding="utf-8"
        )
        assert read_adapter_base(tmp_path) == "Qwen/Qwen3-1.7B"

    def test_missing_or_broken_config_is_an_empty_string(self, tmp_path: Path) -> None:
        from src.inference.discovery import read_adapter_base

        assert read_adapter_base(tmp_path) == ""
        (tmp_path / "adapter_config.json").write_text("{oops", encoding="utf-8")
        assert read_adapter_base(tmp_path) == ""


class TestDiscoverMergedModels:
    """合并产物单独一问(R250):对话页的清单上限 30 条是 adapter 和合并产物共用的,
    adapter 一多合并产物就排不进清单,Registry 页的本地合并清单因此可能漏项。"""

    @staticmethod
    def _outputs(root: Path, n_adapters: int, n_merged: int) -> None:
        for i in range(n_adapters):
            d = root / "outputs" / f"run-{i}"
            d.mkdir(parents=True)
            (d / "adapter_config.json").write_text("{}", encoding="utf-8")
        for i in range(n_merged):
            d = root / "outputs" / "merged" / f"m-{i}"
            d.mkdir(parents=True)
            (d / "config.json").write_text("{}", encoding="utf-8")
            (d / "model.safetensors").write_bytes(b"x")

    def test_merged_models_are_not_starved_by_many_adapters(self, tmp_path: Path) -> None:
        from src.inference.discovery import discover_merged_models

        self._outputs(tmp_path, n_adapters=40, n_merged=3)
        names = sorted(o.path.name for o in discover_merged_models(tmp_path))
        assert names == ["m-0", "m-1", "m-2"]

    def test_limit_is_honoured_and_newest_comes_first(self, tmp_path: Path) -> None:
        from src.inference.discovery import discover_merged_models

        self._outputs(tmp_path, n_adapters=0, n_merged=4)
        for i in range(4):  # m-0 最旧 … m-3 最新
            os.utime(tmp_path / "outputs" / "merged" / f"m-{i}", (100 + i, 100 + i))
        found = [o.path.name for o in discover_merged_models(tmp_path, limit=2)]
        assert found == ["m-3", "m-2"]


class TestChatListKeepsSomeMergedModels:
    """对话页清单的保底(R254):adapter 和合并产物合并排序取前 30 时,只要有 30 个
    更新的 adapter,合并产物就一个都不剩。给合并产物保底 5 个名额(上限的六分之一,
    至少 1 个),其余名额仍按新旧排。"""

    @staticmethod
    def _outputs(root: Path, n_adapters: int, n_merged: int) -> None:
        for i in range(n_adapters):
            d = root / "outputs" / f"run-{i:03d}"
            d.mkdir(parents=True)
            (d / "adapter_config.json").write_text("{}", encoding="utf-8")
            os.utime(d, (1000 + i, 1000 + i))  # 全部比合并产物新
        for i in range(n_merged):
            d = root / "outputs" / "merged" / f"m-{i}"
            d.mkdir(parents=True)
            (d / "config.json").write_text("{}", encoding="utf-8")
            (d / "model.safetensors").write_bytes(b"x")
            os.utime(d, (100 + i, 100 + i))

    def test_merged_models_survive_thirty_newer_adapters(self, tmp_path: Path) -> None:
        from src.inference.discovery import discover_chat_models

        self._outputs(tmp_path, n_adapters=40, n_merged=3)
        found = discover_chat_models(tmp_path, limit=30)  # 上限显式给出:这里钉的是保底规则
        assert len(found) == 30
        assert sorted(o.path.name for o in found if o.kind == "merged") == ["m-0", "m-1", "m-2"]
        assert all(o.path.name != "run-000" for o in found)  # 让位的是最旧的 adapter

    def test_few_merged_models_do_not_shrink_the_list(self, tmp_path: Path) -> None:
        from src.inference.discovery import discover_chat_models

        self._outputs(tmp_path, n_adapters=40, n_merged=1)
        found = discover_chat_models(tmp_path, limit=30)
        assert len(found) == 30
        assert [o.path.name for o in found if o.kind == "merged"] == ["m-0"]


class TestAutoRegisteredMergeDirIsDiscoverable:
    """训练时自动登记合出来的目录(R256):它叫 `merged_<名字>`,放在 adapter 旁边,
    不在 outputs/merged/ 下,此前对话页和 Registry 清单都看不到它。"""

    def test_sibling_merged_dir_next_to_an_adapter_is_listed(self, tmp_path: Path) -> None:
        from src.inference.discovery import discover_chat_models, discover_merged_models

        adapter = tmp_path / "outputs" / "run-x"
        adapter.mkdir(parents=True)
        (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
        merged = tmp_path / "outputs" / "merged_Auto"
        merged.mkdir()
        (merged / "config.json").write_text("{}", encoding="utf-8")
        (merged / "model.safetensors").write_bytes(b"x")

        assert [o.path for o in discover_merged_models(tmp_path)] == [merged.resolve()]
        kinds = {o.path.name: o.kind for o in discover_chat_models(tmp_path)}
        assert kinds["merged_Auto"] == "merged" and kinds["run-x"] == "adapter"


class TestMergedDiscoveryScanCap:
    """合并产物的发现也要有扫描上限(R258):与对话清单同一个 _MAX_SCAN,
    免得病态目录拖慢 Registry 页。目录遍历顺序不保证,所以只断言「被拦住的数量」。"""

    def test_adapters_beyond_the_cap_are_not_checked_for_siblings(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import src.inference.discovery as discovery

        monkeypatch.setattr(discovery, "_MAX_SCAN", 1)
        for run in ("run-a", "run-b"):
            # run-b 的 adapter 嵌在下一层:它的合并目录只有遍历到它自己才找得到
            d = tmp_path / "outputs" / run
            if run == "run-b":
                d = d / "checkpoint-1"
            d.mkdir(parents=True)
            (d / "adapter_config.json").write_text("{}", encoding="utf-8")
            merged = tmp_path / "outputs" / f"merged_{run}_Auto"
            if run == "run-b":
                merged = tmp_path / "outputs" / run / f"merged_{run}_Auto"
            merged.mkdir()
            (merged / "config.json").write_text("{}", encoding="utf-8")
            (merged / "model.safetensors").write_bytes(b"x")

        found = [o.path.name for o in discovery.discover_merged_models(tmp_path)]
        assert len(found) == 1, found


class TestHasMoreChatModels:
    """对话页清单被截断时要说出来(R259):超过上限就提示,不再让旧模型无声消失。"""

    def test_true_only_when_there_are_more_models_than_the_list_shows(self, tmp_path: Path) -> None:
        from src.inference.discovery import has_more_chat_models

        TestChatListKeepsSomeMergedModels._outputs(tmp_path, n_adapters=30, n_merged=0)
        assert has_more_chat_models(tmp_path, limit=30) is False
        TestChatListKeepsSomeMergedModels._outputs(tmp_path / "more", n_adapters=31, n_merged=0)
        assert has_more_chat_models(tmp_path / "more", limit=30) is True


class TestOneDefaultLimit:
    """清单上限只有一个默认值(R262):对话页曾显式传 100,函数默认却是 30,两处会漂移。"""

    def test_discovery_defaults_match_the_chat_page(self) -> None:
        import inspect

        from src.inference.discovery import discover_chat_models, has_more_chat_models

        assert inspect.signature(discover_chat_models).parameters["limit"].default == 100
        assert inspect.signature(has_more_chat_models).parameters["limit"].default == 100


class TestUniqueLabels:
    """R269：同名产物（多个 run 里都叫 adapter / checkpoint-64）在下拉框里必须分得清、选得中。"""

    def test_unduplicated_labels_are_untouched(self, tmp_path) -> None:
        _make_adapter(tmp_path / "outputs" / "run-a")
        options = discover_chat_models(tmp_path)
        assert unique_labels(options) == [o.label for o in options]

    def test_same_named_adapters_get_their_run_name(self, tmp_path) -> None:
        _make_adapter(tmp_path / "outputs" / "run-a" / "adapter")
        _make_adapter(tmp_path / "outputs" / "run-b" / "adapter")
        options = discover_chat_models(tmp_path)
        assert [o.label for o in options][0] == [o.label for o in options][1], "前提：原名相同"
        labels = unique_labels(options)
        assert len(set(labels)) == 2, "下拉框里每一条都要能区分"
        assert all(label.startswith("🔧 adapter") for label in labels), "原名留在最前"
        # 顺序不变：第 i 个标签对应第 i 个产物，标签里带上它所在的 run 名
        for label, option in zip(labels, options, strict=True):
            assert option.path.parent.name in label

    def test_same_name_in_same_named_parents_fall_back_to_full_path(self, tmp_path) -> None:
        _make_adapter(tmp_path / "outputs" / "x" / "adapter")
        _make_adapter(tmp_path / "outputs" / "y" / "x" / "adapter")
        labels = unique_labels(discover_chat_models(tmp_path))
        assert len(set(labels)) == 2


class TestBaseLabel:
    """R270：标签里的底座用短名——HF 名原样；本地路径只留最后两级（模型所在的组织/目录 + 模型目录）。"""

    def test_hf_name_is_untouched(self) -> None:
        assert base_label("Qwen/Qwen3-1.7B") == "Qwen/Qwen3-1.7B"

    def test_local_path_keeps_the_last_two_parts(self) -> None:
        long = "/Users/someone/.cache/huggingface/hub/Qwen/Qwen3-1___7B"
        assert base_label(long) == "…/Qwen/Qwen3-1___7B"
        assert len(base_label(long)) < len(long) // 2

    def test_placeholder_home_is_written_as_tilde(self) -> None:
        assert base_label("<USER_HOME>/.cache/huggingface/hub/Qwen/Qwen3-1___7B") == (
            "…/Qwen/Qwen3-1___7B"
        )

    def test_none_and_empty(self) -> None:
        assert base_label(None) == ""
        assert base_label("") == ""

    def test_option_label_uses_the_short_base(self, tmp_path) -> None:
        _make_adapter(tmp_path / "outputs" / "run-a", base=str(tmp_path / "hub" / "org" / "m-1"))
        (option,) = discover_chat_models(tmp_path)
        assert option.label == "🔧 run-a（底座 …/org/m-1）"


class TestUniqueLabelLength:
    """R276：重名产物带的目录名可能很长（product-sft-first-instrumentation-failure），
    窄侧栏里把前面的模型名挤掉。目录名超过 28 个字符时中间省略。"""

    def test_long_directory_name_is_shortened_in_the_middle(self, tmp_path) -> None:
        long_run = "product-sft-first-instrumentation-failure-v2"
        _make_adapter(tmp_path / "outputs" / long_run / "adapter")
        _make_adapter(tmp_path / "outputs" / "other" / "adapter")
        labels = unique_labels(discover_chat_models(tmp_path))
        long_label = next(label for label in labels if "product-sft" in label)
        suffix = long_label.split(" ← ")[1]
        assert len(suffix) <= 27, suffix
        assert suffix.startswith("product-sft-") and suffix.endswith("-failure-v2"), suffix
        assert len(set(labels)) == 2, "缩短后仍然不能重名"

    def test_short_directory_name_is_untouched(self, tmp_path) -> None:
        _make_adapter(tmp_path / "outputs" / "run-a" / "adapter")
        _make_adapter(tmp_path / "outputs" / "run-b" / "adapter")
        labels = unique_labels(discover_chat_models(tmp_path))
        assert sorted(label.split(" ← ")[1] for label in labels) == ["run-a", "run-b"]

    def test_run_folder_two_levels_up_disambiguates_without_full_path(self, tmp_path) -> None:
        for run in ("sft-run", "dpo-run"):
            _make_adapter(tmp_path / "outputs" / run / "v2" / "adapters")
        labels = unique_labels(discover_chat_models(tmp_path))
        assert sorted(label.split(" ← ")[1] for label in labels) == [
            "dpo-run/v2",
            "sft-run/v2",
        ]
