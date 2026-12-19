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
from src.inference.discovery import ChatModelOption, discover_chat_models, looks_merged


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
