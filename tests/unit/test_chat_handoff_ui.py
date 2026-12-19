"""训练页「下一步」→「模型试用」一键交接(R196)。

此前 00 页下一步面板只写「到「模型试用」页选 `<路径>` 直接对话」,用户要
自己切页、再在 30 项下拉里按目录名找回同一个模型。本轮沿用 05→00 的
wizard_handoff 先例(session_state + switch_page):按钮带上模型路径跳转,
06 页下拉按路径预选。

钉型:旅程钉×3(06 页预选 / 找不到时回落默认 / 00→06 端到端真跳转)。
"""

import json
from pathlib import Path

import pytest

pytest.importorskip("streamlit")

ROOT = Path(__file__).resolve().parents[2]
UI = ROOT / "ui"


def _model(tmp_path: Path, name: str) -> Path:
    """outputs/<kind>/<name>:adapter 产物(adapter_config + 权重文件名)。"""
    adapter = tmp_path / "outputs" / "sft" / name
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct"}),
        encoding="utf-8",
    )
    return adapter


def _nav_to_chat(tmp_path, monkeypatch, request_path: str | None):
    """入口锚定导航到 06 页(同 test_chat_empty_state_ui 先例);
    request_path = 训练页按钮写入的 chat_request。"""
    from streamlit.testing.v1 import AppTest

    import ui.config

    at = AppTest.from_file(str(UI / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    monkeypatch.setattr(ui.config, "PROJECT_ROOT", tmp_path)
    if request_path is not None:
        at.session_state["chat_request"] = request_path
    return at.switch_page("views/06_Chat.py").run()


def test_chat_page_preselects_requested_model(tmp_path, monkeypatch):
    older = _model(tmp_path, "run-old")
    wanted = _model(tmp_path, "run-wanted")
    at = _nav_to_chat(tmp_path, monkeypatch, str(wanted))
    assert not at.exception, [e.message for e in at.exception]
    select = next(s for s in at.sidebar.selectbox if s.label == "模型")
    assert select.value == "🔧 run-wanted（底座 Qwen/Qwen2.5-0.5B-Instruct）", (
        "带着路径进来时下拉必须预选该模型,而不是列表第一项"
    )
    assert select.value != "🔧 run-old（底座 Qwen/Qwen2.5-0.5B-Instruct）"
    assert "chat_request" not in at.session_state, "请求用完即清,刷新后不反复抢回选择"
    assert older.exists()


def test_chat_page_ignores_unknown_request(tmp_path, monkeypatch):
    _model(tmp_path, "run-a")
    at = _nav_to_chat(tmp_path, monkeypatch, str(tmp_path / "outputs" / "sft" / "gone"))
    assert not at.exception, [e.message for e in at.exception]
    select = next(s for s in at.sidebar.selectbox if s.label == "模型")
    assert select.value.startswith("🔧 run-a"), "路径对不上时静默回落到默认第一项"
    assert not at.error, "对不上的路径不该弹错误"


def test_training_page_button_hands_off_model_path(tmp_path, monkeypatch):
    """入口锚定旅程:训练实验室(有 finished run)→ 点「💬 去模型试用」→
    树切到 06 模型试用页,且下拉预选的就是这次训练的 adapter。"""
    from streamlit.testing.v1 import AppTest

    import ui.config

    out = _model(tmp_path, "run-x")
    cfg = tmp_path / "outputs" / "configs" / "run-x.yaml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text(
        "model:\n"
        "  name: Qwen/Qwen2.5-1.5B-Instruct\n"
        f"training:\n  output_dir: {out}\n"
        "data:\n  dataset_name: yahma/alpaca-cleaned\n"
        "logging:\n  use_mlflow: true\n",
        encoding="utf-8",
    )
    (tmp_path / "outputs" / ".run_meta.json").write_text(
        json.dumps(
            {
                "run-x": {
                    "technique": "sft",
                    "config_path": str(cfg),
                    "log_path": str(tmp_path / "outputs" / "logs" / "run-x.log"),
                    "pid": 123,
                    "start_time": 0.0,
                    "returncode": 0,
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(ui.config, "PROJECT_ROOT", tmp_path)

    at = AppTest.from_file(str(UI / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    monkeypatch.setattr(ui.config, "PROJECT_ROOT", tmp_path)
    at = at.switch_page("views/00_Training_Lab.py").run()
    assert not at.exception, [e.message for e in at.exception]
    btn = next((b for b in at.button if b.label == "💬 去模型试用"), None)
    assert btn is not None, "adapter 就绪后下一步面板必须有一键去模型试用的按钮"
    ready = next(i.value for i in at.success if "Adapter 就绪" in i.value)
    assert str(tmp_path) not in ready, "R271：就绪提示里不显示整条绝对路径"
    assert out.relative_to(tmp_path).as_posix() in ready, "显示的是项目内的相对路径"
    btn.click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert any(t.value == "模型试用" for t in at.title), "必须切到 06 模型试用页"
    select = next(s for s in at.sidebar.selectbox if s.label == "模型")
    assert select.value == "🔧 run-x（底座 Qwen/Qwen2.5-0.5B-Instruct）", (
        "跳过去后下拉必须预选这次训练的模型"
    )


def test_chat_page_auto_loads_handed_off_model(tmp_path, monkeypatch):
    """带着路径进来 → 不用再点「⚡ 加载模型」:页面直接处于已加载状态,
    底座/adapter 与被预选的产物一致。真正读权重的一层打桩。"""
    import src.inference.chat_engine as chat_engine

    wanted = _model(tmp_path, "run-wanted")
    calls: list[tuple[str, str | None]] = []

    def _fake_load(base: str, adapter: str | None) -> tuple[object, object]:
        calls.append((base, adapter))
        return (object(), object())

    monkeypatch.setattr(chat_engine, "load_chat_model", _fake_load)
    at = _nav_to_chat(tmp_path, monkeypatch, str(wanted))
    assert not at.exception, [e.message for e in at.exception]
    assert calls == [("Qwen/Qwen2.5-0.5B-Instruct", str(wanted))], "必须自动加载被交接的模型,恰一次"
    assert at.session_state["chat_adapter"] == str(wanted)
    assert any("已加载" in c.value for c in at.caption), "主区必须显示已加载"


def test_chat_page_without_request_does_not_auto_load(tmp_path, monkeypatch):
    """自己从导航进 06 页(无交接):照旧等用户点加载,不擅自加载占显存。"""
    import src.inference.chat_engine as chat_engine

    _model(tmp_path, "run-a")
    calls: list[object] = []
    monkeypatch.setattr(chat_engine, "load_chat_model", lambda base, adapter: calls.append(base))
    at = _nav_to_chat(tmp_path, monkeypatch, None)
    assert not at.exception, [e.message for e in at.exception]
    assert calls == [], "没有交接请求时不得自动加载"
    assert any("在左侧选择模型并点" in i.value for i in at.info)


def test_handoff_switching_from_another_model_says_so(tmp_path, monkeypatch):
    """已加载 run-a 时带着 run-wanted 进来:替换成立,但要明说换过、旧对话已清。"""
    import src.inference.chat_engine as chat_engine

    _model(tmp_path, "run-old")
    wanted = _model(tmp_path, "run-wanted")
    monkeypatch.setattr(chat_engine, "load_chat_model", lambda base, adapter: (object(), object()))
    from streamlit.testing.v1 import AppTest

    import ui.config

    at = AppTest.from_file(str(UI / "app.py"), default_timeout=60)
    at.run()
    monkeypatch.setattr(ui.config, "PROJECT_ROOT", tmp_path)
    at.session_state["chat_base"] = "Qwen/other"
    at.session_state["chat_adapter"] = None
    at.session_state["chat_messages"] = [{"role": "user", "content": "旧问题"}]
    at.session_state["chat_request"] = str(wanted)
    at = at.switch_page("views/06_Chat.py").run()
    assert not at.exception, [e.message for e in at.exception]
    assert at.session_state["chat_adapter"] == str(wanted), "交接的模型必须成为当前模型"
    assert at.session_state["chat_messages"] == [], "切换模型后旧对话不串到新模型上"
    assert any("换过模型" in i.value and "Qwen/other" in i.value for i in at.info), (
        "静默替换不允许:必须告知从哪个模型换过来、旧对话已清空"
    )
    at.run()
    assert not any("换过模型" in i.value for i in at.info), "提示只出现一次,刷新即清"


def test_handoff_same_model_again_is_silent(tmp_path, monkeypatch):
    """已加载的就是被交接的模型:不重置对话、不提示。"""
    import src.inference.chat_engine as chat_engine

    wanted = _model(tmp_path, "run-wanted")
    monkeypatch.setattr(chat_engine, "load_chat_model", lambda base, adapter: (object(), object()))
    from streamlit.testing.v1 import AppTest

    import ui.config

    at = AppTest.from_file(str(UI / "app.py"), default_timeout=60)
    at.run()
    monkeypatch.setattr(ui.config, "PROJECT_ROOT", tmp_path)
    at.session_state["chat_base"] = "Qwen/Qwen2.5-0.5B-Instruct"
    at.session_state["chat_adapter"] = str(wanted)
    at.session_state["chat_messages"] = [{"role": "user", "content": "留着"}]
    at.session_state["chat_request"] = str(wanted)
    at = at.switch_page("views/06_Chat.py").run()
    assert not at.exception, [e.message for e in at.exception]
    assert at.session_state["chat_messages"] == [{"role": "user", "content": "留着"}], (
        "同一个模型再交接一次不该清掉正在进行的对话"
    )
    assert not any("换过模型" in i.value for i in at.info)


def test_manual_load_of_another_model_also_says_so(tmp_path, monkeypatch):
    """手动路径同一个口径:已加载 run-old,在下拉里选 run-wanted 点「⚡ 加载模型」
    → 换模型成立并告知换过(对话照旧清空)。"""
    import src.inference.chat_engine as chat_engine

    _model(tmp_path, "run-old")
    _model(tmp_path, "run-wanted")
    monkeypatch.setattr(chat_engine, "load_chat_model", lambda base, adapter: (object(), object()))
    from streamlit.testing.v1 import AppTest

    import ui.config

    at = AppTest.from_file(str(UI / "app.py"), default_timeout=60)
    at.run()
    monkeypatch.setattr(ui.config, "PROJECT_ROOT", tmp_path)
    at = at.switch_page("views/06_Chat.py").run()
    assert not at.exception, [e.message for e in at.exception]
    select = next(s for s in at.sidebar.selectbox if s.label == "模型")
    first = select.value
    other = next(v for v in select.options if v != first and v.startswith("🔧"))
    select.select(first).run()
    next(b for b in at.button if b.label == "⚡ 加载模型").click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert not any("换过模型" in i.value for i in at.info), "首次加载不算换模型"
    select = next(s for s in at.sidebar.selectbox if s.label == "模型")
    select.select(other).run()
    next(b for b in at.button if b.label == "⚡ 加载模型").click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert any(
        "换过模型" in i.value and first.split("（")[0].split()[-1] in i.value for i in at.info
    ), "手动换成别的模型也必须告知换过"


def test_chat_page_names_the_system_prompt_in_plain_words(tmp_path, monkeypatch):
    """交接进来的非专家用户第一次见到「System prompt」这个英文术语:
    控件名先说人话,括号里保留术语。"""
    _model(tmp_path, "run-a")
    at = _nav_to_chat(tmp_path, monkeypatch, None)
    assert not at.exception, [e.message for e in at.exception]
    labels = [t.label for t in at.sidebar.text_area]
    assert any(t.label == "任务说明（System prompt）" for t in at.sidebar.text_area), labels
    assert "System prompt" not in labels, "不得只剩英文术语"


def _run_with_dataset(tmp_path: Path, rows: list[dict], protocol: str | None = None) -> Path:
    """一次有训练数据的运行:adapter 产物 + 配置 + 运行记录 + 数据集。"""
    import yaml

    out = _model(tmp_path, "run-x")
    ds = tmp_path / "data" / "splits" / "train.jsonl"
    ds.parent.mkdir(parents=True)
    ds.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    cfg = tmp_path / "outputs" / "configs" / "run-x.yaml"
    cfg.parent.mkdir(parents=True)
    data = {"dataset_name": str(ds)}
    if protocol:
        data.update(sft_protocol=protocol, format="alpaca")
    cfg.write_text(
        yaml.safe_dump({"training": {"output_dir": str(out)}, "data": data}), encoding="utf-8"
    )
    (tmp_path / "outputs" / ".run_meta.json").write_text(
        json.dumps({"run-x": {"technique": "sft", "config_path": str(cfg), "returncode": 0}}),
        encoding="utf-8",
    )
    return out


def _chat_with_fake_model(tmp_path, monkeypatch, request_path: str | None):
    import src.inference.chat_engine as chat_engine

    monkeypatch.setattr(chat_engine, "load_chat_model", lambda base, adapter: (object(), object()))

    def _fake_stream(model, tokenizer, history, **_: object):
        return iter([f"答:{m['content']}" for m in history if m["role"] == "user"][-1:])

    monkeypatch.setattr(chat_engine, "stream_reply", _fake_stream)
    return _nav_to_chat(tmp_path, monkeypatch, request_path)


def test_chat_offers_inputs_from_the_training_data(tmp_path, monkeypatch):
    """加载后对话区不是空白:给出这个模型训练时见过的 3 条输入,点一条直接发送。
    文案如实说明来源是训练集(答得好不代表泛化)。"""
    out = _run_with_dataset(
        tmp_path,
        [
            {"instruction": "杯子破损该怎么申请售后？", "output": "补发"},
            {"instruction": "物流一直不更新怎么办？", "output": "联系承运方"},
            {"instruction": "发票抬头写错了能改吗？", "output": "可以"},
            {"instruction": "第四条不应出现", "output": "x"},
        ],
    )
    at = _chat_with_fake_model(tmp_path, monkeypatch, str(out))
    assert not at.exception, [e.message for e in at.exception]
    labels = [b.label for b in at.button]
    assert "杯子破损该怎么申请售后？" in labels, labels
    assert "物流一直不更新怎么办？" in labels
    assert not any("第四条" in label for label in labels), "最多 3 条"
    assert any("训练集" in c.value and "train.jsonl" in c.value for c in at.caption), (
        "必须说明示例来自哪个训练集文件"
    )
    next(b for b in at.button if b.label == "杯子破损该怎么申请售后？").click().run()
    assert not at.exception, [e.message for e in at.exception]
    messages = at.session_state["chat_messages"]
    assert [m["content"] for m in messages] == [
        "杯子破损该怎么申请售后？",
        "答:杯子破损该怎么申请售后？",
    ], "点示例 = 发送这一条并得到回复"
    assert not any(b.label == "杯子破损该怎么申请售后？" for b in at.button), (
        "对话开始后不再显示示例,不挤占对话区"
    )


def test_chat_without_training_data_shows_no_examples(tmp_path, monkeypatch):
    """拿不到训练数据(自定义底座)时不出提示区,也不报错。"""
    _model(tmp_path, "run-a")
    at = _chat_with_fake_model(tmp_path, monkeypatch, str(tmp_path / "outputs" / "sft" / "run-a"))
    assert not at.exception, [e.message for e in at.exception]
    assert not at.error
    assert not any("训练集" in c.value for c in at.caption)


def test_chat_sends_the_training_prompt_format_for_alpaca_models(tmp_path, monkeypatch):
    """按「指令→答案」(Alpaca)格式训练的模型:页面发的必须是训练时的原格式,
    不能套对话模板——否则试的是另一种输入格式。前文不带入(模型没学过多轮)。"""
    import src.inference.chat_engine as chat_engine

    calls: list[dict] = []

    def _fake_stream(model, tokenizer, history, **kwargs):
        calls.append({"history": history, **kwargs})
        return iter(["L8"])

    monkeypatch.setattr(chat_engine, "stream_reply", _fake_stream)
    monkeypatch.setattr(chat_engine, "load_chat_model", lambda b, a: (object(), object()))
    out = _run_with_dataset(
        tmp_path,
        [
            {"instruction": "根据 signal 输出 route。", "input": "signal: amber", "output": "L8"},
            {"instruction": "根据 signal 输出 route。", "input": "signal: birch", "output": "R3"},
        ],
    )
    at = _nav_to_chat(tmp_path, monkeypatch, str(out))
    assert not at.exception, [e.message for e in at.exception]
    assert any("单轮" in c.value and "训练时" in c.value for c in at.caption), (
        "必须告知:这个模型按单轮指令格式训练,每条消息独立作答"
    )
    next(b for b in at.button if b.label == "signal: amber").click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert calls[-1]["prompt_text"] == (
        "### Instruction:\n根据 signal 输出 route。\n\n### Input:\nsignal: amber\n\n### Response:\n"
    ), "必须原样使用训练时的提示格式"
    # 第二条:手输入,不带 input;上一轮的问答不进入模型输入
    next(c for c in at.chat_input if "输入消息" in c.placeholder).set_value("signal: cobalt").run()
    assert not at.exception, [e.message for e in at.exception]
    assert calls[-1]["prompt_text"] == ("### Instruction:\nsignal: cobalt\n\n### Response:\n")


def test_chat_keeps_the_chat_template_for_native_models(tmp_path, monkeypatch):
    import src.inference.chat_engine as chat_engine

    calls: list[dict] = []
    monkeypatch.setattr(
        chat_engine,
        "stream_reply",
        lambda m, t, history, **kw: calls.append({"history": history, **kw}) or iter(["ok"]),
    )
    monkeypatch.setattr(chat_engine, "load_chat_model", lambda b, a: (object(), object()))
    out = _run_with_dataset(
        tmp_path,
        [
            {"instruction": "根据 signal 输出 route。", "input": "signal: amber", "output": "L8"},
            {"instruction": "根据 signal 输出 route。", "input": "signal: green", "output": "R6"},
        ],
        protocol="native_chat_answer_only_v1",
    )
    at = _nav_to_chat(tmp_path, monkeypatch, str(out))
    assert not at.exception, [e.message for e in at.exception]
    assert not any("单轮" in c.value for c in at.caption), "对话模板训练的模型不出单轮说明"
    next(b for b in at.button if b.label == "signal: amber").click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert calls[-1].get("prompt_text") is None, "native 协议照常走对话模板"
    assert calls[-1]["history"] == [
        {"role": "user", "content": "根据 signal 输出 route。\n\nsignal: amber"}
    ]


def test_single_turn_model_can_try_several_inputs_at_once(tmp_path, monkeypatch):
    """单轮模型的批量试用:每行一条输入,一次跑完出成表;每条独立、不带前文。"""
    import src.inference.chat_engine as chat_engine

    calls: list[dict] = []

    def _fake_stream(model, tokenizer, history, **kwargs):
        calls.append({"history": history, **kwargs})
        return iter(["ok"])

    monkeypatch.setattr(chat_engine, "stream_reply", _fake_stream)
    monkeypatch.setattr(chat_engine, "load_chat_model", lambda b, a: (object(), object()))
    out = _run_with_dataset(
        tmp_path,
        [
            {"instruction": "根据 signal 输出 route。", "input": "signal: amber", "output": "L8"},
            {"instruction": "根据 signal 输出 route。", "input": "signal: green", "output": "R6"},
        ],
    )
    at = _nav_to_chat(tmp_path, monkeypatch, str(out))
    assert not at.exception, [e.message for e in at.exception]
    next(t for t in at.text_area if "每行一条" in t.label).set_value(
        "signal: amber\n\nsignal: cobalt"
    ).run()
    next(b for b in at.button if b.label == "▶️ 批量试一遍").click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert len(calls) == 2, "两条输入各跑一次"
    # 共用说明会自动带在每行前面(R212);上一条的问答不进入这条的输入
    assert calls[1]["prompt_text"] == (
        "### Instruction:\n根据 signal 输出 route。\n\n### Input:\nsignal: cobalt\n\n### Response:\n"
    ), "每条独立作答,不带上一条"
    table = at.table[0].value
    assert list(table["输入"]) == ["signal: amber", "signal: cobalt"]
    assert list(table["模型输出"]) == ["ok", "ok"]


def test_batch_trial_grades_against_expected_answers(tmp_path, monkeypatch):
    """写了期望答案的行要判对错并给出合计;没写的只出输出。"""
    import src.inference.chat_engine as chat_engine

    answers = iter(["L8", "L9", "L8"])

    def _fake_stream(model, tokenizer, history, **kwargs):
        return iter([next(answers)])

    monkeypatch.setattr(chat_engine, "stream_reply", _fake_stream)
    monkeypatch.setattr(chat_engine, "load_chat_model", lambda b, a: (object(), object()))
    out = _run_with_dataset(
        tmp_path,
        [{"instruction": "根据 signal 输出 route。", "input": "signal: amber", "output": "L8"}],
    )
    at = _nav_to_chat(tmp_path, monkeypatch, str(out))
    next(t for t in at.text_area if "每行一条" in t.label).set_value(
        "signal: amber | L8\nsignal: green | L6\n信号灯变红"
    ).run()
    next(b for b in at.button if b.label == "▶️ 批量试一遍").click().run()
    assert not at.exception, [e.message for e in at.exception]
    table = at.table[0].value
    assert list(table["输入"]) == ["signal: amber", "signal: green", "信号灯变红"]
    assert list(table["模型输出"]) == ["L8", "L9", "L8"]
    assert list(table["期望答案"]) == ["L8", "L6", None]
    assert list(table["对得上吗"]) == ["✅ 一致", "❌ 不一致", "（没写期望）"]
    assert any("1 / 2" in c.value and "期望答案" in c.value for c in at.caption), "要给合计"


def test_batch_trial_can_be_prefilled_with_training_rows_and_answers(tmp_path, monkeypatch):
    import src.inference.chat_engine as chat_engine

    monkeypatch.setattr(chat_engine, "load_chat_model", lambda b, a: (object(), object()))
    out = _run_with_dataset(
        tmp_path,
        [{"instruction": "根据 signal 输出 route。", "input": "signal: amber", "output": "L8"}],
    )
    at = _nav_to_chat(tmp_path, monkeypatch, str(out))
    next(b for b in at.button if "带答案" in b.label).click().run()
    assert not at.exception, [e.message for e in at.exception]
    box = next(t for t in at.text_area if "每行一条" in t.label)
    assert box.value == "signal: amber | L8", "共用说明单独放,每行只放小输入"
    shared_box = next(t for t in at.text_input if "共用任务说明" in t.label)
    assert shared_box.value == "根据 signal 输出 route。"


def test_batch_trial_sends_the_training_format_for_rows_with_a_shared_instruction(
    tmp_path, monkeypatch
):
    """R211 遗留:批量行里的「指令 + 空行 + 输入」要逐字还原,不能并成一行。"""
    import src.inference.chat_engine as chat_engine

    calls: list[dict] = []
    monkeypatch.setattr(
        chat_engine,
        "stream_reply",
        lambda m, t, history, **kw: calls.append(kw) or iter(["L8"]),
    )
    monkeypatch.setattr(chat_engine, "load_chat_model", lambda b, a: (object(), object()))
    out = _run_with_dataset(
        tmp_path,
        [
            {"instruction": "根据 signal 输出 route。", "input": "signal: amber", "output": "L8"},
            {"instruction": "根据 signal 输出 route。", "input": "signal: green", "output": "R6"},
        ],
    )
    at = _nav_to_chat(tmp_path, monkeypatch, str(out))
    next(b for b in at.button if "带答案" in b.label).click().run()
    next(b for b in at.button if b.label == "▶️ 批量试一遍").click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert calls[0]["prompt_text"] == (
        "### Instruction:\n根据 signal 输出 route。\n\n### Input:\nsignal: amber\n\n### Response:\n"
    )


def test_batch_trial_marks_rows_whose_output_contains_the_expected_answer(tmp_path, monkeypatch):
    """完全一致才算对;输出里带着期望答案但多了别的,单独标出来,不混进对的合计。"""
    import src.inference.chat_engine as chat_engine

    answers = iter(["L8", "答案是 L8。", "L9"])

    def _fake_stream(model, tokenizer, history, **kwargs):
        return iter([next(answers)])

    monkeypatch.setattr(chat_engine, "stream_reply", _fake_stream)
    monkeypatch.setattr(chat_engine, "load_chat_model", lambda b, a: (object(), object()))
    out = _run_with_dataset(
        tmp_path,
        [{"instruction": "问", "output": "L8"}, {"instruction": "问二", "output": "L9"}],
    )
    at = _nav_to_chat(tmp_path, monkeypatch, str(out))
    next(t for t in at.text_area if "每行一条" in t.label).set_value(
        "甲 | L8\n乙 | L8\n丙 | L6"
    ).run()
    next(b for b in at.button if b.label == "▶️ 批量试一遍").click().run()
    assert not at.exception, [e.message for e in at.exception]
    table = at.table[0].value
    assert list(table["对得上吗"]) == ["✅ 一致", "⚠️ 包含期望答案，但不完全一致", "❌ 不一致"]
    assert any("完全一致：1 / 3" in c.value and "另有 1 条" in c.value for c in at.caption)


def test_batch_results_are_saved_under_outputs_trials(tmp_path, monkeypatch):
    """刷新就丢的结果自动存一份到 outputs/trials/,页面写明存到了哪里。"""
    import src.inference.chat_engine as chat_engine

    monkeypatch.setattr(chat_engine, "load_chat_model", lambda b, a: (object(), object()))
    out = _run_with_dataset(tmp_path, [{"instruction": "问", "output": "L8"}])
    at = _nav_to_chat(tmp_path, monkeypatch, str(out))
    next(t for t in at.text_area if "每行一条" in t.label).set_value("甲 | L8").run()
    next(b for b in at.button if b.label == "▶️ 批量试一遍").click().run()
    assert not at.exception, [e.message for e in at.exception]
    saved = list((tmp_path / "outputs" / "trials").glob("batch-trial-*.csv"))
    assert len(saved) == 1, saved
    assert "L8" in saved[0].read_text(encoding="utf-8-sig")
    assert any("outputs/trials" in c.value and "已存" in c.value for c in at.caption), [
        c.value for c in at.caption
    ]


def test_past_batch_trials_can_be_reopened_from_a_list(tmp_path, monkeypatch):
    """存下来的批次在页面上列出来(新的在前),点一份就能重新看表。"""
    import src.inference.chat_engine as chat_engine

    monkeypatch.setattr(chat_engine, "load_chat_model", lambda b, a: (object(), object()))
    out = _run_with_dataset(tmp_path, [{"instruction": "问", "output": "L8"}])
    at = _nav_to_chat(tmp_path, monkeypatch, str(out))

    def _run_batch(text: str) -> None:
        box = next(t for t in at.text_area if "每行一条" in t.label)
        box.set_value(text).run()
        next(b for b in at.button if b.label == "▶️ 批量试一遍").click().run()

    _run_batch("甲 | L8")
    _run_batch("乙 | L9")
    next(b for b in at.button if b.label == "🧹 清掉这批结果").click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert not at.table, "清掉后不再显示结果表"
    history = [b.label for b in at.button if "条 ·" in b.label]
    assert len(history) == 2, history
    assert all("1 条" in h and "一致 0 / 1" in h for h in history), history
    next(b for b in at.button if "1 条" in b.label).click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert list(at.table[0].value["输入"]) in (["甲"], ["乙"])


def test_a_saved_batch_trial_can_be_deleted_after_confirming(tmp_path, monkeypatch):
    """列表里每份可删:先说明再确认,删的是文件本身。"""
    import src.inference.chat_engine as chat_engine

    monkeypatch.setattr(chat_engine, "load_chat_model", lambda b, a: (object(), object()))
    out = _run_with_dataset(tmp_path, [{"instruction": "问", "output": "L8"}])
    at = _nav_to_chat(tmp_path, monkeypatch, str(out))
    next(t for t in at.text_area if "每行一条" in t.label).set_value("甲 | L8").run()
    next(b for b in at.button if b.label == "▶️ 批量试一遍").click().run()
    saved = list((tmp_path / "outputs" / "trials").glob("batch-trial-*.csv"))
    assert len(saved) == 1

    # AppTest 里 popover 触发器不是 button、内容恒可见(同 00 页删除的先例):
    # 这里钉的是「确认按钮点了才删」。
    assert saved[0].exists()
    next(b for b in at.button if b.label == "确认删除这份结果").click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert not saved[0].exists()
    # 删除后的重绘要下一次运行才体现在 AppTest 的元素树里
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    assert not any("1 条 ·" in b.label for b in at.button), "列表同步消失"


def test_two_saved_batch_trials_can_be_compared_side_by_side(tmp_path, monkeypatch):
    """历史里选两份,按输入逐题并排;甲乙各是谁、生成条件、合计都写明。"""
    import src.inference.chat_engine as chat_engine

    answers = iter(["L8", "L9"])

    monkeypatch.setattr(chat_engine, "stream_reply", lambda m, t, h, **k: iter([next(answers)]))
    monkeypatch.setattr(chat_engine, "load_chat_model", lambda b, a: (object(), object()))
    out = _run_with_dataset(tmp_path, [{"instruction": "问", "output": "L8"}])
    at = _nav_to_chat(tmp_path, monkeypatch, str(out))
    for text in ("甲 | L8", "甲 | L6"):
        next(t for t in at.text_area if "每行一条" in t.label).set_value(text).run()
        next(b for b in at.button if b.label == "▶️ 批量试一遍").click().run()
    assert not at.exception, [e.message for e in at.exception]
    picker = next(m for m in at.multiselect if "对比" in m.label)
    picker.set_value(list(picker.options)).run()
    assert not at.exception, [e.message for e in at.exception]
    assert not any("选满两份" in c.value for c in at.caption)
    # 第一张表是最近一批的结果(dict 按列),对比表在其后
    compare_table = at.table[1].value
    assert list(compare_table["输入"]) == ["甲"]
    # 后跑的那一份(输出 L9)更新,是甲;先跑的(L8)是乙——不论两份是否落在同一秒
    assert [list(compare_table["甲 输出"]), list(compare_table["乙 输出"])] == [["L9"], ["L8"]]
    assert any("1 / 1" in c.value and "0 / 1" in c.value for c in at.caption)
    # 选了三份以上:只留前两份,第三份自动退选(多选框最多两份)
    for text in ("丙 | L7",):
        next(t for t in at.text_area if "每行一条" in t.label).set_value(text).run()
        next(b for b in at.button if b.label == "▶️ 批量试一遍").click().run()
    picker = next(m for m in at.multiselect if "对比" in m.label)
    picker.set_value(list(picker.options)).run()
    assert not at.exception, [e.message for e in at.exception]
    assert len(next(m for m in at.multiselect if "对比" in m.label).value) == 2, "最多留两份"
    assert not any("一次只比较两份" in c.value for c in at.caption)


def test_wrong_batch_rows_can_be_handed_over_as_a_check_sheet(tmp_path, monkeypatch):
    """有答错的题才出现「核对清单」下载;全对时不出现。"""
    import src.inference.chat_engine as chat_engine

    answers = iter(["L8", "L9", "L8"])

    def _fake_stream(model, tokenizer, history, **kwargs):
        return iter([next(answers)])

    monkeypatch.setattr(chat_engine, "stream_reply", _fake_stream)
    monkeypatch.setattr(chat_engine, "load_chat_model", lambda b, a: (object(), object()))
    out = _run_with_dataset(
        tmp_path,
        [{"instruction": "根据 signal 输出 route。", "input": "signal: amber", "output": "L8"}],
    )
    at = _nav_to_chat(tmp_path, monkeypatch, str(out))

    def _run(text: str) -> None:
        next(t for t in at.text_area if "每行一条" in t.label).set_value(text).run()
        next(b for b in at.button if b.label == "▶️ 批量试一遍").click().run()

    _run("signal: amber | L8\nsignal: green | L6")
    assert not at.exception, [e.message for e in at.exception]
    assert any("正确答案" in d.label or "答错的题" in d.label for d in at.get("download_button")), (
        "有答错的题要给核对清单"
    )

    _run("signal: amber | L8")
    assert not at.exception, [e.message for e in at.exception]
    assert not any("答错的题" in d.label for d in at.get("download_button")), "全对就不出清单"


def test_a_wrong_chat_reply_can_be_noted_and_handed_over(tmp_path, monkeypatch):
    """单条对话里发现答错:点一下记下来,几条一起导出核对清单;确认后可清掉。"""
    import src.inference.chat_engine as chat_engine

    _replies = iter(["L9", "R3"])
    monkeypatch.setattr(chat_engine, "stream_reply", lambda m, t, h, **_: iter([next(_replies)]))
    monkeypatch.setattr(chat_engine, "load_chat_model", lambda b, a: (object(), object()))
    out = _run_with_dataset(
        tmp_path,
        [{"instruction": "根据 signal 输出 route。", "input": "signal: amber", "output": "L8"}],
    )
    at = _nav_to_chat(tmp_path, monkeypatch, str(out))

    def _ask(text: str) -> None:
        next(c for c in at.chat_input if "输入消息" in c.placeholder).set_value(text).run()
        assert not at.exception, [e.message for e in at.exception]

    _ask("signal: green")
    assert not any("记下的答错" in e.label for e in at.expander), "还没记的时候不出入口"
    next(b for b in at.button if "记下这条" in b.label).click().run()
    assert not at.exception, [e.message for e in at.exception]

    _ask("signal: birch")
    next(b for b in at.button if "记下这条" in b.label).click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert any(e.label.startswith("📝 记下的答错（2 条）") for e in at.expander), "两条都要记下"
    assert any("答错的题" in d.label for d in at.get("download_button")), "要能导出核对清单"

    # 手滑点错:单条可撤,撤的是被点的那一条
    next(b for b in at.button if "撤回第 2 条" in b.label).click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert any(e.label.startswith("📝 记下的答错（1 条）") for e in at.expander)
    # 对话记录里两条都在;记下的清单里只剩 L9 这一条
    _shown = [m.value for m in at.markdown]
    assert _shown.count("L9") == 2 and _shown.count("R3") == 1

    next(b for b in at.button if "确认清掉" in b.label).click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert not any("记下的答错" in e.label for e in at.expander)


def test_a_noted_reply_shows_that_it_is_noted_and_can_be_unnoted(tmp_path, monkeypatch):
    """记过的回复按钮变成「已记下」;再点一次取消;在清单里撤回后按钮也变回去。"""
    import src.inference.chat_engine as chat_engine

    monkeypatch.setattr(chat_engine, "stream_reply", lambda m, t, h, **_: iter(["L9"]))
    monkeypatch.setattr(chat_engine, "load_chat_model", lambda b, a: (object(), object()))
    out = _run_with_dataset(
        tmp_path,
        [{"instruction": "根据 signal 输出 route。", "input": "signal: amber", "output": "L8"}],
    )
    at = _nav_to_chat(tmp_path, monkeypatch, str(out))

    def _run() -> None:
        assert not at.exception, [e.message for e in at.exception]

    def _note_button():
        return next(b for b in at.button if "记下" in b.label or "已记下" in b.label)

    next(c for c in at.chat_input if "输入消息" in c.placeholder).set_value("signal: green").run()
    _run()
    assert "记下这条" in _note_button().label
    _note_button().click().run()
    _run()
    assert "已记下" in _note_button().label
    assert any(e.label.startswith("📝 记下的答错（1 条）") for e in at.expander)

    # 在清单里撤回 → 回复上的按钮变回去
    next(b for b in at.button if "撤回第 1 条" in b.label).click().run()
    _run()
    assert "记下这条" in _note_button().label
    assert not any("记下的答错" in e.label for e in at.expander)

    # 再记一次,然后在回复上再点一次 = 取消
    _note_button().click().run()
    _run()
    _note_button().click().run()
    _run()
    assert "记下这条" in _note_button().label
    assert not any("记下的答错" in e.label for e in at.expander)


def test_noted_wrong_replies_survive_reopening_the_page(tmp_path, monkeypatch):
    """记下的答错落盘:换一次新的页面会话还在;清掉后不再读回。"""
    import src.inference.chat_engine as chat_engine

    monkeypatch.setattr(chat_engine, "stream_reply", lambda m, t, h, **_: iter(["L9"]))
    monkeypatch.setattr(chat_engine, "load_chat_model", lambda b, a: (object(), object()))
    out = _run_with_dataset(
        tmp_path,
        [{"instruction": "根据 signal 输出 route。", "input": "signal: amber", "output": "L8"}],
    )
    at = _nav_to_chat(tmp_path, monkeypatch, str(out))
    next(c for c in at.chat_input if "输入消息" in c.placeholder).set_value("signal: green").run()
    next(b for b in at.button if "记下这条" in b.label).click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert (tmp_path / "outputs" / "trials" / "noted-wrong.json").exists(), "要落盘"

    fresh = _nav_to_chat(tmp_path, monkeypatch, str(out))
    assert not fresh.exception, [e.message for e in fresh.exception]
    assert any(e.label.startswith("📝 记下的答错（1 条）") for e in fresh.expander), "新会话要读回"
    assert any("green" in m.value for m in fresh.markdown)
    assert any("run-x" in c.value for c in fresh.caption), "每条要写明是哪个模型答的"

    next(b for b in fresh.button if "确认清掉" in b.label).click().run()
    assert not fresh.exception, [e.message for e in fresh.exception]
    assert chat_engine.load_noted_wrong(tmp_path) == []


def test_a_noted_wrong_reply_can_be_corrected_into_training_data(tmp_path, monkeypatch):
    """记下的答错题:填上正确答案,直接补成一个可训练的数据文件(不用绕 CSV)。"""
    import src.inference.chat_engine as chat_engine

    monkeypatch.setattr(chat_engine, "stream_reply", lambda m, t, h, **_: iter(["L9"]))
    monkeypatch.setattr(chat_engine, "load_chat_model", lambda b, a: (object(), object()))
    out = _run_with_dataset(
        tmp_path,
        [{"instruction": "根据 signal 输出 route。", "input": "signal: amber", "output": "L8"}],
    )
    at = _nav_to_chat(tmp_path, monkeypatch, str(out))
    next(b for b in at.button if b.label.endswith("signal: amber")).click().run()
    next(b for b in at.button if "记下这条" in b.label).click().run()
    assert not at.exception, [e.message for e in at.exception]

    next(t for t in at.text_input if "正确答案" in t.label).set_value("L6").run()
    next(b for b in at.button if "补进训练集" in b.label).click().run()
    assert not at.exception, [e.message for e in at.exception]
    rows = chat_engine.load_corrections(tmp_path / "outputs" / "corrections" / "run-x.json")
    assert rows == [
        {"instruction": "根据 signal 输出 route。", "input": "signal: amber", "output": "L6"}
    ]
    assert not any("记下的答错" in e.label for e in at.expander), "补过的题从清单里拿掉"


def test_wrong_batch_rows_can_be_corrected_into_training_data(tmp_path, monkeypatch):
    """批量试用里答错的题:改对后直接补进训练数据;期望答案预填,补过的不再列出。"""
    import src.inference.chat_engine as chat_engine

    _replies = iter(["L8", "L9"])

    def _fake_stream(model, tokenizer, history, **kwargs):
        return iter([next(_replies)])

    monkeypatch.setattr(chat_engine, "stream_reply", _fake_stream)
    monkeypatch.setattr(chat_engine, "load_chat_model", lambda b, a: (object(), object()))
    out = _run_with_dataset(
        tmp_path,
        [{"instruction": "根据 signal 输出 route。", "input": "signal: amber", "output": "L8"}],
    )
    at = _nav_to_chat(tmp_path, monkeypatch, str(out))
    next(t for t in at.text_area if "每行一条" in t.label).set_value(
        "signal: amber | L8\nsignal: green | L6\n信号灯变红"
    ).run()
    next(b for b in at.button if b.label == "▶️ 批量试一遍").click().run()
    assert not at.exception, [e.message for e in at.exception]
    # 「信号灯变红」没写期望,不算答错
    assert any(e.label.startswith("✏️ 改对答错的题（1 条）") for e in at.expander)
    fix = next(t for t in at.text_input if t.label == "正确答案 · signal: green")
    assert fix.value == "L6", "写了期望答案的题预填期望答案"
    next(b for b in at.button if b.label == "➕ 补进 signal: green").click().run()
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    rows = chat_engine.load_corrections(tmp_path / "outputs" / "corrections" / "run-x.json")
    # 题面与试用时发的一致:共用任务说明(从训练数据带出)+ 这条输入
    assert rows == [
        {"instruction": "根据 signal 输出 route。", "input": "signal: green", "output": "L6"}
    ]
    assert not any("改对答错的题" in e.label for e in at.expander), "补过的拿掉"
    assert not any(t.label == "正确答案 · signal: green" for t in at.text_input)


def test_adding_the_same_correction_twice_keeps_one_row(tmp_path, monkeypatch):
    """同一道题补第二次不重复存,并告诉用户已经在里面了。"""
    import src.inference.chat_engine as chat_engine

    monkeypatch.setattr(chat_engine, "stream_reply", lambda m, t, h, **_: iter(["L9"]))
    monkeypatch.setattr(chat_engine, "load_chat_model", lambda b, a: (object(), object()))
    out = _run_with_dataset(
        tmp_path,
        [{"instruction": "根据 signal 输出 route。", "input": "signal: amber", "output": "L8"}],
    )
    at = _nav_to_chat(tmp_path, monkeypatch, str(out))
    text = "signal: green | L6"
    for _ in range(2):
        next(t for t in at.text_area if "每行一条" in t.label).set_value(text).run()
        next(b for b in at.button if b.label == "▶️ 批量试一遍").click().run()
        assert not at.exception, [e.message for e in at.exception]
        next(b for b in at.button if b.label.startswith("➕ 补进 signal: green")).click().run()
        assert not at.exception, [e.message for e in at.exception]
    path = tmp_path / "outputs" / "corrections" / "run-x.json"
    assert chat_engine.load_corrections(path) == [
        {"instruction": "根据 signal 输出 route。", "input": "signal: green", "output": "L6"}
    ]
    assert not any("改对答错的题" in e.label for e in at.expander)


def test_a_conflicting_answer_needs_confirming_before_it_is_stored(tmp_path, monkeypatch):
    """同一道题换了答案再补:先提示之前存的答案,确认后才存第二行。"""
    import src.inference.chat_engine as chat_engine

    monkeypatch.setattr(chat_engine, "stream_reply", lambda m, t, h, **_: iter(["L9"]))
    monkeypatch.setattr(chat_engine, "load_chat_model", lambda b, a: (object(), object()))
    out = _run_with_dataset(
        tmp_path,
        [{"instruction": "根据 signal 输出 route。", "input": "signal: amber", "output": "L8"}],
    )
    at = _nav_to_chat(tmp_path, monkeypatch, str(out))
    path = tmp_path / "outputs" / "corrections" / "run-x.json"

    def _run_batch_add(text: str) -> None:
        next(t for t in at.text_area if "每行一条" in t.label).set_value(text).run()
        next(b for b in at.button if b.label == "▶️ 批量试一遍").click().run()
        next(b for b in at.button if b.label.startswith("➕ 补进 signal: green")).click().run()
        assert not at.exception, [e.message for e in at.exception]

    _run_batch_add("signal: green | L6")
    assert len(chat_engine.load_corrections(path)) == 1

    _run_batch_add("signal: green | L7")
    assert len(chat_engine.load_corrections(path)) == 1, "答案冲突时先不存"
    assert any(
        "之前补过答案" in w.value and "L6" in w.value and "L7" in w.value for w in at.warning
    )
    next(b for b in at.button if "确认用新答案" in b.label).click().run()
    assert not at.exception, [e.message for e in at.exception]
    rows = chat_engine.load_corrections(path)
    assert [r["output"] for r in rows] == ["L6", "L7"]
    assert not any("改对答错的题" in e.label for e in at.expander)


def test_a_conflicting_answer_can_replace_the_old_row_instead_of_adding_one(tmp_path, monkeypatch):
    """同一道题换了答案:除了「再存一行」,也可以直接替换掉之前那行,不留两行。"""
    import src.inference.chat_engine as chat_engine

    monkeypatch.setattr(chat_engine, "stream_reply", lambda m, t, h, **_: iter(["L9"]))
    monkeypatch.setattr(chat_engine, "load_chat_model", lambda b, a: (object(), object()))
    out = _run_with_dataset(
        tmp_path,
        [{"instruction": "根据 signal 输出 route。", "input": "signal: amber", "output": "L8"}],
    )
    at = _nav_to_chat(tmp_path, monkeypatch, str(out))
    path = tmp_path / "outputs" / "corrections" / "run-x.json"

    def _run_batch_add(text: str) -> None:
        next(t for t in at.text_area if "每行一条" in t.label).set_value(text).run()
        next(b for b in at.button if b.label == "▶️ 批量试一遍").click().run()
        next(b for b in at.button if b.label.startswith("➕ 补进 signal: green")).click().run()
        assert not at.exception, [e.message for e in at.exception]

    _run_batch_add("signal: green | L6")
    _run_batch_add("signal: green | L7")
    next(b for b in at.button if "用新答案替换之前那行" in b.label).click().run()
    assert not at.exception, [e.message for e in at.exception]
    rows = chat_engine.load_corrections(path)
    assert [r["output"] for r in rows] == ["L7"], "同一道题只留新答案这一行"
    assert not any("之前补过答案" in w.value for w in at.warning)


def test_editing_a_row_that_has_a_conflicting_row_can_replace_it(tmp_path, monkeypatch):
    """改某一行的答案、而同题另一行答案不同:可以直接保存并替换另一行。"""
    import src.inference.chat_engine as chat_engine

    monkeypatch.setattr(chat_engine, "stream_reply", lambda m, t, h, **_: iter(["L9"]))
    monkeypatch.setattr(chat_engine, "load_chat_model", lambda b, a: (object(), object()))
    out = _run_with_dataset(
        tmp_path,
        [{"instruction": "根据 signal 输出 route。", "input": "signal: amber", "output": "L8"}],
    )
    at = _nav_to_chat(tmp_path, monkeypatch, str(out))
    path = tmp_path / "outputs" / "corrections" / "run-x.json"

    def _run_batch_add(text: str) -> None:
        next(t for t in at.text_area if "每行一条" in t.label).set_value(text).run()
        next(b for b in at.button if b.label == "▶️ 批量试一遍").click().run()
        next(b for b in at.button if b.label.startswith("➕ 补进 signal: green")).click().run()
        assert not at.exception, [e.message for e in at.exception]

    _run_batch_add("signal: green | L6")
    _run_batch_add("signal: green | L7")
    next(b for b in at.button if "确认用新答案" in b.label).click().run()
    assert [r["output"] for r in chat_engine.load_corrections(path)] == ["L6", "L7"]
    # 列表里标出这两行互相对应:同一道题有两个答案
    listed = next(t for t in at.table if "备注" in str(t.value)).value
    assert all("另一个答案" in note for note in listed["备注"]), listed
    box = next(t for t in at.text_input if "改这一行的正确答案" in t.label)
    box.set_value("L5").run()
    next(b for b in at.button if b.label == "保存改好的答案").click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert any("已经存过另一个答案" in e.value for e in at.error)
    # 改了输入框里的答案(不再是冲突的那个):旧提示自己消失
    box = next(t for t in at.text_input if "改这一行的正确答案" in t.label)
    box.set_value("L5x").run()
    assert not any("已经存过另一个答案" in e.value for e in at.error)
    box.set_value("L5").run()
    assert not any("已经存过另一个答案" in e.value for e in at.error), "旧提示不会自己回来"
    next(b for b in at.button if b.label == "保存改好的答案").click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert any("已经存过另一个答案" in e.value for e in at.error), "再点保存时重新提示"
    next(b for b in at.button if b.label == "保存，并替换另一行").click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert [r["output"] for r in chat_engine.load_corrections(path)] == ["L5"]
    assert not any("已经存过另一个答案" in e.value for e in at.error)


def test_added_training_rows_can_be_sent_to_the_training_page(tmp_path, monkeypatch):
    """有补充数据时出现「拿去训练」的键;交接内容和接收端按 wizard_handoff 先例接线。"""
    import src.inference.chat_engine as chat_engine
    from ui.components.training_handoff import corrections_handoff

    monkeypatch.setattr(chat_engine, "stream_reply", lambda m, t, h, **_: iter(["L9"]))
    monkeypatch.setattr(chat_engine, "load_chat_model", lambda b, a: (object(), object()))
    out = _run_with_dataset(
        tmp_path,
        [{"instruction": "根据 signal 输出 route。", "input": "signal: amber", "output": "L8"}],
    )
    at = _nav_to_chat(tmp_path, monkeypatch, str(out))
    assert not any("拿这些补充数据去训练" in b.label for b in at.button), "没有数据时不出现"
    next(t for t in at.text_area if "每行一条" in t.label).set_value("signal: green | L6").run()
    next(b for b in at.button if b.label == "▶️ 批量试一遍").click().run()
    next(b for b in at.button if b.label.startswith("➕ 补进 signal: green")).click().run()
    assert any(b.label == "🏋️ 拿这些补充数据去训练" for b in at.button)

    path = tmp_path / "outputs" / "corrections" / "run-x.json"
    assert corrections_handoff(path, 3, "run-x") == {
        "path": str(path),
        "rows": 3,
        "source": "chat_corrections",
        "model": "run-x",
        "base_model": "",
    }
    # 点下去当场跳到训练页:横幅写出来,数据集字段预填成这份文件。接收端的完整断言
    # (横幅只出现一次、字段值保留)在 test_lab_preflight_handoff_ui.py 里
    next(b for b in at.button if b.label == "🏋️ 拿这些补充数据去训练").click().run()
    assert any("对话页的补充数据" in str(x.value) for x in at.success), [
        str(x.value)[:120] for x in at.success
    ]
    assert next(t for t in at.text_input if t.label == "数据集（HF 名称或本地路径）").value == (
        str(path)
    )


def test_a_merged_model_says_which_adapter_it_was_merged_from(tmp_path, monkeypatch):
    """合并产物带着来源记录时,对话页写明它是哪次训练的哪个 adapter 合并来的。"""
    import src.inference.chat_engine as chat_engine

    monkeypatch.setattr(chat_engine, "load_chat_model", lambda b, a: (object(), object()))
    merged = tmp_path / "outputs" / "merged" / "release-1"
    merged.mkdir(parents=True)
    (merged / "config.json").write_text("{}", encoding="utf-8")
    (merged / "model.safetensors").write_bytes(b"x")
    at = _nav_to_chat(tmp_path, monkeypatch, str(merged))
    assert not any("合并而来" in c.value for c in at.caption), "没有来源记录时不编"
    (merged / "merge_source.json").write_text(
        '{"adapter_dir": "/elsewhere/sft/run-a", "base_model": "Qwen/Qwen3-1.7B"}',
        encoding="utf-8",
    )
    at = _nav_to_chat(tmp_path, monkeypatch, str(merged))
    assert not at.exception, [e.message for e in at.exception]
    note = next(c.value for c in at.caption if "合并而来" in c.value)
    assert "run-a" in note and "Qwen/Qwen3-1.7B" in note


def test_an_added_training_row_can_be_corrected_in_place(tmp_path, monkeypatch):
    """补错了的训练数据可以在页面上直接改答案,不用删了重补。"""
    import src.inference.chat_engine as chat_engine

    monkeypatch.setattr(chat_engine, "stream_reply", lambda m, t, h, **_: iter(["L9"]))
    monkeypatch.setattr(chat_engine, "load_chat_model", lambda b, a: (object(), object()))
    out = _run_with_dataset(
        tmp_path,
        [{"instruction": "根据 signal 输出 route。", "input": "signal: amber", "output": "L8"}],
    )
    at = _nav_to_chat(tmp_path, monkeypatch, str(out))
    next(t for t in at.text_area if "每行一条" in t.label).set_value("signal: green | L6").run()
    next(b for b in at.button if b.label == "▶️ 批量试一遍").click().run()
    next(b for b in at.button if b.label.startswith("➕ 补进 signal: green")).click().run()
    assert any(e.label.startswith("📚 已补的训练数据（1 行）") for e in at.expander)
    assert any("不是在当前这个模型上接着练" in c.value for c in at.caption), "说明要如实"
    assert not any("继续训练" in c.value for c in at.caption), "训练页并不支持接着练,不能这么说"
    box = next(t for t in at.text_input if "改这一行的正确答案" in t.label)
    assert box.value == "L6", "输入框里预先填着现在的答案"
    box.set_value("L7").run()
    next(b for b in at.button if b.label == "保存改好的答案").click().run()
    assert not at.exception, [e.message for e in at.exception]
    shown = next(t for t in at.table if "正确答案" in str(t.value)).value
    assert list(shown["正确答案"]) == ["L7"]
    assert next(t for t in at.text_input if "改这一行的正确答案" in t.label).value == "L7"
    # 空答案不落盘,并说明原因
    box = next(t for t in at.text_input if "改这一行的正确答案" in t.label)
    box.set_value("  ").run()
    next(b for b in at.button if b.label == "保存改好的答案").click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert any("答案不能为空" in e.value for e in at.error)
    rows = (tmp_path / "outputs" / "corrections" / "run-x.json").read_text(encoding="utf-8")
    assert '"L7"' in rows and '"L6"' not in rows


def test_added_training_rows_can_be_seen_and_removed(tmp_path, monkeypatch):
    """补进去的训练数据在页面上看得到、能删掉。"""
    import src.inference.chat_engine as chat_engine

    monkeypatch.setattr(chat_engine, "stream_reply", lambda m, t, h, **_: iter(["L9"]))
    monkeypatch.setattr(chat_engine, "load_chat_model", lambda b, a: (object(), object()))
    out = _run_with_dataset(
        tmp_path,
        [{"instruction": "根据 signal 输出 route。", "input": "signal: amber", "output": "L8"}],
    )
    at = _nav_to_chat(tmp_path, monkeypatch, str(out))
    assert not any("已补的训练数据" in e.label for e in at.expander), "还没有数据时不出现"
    next(t for t in at.text_area if "每行一条" in t.label).set_value("signal: green | L6").run()
    next(b for b in at.button if b.label == "▶️ 批量试一遍").click().run()
    next(b for b in at.button if b.label.startswith("➕ 补进 signal: green")).click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert any(e.label.startswith("📚 已补的训练数据（1 行）") for e in at.expander)
    assert any("signal: green" in str(t.value) for t in at.table)
    next(b for b in at.button if "确认删掉第 1 行" in b.label).click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert not any("已补的训练数据" in e.label for e in at.expander)
    assert not (tmp_path / "outputs" / "corrections" / "run-x.json").exists()


def test_chat_page_says_when_the_model_list_is_cut(tmp_path, monkeypatch):
    """本地模型超过清单上限时说明「只列出最新的 30 个」,并指出找不到时的出路。"""
    for i in range(101):  # 清单上限 100(R261):下拉框本身支持打字搜索,所以敢多列
        _model(tmp_path, f"run-{i:03d}")
    at = _nav_to_chat(tmp_path, monkeypatch, None)
    assert not at.exception, [e.message for e in at.exception]
    notice = next(c.value for c in at.caption if "只列出最新的" in c.value)
    assert "100" in notice and "打字搜索" in notice and "路径" in notice


def test_chat_page_lists_up_to_a_hundred_models_without_a_notice(tmp_path, monkeypatch):
    for i in range(60):
        _model(tmp_path, f"run-{i:03d}")
    at = _nav_to_chat(tmp_path, monkeypatch, None)
    assert not at.exception, [e.message for e in at.exception]
    assert not any("只列出最新的" in c.value for c in at.caption)


def test_model_picker_says_it_can_be_typed_into():
    """下拉框能打字搜索,但界面上看不出来:在控件说明里说一句。"""
    import re

    source = (UI / "views" / "06_Chat.py").read_text(encoding="utf-8")
    helps = re.findall(r"help=\((.*?)\),\n", source, flags=re.DOTALL)
    picker = next(h for h in helps if "outputs/ 扫描" in h)
    assert "打字搜索" in picker, picker


def test_chat_page_can_load_the_second_of_two_same_named_models(tmp_path, monkeypatch):
    """R269：两个 run 里都有叫 adapter 的产物。选第二个，加载的必须是第二个，
    不能因为标签相同而静默加载第一个。"""
    from src.inference import chat_engine

    first = tmp_path / "outputs" / "sft" / "run-a" / "adapter"
    second = tmp_path / "outputs" / "sft" / "run-b" / "adapter"
    for d in (first, second):
        d.mkdir(parents=True)
        (d / "adapter_config.json").write_text(
            json.dumps({"base_model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct"}),
            encoding="utf-8",
        )
    loaded = []
    monkeypatch.setattr(
        chat_engine,
        "load_chat_model",
        lambda base, adapter: loaded.append(adapter) or (object(), object()),
    )
    from streamlit.testing.v1 import AppTest

    import ui.config

    at = AppTest.from_file(str(UI / "app.py"), default_timeout=60)
    at.run()
    monkeypatch.setattr(ui.config, "PROJECT_ROOT", tmp_path)
    at = at.switch_page("views/06_Chat.py").run()
    assert not at.exception, [e.message for e in at.exception]
    select = next(s for s in at.sidebar.selectbox if s.label == "模型")
    option_list = list(select.options)
    assert len(set(option_list)) == len(option_list), "下拉框里不能有重复的选项"
    wanted = next(v for v in option_list if "run-b" in v)
    select.select(wanted).run()
    next(b for b in at.button if b.label == "⚡ 加载模型").click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert loaded and loaded[0].startswith(str(second)), loaded
