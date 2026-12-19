"""learnability-probe CLI:候选清单人话输出、存盘回读一致与 CSV 导出。

CLI 进程内调用（monkeypatch sys.argv，参考 test_intake_preflight_cli 的调用
模式），runtime 用 mock factory 替换（参考 test_learnability_probe 的
_factory 模式），不加载真实模型；探针记录全部落在 tmp_path，不碰 outputs/。
"""

import json
import sys

import pytest
from openpyxl import load_workbook

from src.workbench.business_evaluation import Generation
from src.workbench.intake_service import IntakeService
from tests.unit.test_data_materialize import _full


@pytest.fixture()
def store(tmp_path):
    service = IntakeService(tmp_path / "intake")
    session = _full(service)
    session = service.materialize_dataset(session.session_id, session.revision)
    return service, session


def _factory(answer):
    def make(model):
        class Runtime:
            def generate(self, prompt, protocol):
                return Generation(answer, truncated=False)

            def close(self):
                pass

        return Runtime()

    return make


def _mock_runtime(monkeypatch, answer):
    monkeypatch.setattr("src.workbench.learnability_probe._default_runtime", _factory(answer))


def _run_probe(monkeypatch, service, evaluation_root, session, *extra):
    from scripts import data_intake

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "data_intake.py",
            "--store",
            str(service.root),
            "--evaluation-root",
            str(evaluation_root),
            "learnability-probe",
            session.session_id,
            "--revision",
            str(session.revision),
            "--model-path",
            "/tmp/base",
            *map(str, extra),
        ],
    )
    return data_intake.main()


def _run_show(monkeypatch, service, evaluation_root, session, *extra):
    from scripts import data_intake

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "data_intake.py",
            "--store",
            str(service.root),
            "--evaluation-root",
            str(evaluation_root),
            "learnability-probe-show",
            session.session_id,
            *map(str, extra),
        ],
    )
    return data_intake.main()


def test_cli_probe_prints_candidates_in_plain_language(store, tmp_path, monkeypatch, capsys):
    """有分歧时 stderr 逐行列出候选；基座与盲标双信号矛盾的强证据行带 ⚠。"""
    service, session = store
    # 盲标抽样覆盖全部标注行:每个开发集行都有"用户盲标也不认同"的强信号
    pending = service.start_label_verification(session.session_id, session.revision, sample_size=50)
    answers = {item["row_id"]: "用户也不认同的答案" for item in pending["items"]}
    service.submit_label_verification(session.session_id, pending["verification_id"], answers)

    evaluation_root = tmp_path / "eval"
    _mock_runtime(monkeypatch, "绝不正确的答案")
    assert _run_probe(monkeypatch, service, evaluation_root, session) == 0
    out, err = capsys.readouterr()
    payload = json.loads(out)
    candidates = payload["label_error_candidates"]
    assert candidates
    assert "没有发现值得优先核对的行" not in err
    assert "标签问题候选" in err and "候选不等于错误" in err
    for candidate in candidates:
        assert f"行 {candidate['row_id']}" in err
        assert candidate["data_label"] in err
        assert candidate["base_zero_shot"] in err
    # 盲标覆盖全部标注行:每个候选都应是强证据行,逐行带 ⚠
    assert err.count("⚠") == len(candidates)


def test_cli_probe_without_candidates_says_so(store, tmp_path, monkeypatch, capsys):
    """零样本全部命中时没有候选,stderr 明确说明,不装模作样列空表。"""
    service, session = store
    evaluation_root = tmp_path / "eval"
    _mock_runtime(monkeypatch, "yes")  # 全量数据标签都是 yes,即多数类
    assert _run_probe(monkeypatch, service, evaluation_root, session) == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["label_error_candidates"] == []
    assert "没有发现值得优先核对的行" in err
    assert "⚠" not in err


def test_cli_probe_show_roundtrips_candidates_and_note(store, tmp_path, monkeypatch, capsys):
    """存盘→回读:候选字段与 note 原样可得,stderr 同样逐行列出候选。"""
    from scripts import data_intake

    service, session = store
    evaluation_root = tmp_path / "eval"
    pending = service.start_label_verification(session.session_id, session.revision, sample_size=50)
    answers = {item["row_id"]: "用户也不认同的答案" for item in pending["items"]}
    service.submit_label_verification(session.session_id, pending["verification_id"], answers)

    _mock_runtime(monkeypatch, "绝不正确的答案")
    assert _run_probe(monkeypatch, service, evaluation_root, session) == 0
    saved_payload = json.loads(capsys.readouterr().out)
    capsys.readouterr()

    # show 不重新加载模型:此刻把默认运行时换成会炸的工厂,回读仍须成功
    def _boom(model):
        raise AssertionError("learnability-probe-show 不得重新加载模型")

    monkeypatch.setattr("src.workbench.learnability_probe._default_runtime", _boom)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "data_intake.py",
            "--store",
            str(service.root),
            "--evaluation-root",
            str(evaluation_root),
            "learnability-probe-show",
            session.session_id,
        ],
    )
    assert data_intake.main() == 0
    out, err = capsys.readouterr()
    payload = json.loads(out)
    assert payload["kind"] == "learnability_probe"
    # 候选字段与人话说明存盘后原样回读,一字不差
    assert payload["label_error_candidates"] == saved_payload["label_error_candidates"]
    assert payload["candidates_note"] == saved_payload["candidates_note"]
    assert payload["note"] == saved_payload["note"]
    assert payload["label_error_candidates"]
    for candidate in payload["label_error_candidates"]:
        assert f"行 {candidate['row_id']}" in err
    assert err.count("⚠") == len(payload["label_error_candidates"])


def test_cli_probe_export_csv_writes_checklist_with_header(store, tmp_path, monkeypatch, capsys):
    """--export-csv 有候选时落盘:文件存在、带表头、每行候选都在清单里。"""
    service, session = store
    evaluation_root = tmp_path / "eval"
    csv_path = tmp_path / "exports" / "candidates.csv"
    pending = service.start_label_verification(session.session_id, session.revision, sample_size=50)
    answers = {item["row_id"]: "用户也不认同的答案" for item in pending["items"]}
    service.submit_label_verification(session.session_id, pending["verification_id"], answers)

    _mock_runtime(monkeypatch, "绝不正确的答案")
    assert _run_probe(monkeypatch, service, evaluation_root, session, "--export-csv", csv_path) == 0
    out, err = capsys.readouterr()
    assert csv_path.exists()
    text = csv_path.read_bytes().decode("utf-8-sig")
    assert text.startswith("行ID")  # 表头:BOM 之后第一行就是列名
    for candidate in json.loads(out)["label_error_candidates"]:
        assert candidate["row_id"] in text
    assert "候选核对清单已导出" in err


def test_cli_probe_export_csv_without_candidates_writes_nothing(
    store, tmp_path, monkeypatch, capsys
):
    """没有候选时不写 CSV,也不装作导出成功。"""
    service, session = store
    evaluation_root = tmp_path / "eval"
    csv_path = tmp_path / "candidates.csv"
    _mock_runtime(monkeypatch, "yes")  # 全部命中:零候选
    assert _run_probe(monkeypatch, service, evaluation_root, session, "--export-csv", csv_path) == 0
    _, err = capsys.readouterr()
    assert not csv_path.exists()
    assert "没有候选，未生成核对清单 CSV" in err


def test_cli_probe_show_export_csv_matches_saved_candidates(store, tmp_path, monkeypatch, capsys):
    """存盘→show --export-csv:文件内容与探针候选完全一致,与 learnability-probe 同源。"""
    from src.workbench.learnability_probe import candidates_to_csv

    service, session = store
    evaluation_root = tmp_path / "eval"
    csv_path = tmp_path / "exports" / "show-candidates.csv"
    pending = service.start_label_verification(session.session_id, session.revision, sample_size=50)
    answers = {item["row_id"]: "用户也不认同的答案" for item in pending["items"]}
    service.submit_label_verification(session.session_id, pending["verification_id"], answers)

    _mock_runtime(monkeypatch, "绝不正确的答案")
    assert _run_probe(monkeypatch, service, evaluation_root, session) == 0
    saved_payload = json.loads(capsys.readouterr().out)
    capsys.readouterr()
    assert saved_payload["label_error_candidates"]

    # show 不重新加载模型,回读的存盘候选导出为同一份核对清单
    assert _run_show(monkeypatch, service, evaluation_root, session, "--export-csv", csv_path) == 0
    _, err = capsys.readouterr()
    assert csv_path.exists()
    text = csv_path.read_bytes().decode("utf-8-sig")
    expected = candidates_to_csv(saved_payload["label_error_candidates"]).decode("utf-8-sig")
    assert text == expected  # 同一导出逻辑,一字不差
    for candidate in saved_payload["label_error_candidates"]:
        assert candidate["row_id"] in text
    assert "候选核对清单已导出" in err


def test_cli_probe_and_show_export_literal_excel_candidates(store, tmp_path, monkeypatch, capsys):
    service, session = store
    evaluation_root = tmp_path / "eval"
    target = tmp_path / "candidates.xlsx"
    _mock_runtime(monkeypatch, "=1+2")
    assert _run_probe(monkeypatch, service, evaluation_root, session, "--export-xlsx", target) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["label_error_candidates"]
    sheet = load_workbook(target, data_only=False).active
    assert sheet.max_row == len(payload["label_error_candidates"]) + 1
    assert sheet["C2"].value == "=1+2" and sheet["C2"].data_type == "s"
    replay = tmp_path / "replay.xlsx"
    assert _run_show(monkeypatch, service, evaluation_root, session, "--export-xlsx", replay) == 0
    capsys.readouterr()
    replay_sheet = load_workbook(replay, data_only=False).active
    assert list(replay_sheet.values) == list(sheet.values)


def test_cli_probe_rejects_shared_export_path_before_running(store, tmp_path, monkeypatch, capsys):
    service, session = store
    evaluation_root = tmp_path / "eval"
    target = tmp_path / "same"

    def must_not_load(*args, **kwargs):
        pytest.fail("invalid export paths must be rejected before the model is loaded")

    monkeypatch.setattr("src.workbench.learnability_probe._default_runtime", must_not_load)
    assert (
        _run_probe(
            monkeypatch,
            service,
            evaluation_root,
            session,
            "--export-csv",
            target,
            "--export-xlsx",
            target,
        )
        == 2
    )
    assert "导出路径不能相同" in capsys.readouterr().err
    assert not target.exists()


def test_cli_probe_empty_candidates_do_not_create_excel(store, tmp_path, monkeypatch, capsys):
    service, session = store
    evaluation_root = tmp_path / "eval"
    target = tmp_path / "none.xlsx"
    _mock_runtime(monkeypatch, "yes")
    assert _run_probe(monkeypatch, service, evaluation_root, session, "--export-xlsx", target) == 0
    assert "没有候选，未生成核对清单 Excel" in capsys.readouterr().err
    assert not target.exists()
    assert _run_show(monkeypatch, service, evaluation_root, session, "--export-xlsx", target) == 0
    assert "没有候选，未生成核对清单 Excel" in capsys.readouterr().err
    assert not target.exists()


def test_cli_probe_show_export_csv_without_candidates_writes_nothing(
    store, tmp_path, monkeypatch, capsys
):
    """存盘记录没有候选时,show --export-csv 不写文件,如实说明。"""
    service, session = store
    evaluation_root = tmp_path / "eval"
    csv_path = tmp_path / "show-candidates.csv"
    _mock_runtime(monkeypatch, "yes")  # 全部命中:存盘记录零候选
    assert _run_probe(monkeypatch, service, evaluation_root, session) == 0
    capsys.readouterr()

    assert _run_show(monkeypatch, service, evaluation_root, session, "--export-csv", csv_path) == 0
    _, err = capsys.readouterr()
    assert not csv_path.exists()
    assert "没有候选，未生成核对清单 CSV" in err


def test_cli_probe_listing_beyond_twenty_truncates_but_csv_stays_complete(
    store, tmp_path, monkeypatch, capsys
):
    """候选超过 20 条:CLI 逐行清单只列前 20 并如实说明,CSV 导出仍包含全部候选。"""
    import src.workbench.learnability_probe as probe_module

    service, session = store
    evaluation_root = tmp_path / "eval"
    csv_path = tmp_path / "all-candidates.csv"
    candidates = [
        {
            "row_id": f"r{index:06d}",
            "data_label": "质量",
            "base_zero_shot": "物流",
            "user_blind_answer": None,
            "evidence": "弱信号供参考",
        }
        for index in range(1, 26)
    ]

    def fake_probe(current, model_path, **kwargs):
        return {
            "kind": "learnability_probe",
            "dataset_version": current.dataset.version,
            "model_path": model_path,
            "zero_shot_accuracy": 0.0,
            "majority_baseline": 1.0,
            "difference": -1.0,
            "note": "证据说明。",
            "candidates_note": "候选不等于错误——模型可能错。",
            "label_error_candidates": candidates,
        }

    monkeypatch.setattr(probe_module, "probe_learnability", fake_probe)
    assert _run_probe(monkeypatch, service, evaluation_root, session, "--export-csv", csv_path) == 0
    _, err = capsys.readouterr()
    assert "前 20/25 条" in err and "其余 5 条" in err, "逐行清单截断时如实说明"
    assert "r000021" not in err and "r000025" not in err, "没列出的行不冒充已显示"
    text = csv_path.read_bytes().decode("utf-8-sig")
    assert "r000025" in text, "CSV 导出不受 CLI 清单截断影响,包含全部候选"
    assert len([line for line in text.splitlines() if line.strip()]) == 26


def _factory_truncated(answer):
    def make(model):
        class Runtime:
            def generate(self, prompt, protocol):
                return Generation(answer, truncated=True)

            def close(self):
                pass

        return Runtime()

    return make


def test_cli_probe_below_baseline_prints_triage_lines(store, monkeypatch, capsys, tmp_path):
    """低于瞎猜基线时 stderr 逐行输出方向分辨;回读渲染同一份行,重看不丢引导。"""
    service, session = store
    evaluation_root = tmp_path / "eval"
    # 全部行同一词表外输出:零样本 0%,必低于基线 → 词汇方向 + 对号处理
    _mock_runtime(monkeypatch, "绝不正确的答案")
    assert _run_probe(monkeypatch, service, evaluation_root, session) == 0
    _, err = capsys.readouterr()
    assert "不在这份开发集的标签里出现过" in err
    assert any(line.startswith("对号处理") for line in err.splitlines())
    # 候选表头同源带改标签门槛
    assert "人工核对后仍不认同才修正数据" in err

    # 回读同样先给方向分辨:重看结论不必重新加载模型,也不丢引导
    assert _run_show(monkeypatch, service, evaluation_root, session) == 0
    _, err = capsys.readouterr()
    assert "不在这份开发集的标签里出现过" in err
    assert any(line.startswith("对号处理") for line in err.splitlines())


def test_cli_probe_truncated_below_baseline_prints_retest_first(
    store, monkeypatch, capsys, tmp_path
):
    """全截断的低于基线:先提示加大 max_new_tokens 重测,不对没写完的输出定性。"""
    service, session = store
    evaluation_root = tmp_path / "eval"
    monkeypatch.setattr(
        "src.workbench.learnability_probe._default_runtime",
        _factory_truncated("截断的半句话"),
    )
    assert _run_probe(monkeypatch, service, evaluation_root, session) == 0
    _, err = capsys.readouterr()
    assert "条生成被截断" in err and "加大生成长度上限（max_new_tokens" in err
    assert "任务定义或标注口径" not in err
    assert "页面上叫" not in err, "命令行输出不该引用页面上的控件名(命令行里没有页面)"
