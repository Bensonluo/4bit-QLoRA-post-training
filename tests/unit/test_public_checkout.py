"""Public checkout works without private documentation or archived evidence."""

from copy import deepcopy
from pathlib import Path

import pytest

from deploy.seed_display import seed
from src.workbench.intake_service import IntakeService
from ui.showcase import available_history_catalog, example_tasks_tolerant

ROOT = Path(__file__).resolve().parents[2]


def test_empty_archive_reports_absence_without_fabricating_results(tmp_path):
    entries, unavailable = available_history_catalog(tmp_path)
    assert entries == []
    assert len(unavailable) == 3
    assert not list(tmp_path.iterdir())


def test_examples_are_available_without_historical_records():
    entries, errors = example_tasks_tolerant(ROOT)
    assert len(entries) == 3
    assert errors == []


def test_display_seed_requires_display_mode(tmp_path, monkeypatch):
    monkeypatch.delenv("TUNESMITH_DISPLAY_ONLY", raising=False)
    with pytest.raises(RuntimeError, match="display environment"):
        seed(tmp_path)
    assert not list(tmp_path.iterdir())


def test_display_seed_creates_fictional_task_without_docs(tmp_path, monkeypatch):
    import shutil

    source = ROOT / "data/custom/examples/aftercare_tickets_sample.csv"
    target = tmp_path / "data/custom/examples/aftercare_tickets_sample.csv"
    target.parent.mkdir(parents=True)
    shutil.copyfile(source, target)
    monkeypatch.setenv("TUNESMITH_DISPLAY_ONLY", "1")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'outputs/display/mlflow.db'}")
    seed(tmp_path)
    seed(tmp_path)
    sessions = IntakeService(tmp_path / "outputs/workbench/intake").list_sessions()
    assert len(sessions) == 1
    assert "售后" in sessions[0].goal
    assert not (tmp_path / "docs").exists()
    from ui.public_display_tracking import fetch_runs

    assert fetch_runs(tmp_path / "outputs/display/mlflow.db").empty


def synthetic_report():
    """Minimal invented report for exercising validation without historical records."""
    from ui.showcase import _digest

    rows = []
    for index in range(8):
        prompt, answer = f"Example question {index}", f"label-{index % 2}"
        rows.append(
            {
                "index": index,
                "prompt": prompt,
                "expected": answer,
                "source": {"case": index},
                "status": "scored",
                "output": answer,
                "correct": True,
                "truncated": False,
                "generated_tokens": 1,
                "token_proof": {
                    "prompt_token_ids": [index + 10],
                    "generated_token_ids": [2],
                    "eos_token_ids": [2],
                    "prompt_digest": _digest(prompt),
                    "output_digest": _digest(answer),
                    "finish_reason": "eos",
                },
            }
        )
    return {
        "status": "completed",
        "dataset": {"purpose": "development_only", "split": "validation", "row_count": 8},
        "protocol": {
            "scorer": "classification_exact",
            "generation": "greedy_token_contract_v2",
            "max_new_tokens": 16,
            "strip_whitespace": True,
            "prompt_digest": _digest([row["prompt"] for row in rows]),
            "answers_digest": _digest([row["expected"] for row in rows]),
        },
        "models": [
            {
                "label": f"example-model-{i}",
                "rows": deepcopy(rows),
                "metrics": {
                    "total": 8,
                    "scored": 8,
                    "generated": 8,
                    "exact_match": 1.0,
                    "scorable_coverage": 1.0,
                    "generation_coverage": 1.0,
                },
            }
            for i in range(4)
        ],
    }


def test_validation_accepts_an_independent_synthetic_report():
    from ui.showcase import _verify_report

    _verify_report(synthetic_report())


@pytest.mark.parametrize("change", ["score", "summary", "proof"])
def test_validation_rejects_conflicting_synthetic_evidence(change):
    from ui.showcase import _verify_report

    report = synthetic_report()
    if change == "score":
        report["models"][0]["rows"][0]["correct"] = False
    elif change == "summary":
        report["models"][0]["metrics"]["total"] = 7
    else:
        report["models"][0]["rows"][0]["token_proof"]["finish_reason"] = "length"
    with pytest.raises(ValueError):
        _verify_report(report)


def test_archive_card_shows_synthetic_failures_and_denominator():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    def render():
        from ui.components.archive_cards import render_archive_cards

        render_archive_cards(
            [
                {
                    "id": "example",
                    "date": "2026-01-01",
                    "title": "Fictional example",
                    "kind": "workbench_handoff",
                    "counts": {"development_groups": 2, "development_rows": 8},
                    "results": [
                        {"label": "example", "correct": 6, "total": 8, "truncated": 1, "failed": 1}
                    ],
                }
            ]
        )

    page = AppTest.from_function(render).run()
    assert not page.exception
    progress = page.get("progress")[0].proto.text
    assert "6 / 8" in progress and "截断 1 题" in progress and "处理失败 1 题" in progress


def test_docker_context_excludes_docs_at_root_and_nested_levels():
    rules = (ROOT / ".dockerignore").read_text().splitlines()
    assert "docs" in rules
    assert "**/docs" in rules


def render_history_summary_for_test(root):
    from pathlib import Path

    from ui.components.showcase import render_history_summary

    render_history_summary(Path(root))


def test_missing_archive_is_a_normal_empty_state(tmp_path):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    page = AppTest.from_function(render_history_summary_for_test, args=(str(tmp_path),)).run()
    assert not page.exception and not page.warning
    assert any("当前没有可展示的公开历史记录" in item.value for item in page.caption)


def test_corrupt_archive_still_reports_an_error(tmp_path):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    from ui.showcase import R149_SOURCE

    directory = tmp_path / "docs/validation"
    directory.mkdir(parents=True)
    (directory / R149_SOURCE).write_text("{}")
    page = AppTest.from_function(render_history_summary_for_test, args=(str(tmp_path),)).run()
    assert not page.exception
    assert any("核验失败" in item.value for item in page.warning)


def test_readme_uses_existing_public_assets_and_no_docs_links():
    import re

    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "docs/" not in text
    assert 'src="assets/dashboard.jpg"' in text
    targets = re.findall(r"\[[^\]]+\]\(([^)]+)\)", text)
    targets += re.findall(r'<img\s+src="([^"]+)"', text)
    for target in targets:
        if not target.startswith(("http://", "https://", "mailto:", "#")):
            assert (ROOT / target.split("#", 1)[0]).exists(), target


def test_readme_explains_running_and_configuring_the_workbench():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert 'pip install -e ".[ui]"' in text
    assert "python scripts/launch_dashboard.py" in text
    assert "分析模型设置" in text
    assert "without an API key" in text and "fictional" in text
    assert "https://mirrors.cloud.tencent.com/pypi/simple/" in text
    assert "mirrors.aliyun.com" not in text
