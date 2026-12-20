"""Workbench handoff preserves data identity and executes the existing SFT worker."""

import json
import os
import shutil
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("datasets")
pytest.importorskip("peft")

from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from src.tracking.runner import TrainingRunner
from src.workbench.intake_service import IntakeService
from src.workbench.training_runs import TrainingRunService, model_identity, write_json
from tests.unit.test_data_materialize import _full


@pytest.fixture
def environment(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[2]))
    model = tmp_path / "tiny-model"
    backend = Tokenizer(
        models.WordLevel(
            {"[UNK]": 0, "[PAD]": 1, "[BOS]": 2, "[EOS]": 3, "yes": 4}, unk_token="[UNK]"
        )
    )
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.post_processor = processors.TemplateProcessing(
        single="[BOS] $A [EOS]", special_tokens=[("[BOS]", 2), ("[EOS]", 3)]
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        bos_token="[BOS]",
        eos_token="[EOS]",
    )
    tokenizer.save_pretrained(model)
    GPT2LMHeadModel(
        GPT2Config(
            vocab_size=5,
            n_layer=1,
            n_head=1,
            n_embd=8,
            n_positions=64,
            bos_token_id=2,
            eos_token_id=3,
            pad_token_id=1,
        )
    ).save_pretrained(model)
    intake = IntakeService(tmp_path / "intake")
    session = _full(intake)
    session = intake.materialize_dataset(session.session_id, session.revision)
    session = _verify_labels(intake, session)
    project = tmp_path / "project"
    (project / "scripts").mkdir(parents=True)
    shutil.copy(
        Path(__file__).resolve().parents[2] / "scripts" / "workbench_train.py",
        project / "scripts/workbench_train.py",
    )
    service = TrainingRunService(
        tmp_path / "runs", project_root=project, python_executable=sys.executable
    )
    return intake, session, service, model


def _verify_labels(intake, session):
    """Simulate the business user reproducing sampled labels (blind check passes)."""
    targets = {row.row_id: row.target for row in session.full_data.preview.rows}
    pending = intake.start_label_verification(session.session_id, session.revision)
    answers = {item["row_id"]: targets[item["row_id"]] for item in pending["items"]}
    intake.submit_label_verification(session.session_id, pending["verification_id"], answers)
    return intake.load(session.session_id)


def _prepare(environment, **options):
    _, session, service, model = environment
    return service.prepare(
        session,
        model,
        max_length=32,
        training_options={
            "num_epochs": 1,
            "batch_size": 4,
            "gradient_accumulation_steps": 1,
            "gradient_checkpointing": False,
            "logging_steps": 1,
        },
        **options,
    )


def _wait(service, run_id):
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        record = service.get_status(run_id)
        if record["status"] in {"succeeded", "failed", "stopped"}:
            return record
        time.sleep(0.1)
    service.stop(run_id)
    pytest.fail("Local tiny-model worker did not finish within 60 seconds")


def test_prepare_uses_matching_model_tokenizer_and_confirmed_data(environment):
    _, session, service, model = environment
    record = _prepare(environment)
    assert record["status"] == "prepared"
    assert record["preflight"]["status"] == "passed"
    assert record["config"]["model"]["name"] == str(model)
    assert record["config"]["data"]["dataset_name"] == session.dataset.paths["train"]
    assert record["config"]["data"]["validation_split"] == 0
    assert record["config"]["data"]["dataset_loader"] == "alpaca"
    assert record["config"]["logging"]["use_wandb"] is False
    assert record["plan_trace"] == []
    assert service.list_runs(session.session_id)[0]["run_id"] == record["run_id"]
    assert service.list_runs("unrelated") == []
    # 方案确认传入的工具核查轨迹快照原样固化进运行记录（自包含证据包）。
    trace = [
        {"tool": "probe_dataset", "ok": True},
        {"tool": "x", "ok": False, "error": "e"},
    ]
    traced = _prepare(environment, plan_trace=trace)
    assert traced["plan_trace"] == trace
    on_disk = json.loads((service.root / traced["run_id"] / "run.json").read_text(encoding="utf-8"))
    assert on_disk["plan_trace"] == trace


def test_changed_session_or_model_cannot_start(environment):
    intake, session, service, model = environment
    record = _prepare(environment)
    changed = intake.answer(session.session_id, "修正数据目标")
    with pytest.raises(ValueError, match="数据版本已变化"):
        service.start(record["run_id"], changed)
    config_path = model / "tokenizer_config.json"
    config_path.write_text(config_path.read_text() + "\n")
    with pytest.raises(ValueError, match="文件发生变化"):
        service.start(record["run_id"], session)


def test_same_size_and_timestamp_weight_change_cannot_reuse_prepared_identity(environment):
    _, session, service, model = environment
    record = _prepare(environment)
    weights = next(model.glob("*.safetensors"))
    before = weights.stat()
    content = bytearray(weights.read_bytes())
    content[-1] ^= 1
    weights.write_bytes(content)
    os.utime(weights, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(ValueError, match="文件发生变化"):
        service.start(record["run_id"], session)


@pytest.mark.parametrize(
    "filename", ["chat_template.jinja", "additional_chat_templates/tool_use.jinja"]
)
def test_chat_template_changes_cannot_reuse_prepared_training_identity(environment, filename):
    """Templates saved by the real tokenizer participate in training and evaluation identities."""
    from src.workbench.business_evaluation import _model_identity

    _, session, service, model = environment
    tokenizer = PreTrainedTokenizerFast.from_pretrained(model, local_files_only=True)
    tokenizer.chat_template = {
        "default": "{{ messages[0]['content'] }}",
        "tool_use": "{{ messages[0]['content'] }} tools",
    }
    tokenizer.save_pretrained(model)
    loaded = PreTrainedTokenizerFast.from_pretrained(model, local_files_only=True)
    assert loaded.chat_template == tokenizer.chat_template
    before = model_identity(model)
    evaluated = _model_identity(model)
    for name, digest in before["config_and_tokenizer_hashes"].items():
        assert evaluated["files"][name] == digest
    assert {"chat_template.jinja", "additional_chat_templates/tool_use.jinja"} <= set(
        before["config_and_tokenizer_hashes"]
    )
    record = _prepare(environment)
    template = model / filename
    stat = template.stat()
    template.write_text(template.read_text().replace("content", "invalid"))
    os.utime(template, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert template.stat().st_size == stat.st_size
    assert model_identity(model) != before
    assert _model_identity(model) != evaluated
    with pytest.raises(ValueError, match="文件发生变化"):
        service.start(record["run_id"], session)


@pytest.mark.parametrize(
    "filename", ["vocab.tiktoken", "vocab.bpe", "chat_templates/tool_use.jinja"]
)
def test_training_and_evaluation_hash_additional_tokenizer_vocabularies(tmp_path, filename):
    from src.workbench.business_evaluation import _model_identity

    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_bytes(b"weight fixture")
    vocabulary = tmp_path / filename
    vocabulary.parent.mkdir(parents=True, exist_ok=True)
    vocabulary.write_text("original tokenizer vocabulary")
    trained = model_identity(tmp_path)
    evaluated = _model_identity(tmp_path)
    assert trained["config_and_tokenizer_hashes"][filename] == evaluated["files"][filename]
    vocabulary.write_text("changed tokenizer vocabulary")
    assert model_identity(tmp_path) != trained
    assert _model_identity(tmp_path) != evaluated


def test_missing_local_weights_and_invalid_parameters_are_reviewable_blockers(environment):
    _, session, service, model = environment
    record = service.prepare(
        session,
        model / "missing",
        max_length=32,
        plan_trace=[{"tool": "model_facts", "ok": False, "error": "missing weights"}],
    )
    assert record["status"] == "blocked"
    assert record["issues"][-1]["severity"] == "blocking"
    # 预检/校验失败的异常分支同样带着轨迹键落盘。
    on_disk = json.loads((service.root / record["run_id"] / "run.json").read_text(encoding="utf-8"))
    assert on_disk["plan_trace"] == [
        {"tool": "model_facts", "ok": False, "error": "missing weights"}
    ]
    record = service.prepare(session, model, training_options={"output_dir": "/tmp/other"})
    assert record["status"] == "blocked"
    assert record["plan_trace"] == []


def test_runner_uses_explicit_python_and_excludes_arbitrary_agent_secrets(environment, monkeypatch):
    _, session, service, _ = environment
    monkeypatch.setenv("TUNESMITH_AGENT_API_KEY", "not-for-training")
    monkeypatch.setenv("MY_CUSTOM_CREDENTIAL", "private-token")
    record = _prepare(environment)
    service.python_executable = "/tmp/selected-python"
    process = MagicMock()
    process.pid = 12345
    process.poll.return_value = None
    with patch("src.tracking.runner.subprocess.Popen", return_value=process) as spawn:
        started = service.start(record["run_id"], session)
    assert started["status"] == "running"
    args, kwargs = spawn.call_args
    assert args[0][0] == "/tmp/selected-python"
    assert "TUNESMITH_AGENT_API_KEY" not in kwargs["env"]
    assert "MY_CUSTOM_CREDENTIAL" not in kwargs["env"]
    with pytest.raises(ValueError, match="未启动"):
        service.start(record["run_id"], session)
    for path in (service.root / record["run_id"]).glob("*.json"):
        assert "private-token" not in path.read_text()


def test_warning_confirmation_is_specific_to_actual_tokenizer(environment, monkeypatch):
    _, session, service, model = environment
    tokenizer = PreTrainedTokenizerFast.from_pretrained(model, local_files_only=True)
    # pad==eos is verified safe (test_sft_eos_contract); the tokenizer-specific
    # warning used here is a declared context length below max_length, which only
    # the actual tokenizer file on disk can report.
    tokenizer.model_max_length = 16
    tokenizer.save_pretrained(model)
    record = _prepare(environment)
    assert record["status"] == "prepared"
    assert record["preflight"]["status"] == "warnings"
    with pytest.raises(ValueError, match="警告"):
        service.start(record["run_id"], session)


def test_eos_only_truncation_cannot_be_acknowledged_into_training(environment):
    from src.workbench.training_preflight import preflight_dataset

    _, session, service, model = environment
    tokenizer = PreTrainedTokenizerFast.from_pretrained(model, local_files_only=True)
    complete = preflight_dataset(session, tokenizer, 32)
    length = max(row["full_tokens"] for row in complete["rows"]) - 1
    record = service.prepare(session, model, max_length=length)
    assert record["status"] == "blocked"
    assert all(not row["answer_was_truncated"] for row in record["preflight"]["rows"])
    assert any(issue["code"] == "terminal_eos_lost" for issue in record["issues"])
    with patch.object(service.runner, "launch_training") as launch, pytest.raises(ValueError):
        service.start(record["run_id"], session, acknowledge_warnings=True)
    launch.assert_not_called()
    assert not (service.root / record["run_id"] / "started").exists()


def test_start_rechecks_legacy_prepared_run_with_missing_eos(environment):
    from copy import deepcopy

    from src.workbench.training_preflight import preflight_dataset

    _, session, service, model = environment
    tokenizer = PreTrainedTokenizerFast.from_pretrained(model, local_files_only=True)
    complete = preflight_dataset(session, tokenizer, 32)
    length = max(row["full_tokens"] for row in complete["rows"]) - 1
    legacy = deepcopy(preflight_dataset(session, tokenizer, length))
    legacy["issues"] = [issue for issue in legacy["issues"] if issue["code"] != "terminal_eos_lost"]
    legacy["status"] = "warnings"
    # Previously this exact config could be prepared and acknowledged. Recheck
    # its real token consumption at start, before creating a launch marker.
    with patch("src.workbench.training_runs.preflight_dataset", return_value=legacy):
        record = service.prepare(session, model, max_length=length)
    assert record["status"] == "prepared"
    with (
        patch.object(service.runner, "launch_training") as launch,
        pytest.raises(ValueError, match="启动前数据校验未通过"),
    ):
        service.start(record["run_id"], session, acknowledge_warnings=True)
    launch.assert_not_called()
    assert not (service.root / record["run_id"] / "started").exists()


def test_real_tiny_sft_worker_writes_traceable_adapter_and_survives_ui_reload(environment):
    _, session, service, _ = environment
    record = _prepare(environment)
    service.start(record["run_id"], session)
    result = _wait(service, record["run_id"])
    assert result["status"] == "succeeded", service.read_logs(record["run_id"], tail=100)
    assert Path(result["artifacts"]["adapter_weights"]).is_file()
    assert result["metrics"]["train_loss"] >= 0
    # 逐条 loss 序列随产物落盘(环节⑤曲线与趋势人话的数据来源):flat metrics
    # 压平后只剩每个键的末值,曲线必须由单独成文件的序列重建。
    history = json.loads(Path(result["artifacts"]["loss_history"]).read_text())
    assert history and {"step", "loss"} <= set(history[0])
    manifest = json.loads(Path(result["artifacts"]["manifest"]).read_text())
    assert manifest["dataset_version"] == session.dataset.version
    assert "sha256" in manifest["model_identity"]["weights"][0]
    assert manifest["mlflow_run_id"] == result["mlflow_run_id"]
    assert result["mlflow_status"] in {"recorded", "unavailable", "not_started", "lookup_failed"}
    reloaded = TrainingRunService(service.root, service.project_root)
    assert reloaded.get_status(record["run_id"])["status"] == "succeeded"
    assert "Training Complete" in reloaded.read_logs(record["run_id"], tail=100)
    Path(result["artifacts"]["adapter_weights"]).write_bytes(b"modified")
    assert reloaded.get_status(record["run_id"])["failure"]["type"] == "ArtifactMismatch"


def test_real_mlflow_run_can_be_reopened_with_dataset_and_config_tags(environment):
    pytest.importorskip("mlflow")
    from mlflow.tracking import MlflowClient

    _, session, service, _ = environment
    record = _prepare(environment)
    service.start(record["run_id"], session)
    result = _wait(service, record["run_id"])
    assert result["status"] == "succeeded", service.read_logs(record["run_id"], tail=100)
    assert result["mlflow_status"] == "recorded"
    assert result["mlflow_tracking_uri"].startswith("sqlite:///")
    assert result["mlflow_run_id"]
    assert result["mlflow_run_id"] != record["run_id"]
    client = MlflowClient(tracking_uri=result["mlflow_tracking_uri"])
    run = client.get_run(result["mlflow_run_id"])
    assert run.data.tags["workbench.run_id"] == record["run_id"]
    assert run.data.tags["workbench.dataset_version"] == session.dataset.version
    assert run.data.tags["workbench.config_digest"] == record["config_digest"]
    assert run.data.params["data.dataset_name"] == session.dataset.paths["train"]
    assert run.info.status == "FINISHED"
    assert any("loss" in name for name in run.data.metrics)
    manifest = json.loads(Path(result["artifacts"]["manifest"]).read_text())
    assert manifest["mlflow_run_id"] == run.info.run_id
    reread = TrainingRunService(service.root, service.project_root).get_status(record["run_id"])
    assert reread["mlflow_run_id"] == run.info.run_id


def test_failed_worker_retains_failure_and_logs(environment):
    _, session, service, _ = environment
    record = _prepare(environment, lora_options={"target_modules": ["nonexistent_module"]})
    service.start(record["run_id"], session)
    result = _wait(service, record["run_id"])
    assert result["status"] == "failed"
    assert result["failure"]["stage"] == "training"
    assert result["artifacts"] == {}
    assert "nonexistent_module" in service.read_logs(record["run_id"], tail=100)


def test_stop_real_worker_before_training_does_not_claim_completion(environment):
    _, session, service, _ = environment
    record = _prepare(environment)
    service.start(record["run_id"], session)
    service.stop(record["run_id"])
    result = _wait(service, record["run_id"])
    assert result["status"] == "stopped"
    assert result["artifacts"] == {}


def test_running_receipt_is_not_success_when_process_has_exited(environment):
    _, session, service, _ = environment
    record = _prepare(environment)
    directory = service.root / record["run_id"]
    record["status"] = "running"
    write_json(directory / "run.json", record)
    write_json(directory / "result.json", {"run_id": record["run_id"], "status": "running"})
    with patch.object(TrainingRunner, "get_status", return_value="failed"):
        result = service.get_status(record["run_id"])
    assert result["status"] == "failed"
    assert result["failure"]["type"] == "MissingResult"


def test_separate_runner_instances_do_not_overwrite_each_others_runs(tmp_path):
    first = TrainingRunner(str(tmp_path))
    second = TrainingRunner(str(tmp_path))
    process = MagicMock()
    process.pid = 123
    process.poll.return_value = None
    with patch("src.tracking.runner.subprocess.Popen", return_value=process):
        first.launch_training("sft", {}, "one")
        second.launch_training("sft", {}, "two")
    first._record_exit("one", 0)
    latest = TrainingRunner(str(tmp_path))
    assert set(latest.list_all_runs()) == {"one", "two"}
    assert latest.get_run_info("one")["returncode"] == 0
    second.delete_run("two")
    latest = TrainingRunner(str(tmp_path))
    assert latest.list_all_runs() == ["one"]
    assert latest.get_run_info("one")["returncode"] == 0


def test_service_refreshes_metadata_when_another_process_registers_run(environment):
    _, _, service, _ = environment
    existing = service.runner
    external = TrainingRunner(str(service.project_root))
    process = MagicMock()
    process.pid = 123
    process.poll.return_value = None
    with patch("src.tracking.runner.subprocess.Popen", return_value=process):
        external.launch_training("sft", {}, "external-run")
    assert service.runner is existing
    assert service.runner.get_run_info("external-run")["pid"] == 123


def test_mlflow_reference_records_exact_run_id_without_claiming_missing_runs(monkeypatch):
    for variable in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.setenv(variable, "1")
    from scripts.workbench_train import mlflow_reference

    client = MagicMock()
    client.get_experiment_by_name.return_value = SimpleNamespace(experiment_id="exp")
    client.search_runs.return_value = [
        SimpleNamespace(info=SimpleNamespace(run_id="actual-mlflow-id"))
    ]
    module = ModuleType("mlflow.tracking")
    module.MlflowClient = MagicMock(return_value=client)
    monkeypatch.setitem(sys.modules, "mlflow.tracking", module)
    config = {
        "logging": {
            "mlflow_tracking_uri": "/tmp/local-tracking",
            "mlflow_experiment_name": "workbench-sft",
        }
    }
    record = {"run_id": "wb-123", "dataset_version": "data-version", "config_digest": "digest"}
    reference = mlflow_reference(config, record)
    assert reference["mlflow_run_id"] == "actual-mlflow-id"
    assert reference["mlflow_tracking_uri"] == "/tmp/local-tracking"
    assert reference["mlflow_status"] == "recorded"
    client.set_tag.assert_any_call("actual-mlflow-id", "workbench.dataset_version", "data-version")
    client.search_runs.return_value = []
    reference = mlflow_reference(config, record)
    assert reference["mlflow_run_id"] is None
    assert reference["mlflow_status"] == "not_started"


def test_undeclared_context_length_is_named_as_a_warning_not_a_limit(environment):
    """A base whose metadata states no context length passes prepare with an explicit caveat."""
    import json

    _, session, service, model = environment
    config_path = model / "config.json"
    config = json.loads(config_path.read_text())
    capacity_keys = [key for key in ("max_position_embeddings", "n_positions") if key in config]
    assert capacity_keys, (
        "the fixture model must declare its length for this rewrite to mean anything"
    )
    for key in capacity_keys:
        del config[key]
    config_path.write_text(json.dumps(config))
    record = _prepare(environment)
    assert record["status"] == "prepared", record["issues"]
    assert record["context_capacity"]["capacity"] is None
    assert record["context_capacity"]["note"]
    [warning] = [item for item in record["issues"] if item["code"] == "context_capacity_unknown"]
    assert warning["severity"] == "warning"
    with patch.object(service.runner, "launch_training") as launch:
        with pytest.raises(ValueError, match="预检存在需核对的警告"):
            service.start(record["run_id"], session)
        launch.assert_not_called()
        service.start(record["run_id"], session, acknowledge_warnings=True)
        launch.assert_called_once()
    service.stop(record["run_id"])
