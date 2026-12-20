"""Separate development comparison and single-model final acceptance evaluation."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Protocol
from uuid import uuid4

from src.utils.model_files import config_and_tokenizer_files
from src.workbench.intake_models import IntakeSession
from src.workbench.materialize import dataset_is_current
from src.workbench.sources import canonical, content_digest


@dataclass(frozen=True)
class EvaluationModel:
    label: str
    base_model: str
    adapter_path: str | None = None
    revision: str | None = None
    gguf_path: str | None = None
    gguf_runtime_path: str | None = None


@dataclass(frozen=True)
class EvaluationProtocol:
    scorer: Literal["classification_exact", "json_fields_exact", "open_review", "custom_rules"]
    fields: tuple[str, ...] = ()
    max_new_tokens: int = 256
    strip_whitespace: bool = True
    custom_scoring: dict[str, Any] | None = None

    def validate(self) -> None:
        if self.scorer not in {
            "classification_exact",
            "json_fields_exact",
            "open_review",
            "custom_rules",
        }:
            raise ValueError("当前评分规则不受支持；自定义业务评分需先实现并验证。")
        if type(self.max_new_tokens) is not int or self.max_new_tokens < 1:
            raise ValueError("max_new_tokens 必须为正整数。")
        if type(self.strip_whitespace) is not bool:
            raise ValueError("空白处理规则必须明确为布尔值。")
        if self.scorer == "json_fields_exact" and (
            not self.fields or len(set(self.fields)) != len(self.fields)
        ):
            raise ValueError("结构化评分必须声明不重复的业务字段。")
        if self.scorer != "json_fields_exact" and self.fields:
            raise ValueError("仅结构化评分可以指定字段。")
        if (self.scorer == "custom_rules") != (
            isinstance(self.custom_scoring, dict) and bool(self.custom_scoring)
        ):
            raise ValueError("自定义评分必须绑定已确认规则，其他评分方式不能携带自定义规则。")
        if self.scorer != "custom_rules" and self.custom_scoring is not None:
            raise ValueError("非自定义评分不能携带自定义规则。")


@dataclass(frozen=True)
class Generation:
    text: str
    truncated: bool = False
    generated_tokens: int | None = None
    token_proof: dict[str, Any] | None = None


TOKEN_GENERATION = "greedy_token_contract_v2"
TOKEN_CONTRACT = {
    "input_tokenization": "hf_default_special_tokens_native_exact_v1",
    "decoding": "hf_skip_special_tokens_v1",
    "stopping": "tokenizer_eos_or_max_new_tokens_v1",
}


def generation_token_proof(
    prompt: str,
    text: str,
    prompt_ids: list[int],
    generated_ids: list[int],
    eos: int | list[int] | None,
) -> dict[str, Any]:
    """Record actual generation IDs, independently of the business scorer."""
    stops = eos if isinstance(eos, list) else [] if eos is None else [eos]
    return {
        "prompt_digest": content_digest(prompt),
        "output_digest": content_digest(text),
        "prompt_token_ids": list(prompt_ids),
        "generated_token_ids": list(generated_ids),
        "eos_token_ids": sorted(stops),
        "finish_reason": "eos" if generated_ids and generated_ids[-1] in stops else "length",
    }


def verify_generation_token_proof(row: dict, protocol: dict) -> None:
    proof = row.get("token_proof")
    if row.get("output") is None:
        if proof is not None:
            raise ValueError("失败且没有输出的生成不能携带成功 token 证据。")
        return
    if not isinstance(proof, dict):
        raise ValueError("同题生成缺少完整 token 证据。")
    inputs: Any = proof.get("prompt_token_ids")
    generated: Any = proof.get("generated_token_ids")
    stops: Any = proof.get("eos_token_ids")
    maximum = protocol.get("max_new_tokens")
    if (
        any(
            not isinstance(ids, list) or any(type(token) is not int or token < 0 for token in ids)
            for ids in (inputs, generated, stops)
        )
        or not inputs
        or not generated
        or len(stops) != len(set(stops))
        or type(maximum) is not int
        or not 0 < len(generated) <= maximum
        or row.get("generated_tokens") != len(generated)
        or proof.get("prompt_digest") != content_digest(row.get("prompt"))
        or proof.get("output_digest") != content_digest(row.get("output"))
    ):
        raise ValueError("生成 token 证据与实际提示、输出或长度不一致。")
    ended = generated[-1] in stops
    if (
        any(token in stops for token in generated[:-1])
        or proof.get("finish_reason") != ("eos" if ended else "length")
        or row.get("truncated") is not (not ended)
        or (not ended and len(generated) != maximum)
    ):
        raise ValueError("生成 token 的 EOS、停止或截断证据不一致。")


def default_evaluation_protocol(session: IntakeSession) -> EvaluationProtocol | None:
    """Select the built-in judging rule for the confirmed answer format."""
    recipe = session.analysis.recipe if session.analysis is not None else None
    if recipe is None:
        return None
    if recipe.output_format == "json":
        return EvaluationProtocol(
            "json_fields_exact", fields=tuple(target.label for target in recipe.targets)
        )
    if len(recipe.targets) == 1:
        target = recipe.targets[0]
        if target.value_kind == "categorical":
            return EvaluationProtocol("classification_exact")
        if target.value_kind == "unspecified":
            from src.workbench.baseline_analysis import infer_task_archetype

            archetype = infer_task_archetype(
                session, target.column, [field.column for field in recipe.inputs]
            )
            if archetype["archetype"] == "extraction":
                return EvaluationProtocol("classification_exact")
    return EvaluationProtocol("open_review")


def protocol_settings(protocol: EvaluationProtocol) -> dict:
    """Preserve existing built-in protocol identities when no custom rule is attached."""
    value = asdict(protocol)
    if value["custom_scoring"] is None:
        value.pop("custom_scoring")
    return value


class EvaluationRuntime(Protocol):
    def generate(self, prompt: str, protocol: EvaluationProtocol) -> Generation: ...
    def close(self) -> None: ...


@dataclass
class EvaluationReport:
    evaluation_id: str
    created_at: str
    dataset: dict[str, Any]
    protocol: dict[str, Any]
    comparison_key: str
    status: str = "running"
    models: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def assert_comparable(left: EvaluationReport, right: EvaluationReport) -> None:
    if any(report.dataset.get("purpose") != "development_only" for report in (left, right)):
        raise ValueError("最终验收报告不能用于开发对照、模型筛选或调参。")
    if any(
        report.status not in {"completed", "completed_with_failures"} for report in (left, right)
    ):
        raise ValueError("评测尚未完整执行，不能作为已完成对照比较。")
    if any(
        report.comparison_key != comparison_key(report.dataset, report.protocol)
        for report in (left, right)
    ):
        raise ValueError("评测报告的比较身份与实际数据/协议不一致。")
    if left.comparison_key != right.comparison_key:
        raise ValueError("开发评测套件、提示、答案或评分/生成协议不同，不能直接比较这些结果。")
    for report in (left, right):
        verify_evaluation_report(report)
        if not report.models:
            raise ValueError("评测报告没有实际模型结果，不能作为同题对照依据。")
    # Legacy reports may predate answers_digest; matching protocol identities
    # still cannot make different observed answers into a same-question test.
    if _report_questions(left.models[0]) != _report_questions(right.models[0]):
        raise ValueError("实际评测提示或标准答案不同，不能作为同题对照。")
    if left.protocol.get("generation") == TOKEN_GENERATION:
        observed: dict[int, tuple[list, list]] = {}
        for report in (left, right):
            for model in report.models:
                for row in model["rows"]:
                    if row.get("token_proof"):
                        proof = row["token_proof"]
                        inputs = (proof["prompt_token_ids"], proof["eos_token_ids"])
                        if row["index"] in observed and observed[row["index"]] != inputs:
                            raise ValueError("报告间实际输入 token 或 EOS 规则不同。")
                        observed[row["index"]] = inputs


def comparison_key(dataset: dict[str, Any], protocol: dict[str, Any]) -> str:
    """Fixed-suite scoring identity excludes mutable training-data provenance."""
    suite = dataset.get("evaluation_suite")
    if suite is not None and not isinstance(suite, dict):
        raise ValueError("固定评测套件记录格式无效。")
    if suite:
        if not all(suite.get(key) for key in ("suite_id", "cases_digest")):
            raise ValueError("固定评测套件缺少内容身份。")
        if not protocol.get("evaluation_key") or not protocol.get("answers_digest"):
            raise ValueError("固定评测套件缺少开发集与标准答案指纹。")
        return content_digest(
            {
                "evaluation_suite": suite,
                "split": dataset["split"],
                "purpose": dataset["purpose"],
                "row_count": dataset["row_count"],
                "protocol": protocol,
            }
        )
    return content_digest({"dataset": dataset, "protocol": protocol})


def _model_directory(reference: str, revision: str | None = None) -> Path:
    path = Path(reference).expanduser()
    if path.is_dir():
        return path.resolve()
    from huggingface_hub import snapshot_download

    try:
        return Path(
            snapshot_download(reference, revision=revision, local_files_only=True)
        ).resolve()
    except Exception as exc:
        raise ValueError(
            f"找不到本地模型或已缓存快照：{reference}；评测不会自动下载模型。"
        ) from exc


def _model_identity(directory: Path) -> dict[str, Any]:
    files = {}
    candidates = set(config_and_tokenizer_files(directory))
    candidates.update(
        path
        for path in directory.iterdir()
        if path.is_file()
        and (
            path.suffix == ".safetensors"
            or path.name.startswith(("pytorch_model", "adapter_model"))
            and path.suffix == ".bin"
        )
    )
    for path in sorted(candidates):
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        files[path.relative_to(directory).as_posix()] = digest.hexdigest()
    if not files or not any(name.endswith((".safetensors", ".bin")) for name in files):
        raise ValueError(f"模型目录没有可识别的权重文件：{directory}")
    return {"directory": str(directory), "files": files, "content_digest": content_digest(files)}


class LocalEvaluationRuntime:
    """Reuse the platform-aware loader; no background generation thread survives close."""

    def __init__(self, model: EvaluationModel, *, enforce_token_contract: bool = False):
        self.model: Any = None
        self.tokenizer: Any = None
        try:
            from config.base import ModelConfig
            from src.models.loader import load_model_and_tokenizer

            self.model, self.tokenizer = load_model_and_tokenizer(
                ModelConfig(
                    name=model.base_model,
                    quantization_bits=None,
                    trust_remote_code=False,
                    use_flash_attention=False,
                )
            )
            if model.adapter_path:
                from peft import PeftModel

                self.model = PeftModel.from_pretrained(self.model, model.adapter_path)
            if enforce_token_contract:
                from transformers import GenerationConfig

                # Transformers fills None fields from model.generation_config.
                # Use global defaults on our private model, so repo-specific
                # suppressions, forced tokens or penalties cannot change argmax.
                self.model.generation_config = GenerationConfig()
            self.model.eval()
        except Exception:
            self.close()
            raise

    def generate(self, prompt: str, protocol: EvaluationProtocol) -> Generation:
        import torch
        from transformers import GenerationConfig

        encoded = self.tokenizer(prompt, return_tensors="pt", truncation=False)
        input_length = encoded["input_ids"].shape[-1]
        context = getattr(self.model.config, "max_position_embeddings", None)
        if isinstance(context, int) and input_length + protocol.max_new_tokens > context:
            raise ValueError("样本与生成长度超过模型上下文；没有静默截断业务输入。")
        encoded = {key: value.to(self.model.device) for key, value in encoded.items()}
        eos = self.tokenizer.eos_token_id
        config = GenerationConfig(
            max_new_tokens=protocol.max_new_tokens,
            do_sample=False,
            num_beams=1,
            eos_token_id=eos,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        with torch.inference_mode():
            result = self.model.generate(**encoded, generation_config=config)
        tokens = result[0, input_length:]
        ended = bool(
            len(tokens)
            and eos is not None
            and int(tokens[-1]) in (eos if isinstance(eos, list) else [eos])
        )
        text = self.tokenizer.decode(tokens, skip_special_tokens=True)
        return Generation(
            text=text,
            truncated=len(tokens) >= protocol.max_new_tokens and not ended,
            generated_tokens=len(tokens),
            token_proof=generation_token_proof(
                prompt,
                text,
                encoded["input_ids"][0].tolist(),
                tokens.tolist(),
                eos,
            ),
        )

    def close(self) -> None:
        self.model = None
        self.tokenizer = None
        gc.collect()
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()


def _strict_object(text: str) -> dict[str, Any]:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("JSON 答案含重复字段。")
            result[key] = value
        return result

    value = json.loads(text, object_pairs_hook=unique)
    canonical(value)  # Reject NaN/Infinity and preserve typed equality.
    if not isinstance(value, dict):
        raise ValueError("答案必须是 JSON 对象。")
    return value


def _score(
    output: str, expected: str, protocol: EvaluationProtocol
) -> tuple[bool | None, dict[str, bool]]:
    if protocol.scorer == "open_review":
        return None, {}
    if protocol.scorer == "custom_rules":
        raise ValueError("自定义规则必须通过隔离批量评分执行，不能在宿主逐行执行。")
    if protocol.scorer == "classification_exact":
        return (
            output.strip() == expected.strip() if protocol.strip_whitespace else output == expected
        ), {}
    actual, target = _strict_object(output), _strict_object(expected)
    fields = {
        name: name in actual and canonical(actual[name]) == canonical(target[name])
        for name in protocol.fields
    }
    return all(fields.values()), fields


def confirmed_scoring_identity(protocol: EvaluationProtocol, session: IntakeSession):
    """Load the confirmed rule as data; executable code runs only inside the sandbox."""
    if protocol.scorer != "custom_rules":
        return None, {}
    from src.workbench.business_scoring import load_confirmed

    recipe = load_confirmed(protocol.custom_scoring, session)
    payload = recipe.model_dump()
    return recipe, {
        "custom_scoring_recipe": payload,
        "custom_scoring_digest": content_digest(payload),
    }


def custom_score_observations(recipe, rows, records):
    from src.workbench.business_scoring import score_outputs

    inputs = [
        {
            "__row_id": str(row["index"]),
            "input": records[row["index"]]["input"],
            "expected": row["expected"],
            "output": row["output"],
        }
        for row in rows
        if row["status"] in {"scored", "awaiting_custom_score"} and not row["truncated"]
    ]
    if not inputs:
        return {}
    outputs = score_outputs(recipe, inputs)
    if not isinstance(outputs, list) or len(outputs) != len(inputs):
        raise ValueError("自定义评分没有返回全部原始记录。")
    scored = {}
    for source, output in zip(inputs, outputs):
        if any(output.get(key) != value for key, value in source.items()):
            raise ValueError("自定义评分修改了原始记录或顺序。")
        score, reason = output.get("score"), output.get("reason")
        if (
            type(score) not in (int, float)
            or not math.isfinite(score)
            or not 0 <= score <= 1
            or not isinstance(reason, str)
            or not reason.strip()
        ):
            raise ValueError("自定义评分必须返回 0 到 1 的有限分数及明确理由。")
        scored[int(source["__row_id"])] = {"score": score, "reason": reason}
    return scored


def evaluation_metrics(rows: Any, protocol: Any, total: Any) -> dict[str, Any]:
    """Derive aggregates from complete, structurally valid observations only."""
    error = "业务指标与全量评测行不一致；失败及截断必须保留在分母中。"
    if not isinstance(protocol, dict):
        raise ValueError(error)
    scorer: Any = protocol.get("scorer")
    fields = protocol.get("fields", ())
    if (
        not isinstance(fields, (list, tuple))
        or any(not isinstance(name, str) or not name for name in fields)
        or len(set(fields)) != len(fields)
        or (scorer != "json_fields_exact" and fields)
    ):
        raise ValueError(error)
    fields = tuple(fields)
    if (
        type(total) is not int
        or total < 1
        or not isinstance(rows, list)
        or len(rows) != total
        or scorer
        not in {"classification_exact", "json_fields_exact", "open_review", "custom_rules"}
        or any(not isinstance(row, dict) for row in rows)
    ):
        raise ValueError(error)
    indices = [row.get("index") for row in rows]
    if any(type(index) is not int for index in indices) or set(indices) != set(range(total)):
        raise ValueError(error)
    built_in = (
        EvaluationProtocol(
            scorer, fields=fields, strip_whitespace=protocol.get("strip_whitespace", True)
        )
        if scorer != "custom_rules"
        else None
    )
    if built_in is not None:
        built_in.validate()
    for row in rows:
        status, output = row.get("status"), row.get("output")
        truncated, tokens = row.get("truncated"), row.get("generated_tokens")
        if (
            status not in {"scored", "needs_business_review", "failed", "truncated"}
            or not {"output", "correct", "field_scores", "generated_tokens"} <= row.keys()
            or type(truncated) is not bool
            or (status == "truncated") != truncated
            or (tokens is not None and (type(tokens) is not int or tokens < 0))
            or (output is not None and not isinstance(output, str))
            or (status != "failed" and not isinstance(output, str))
            or not isinstance(row.get("field_scores"), dict)
        ):
            raise ValueError(error)
        if scorer == "open_review":
            if status == "scored" or row.get("correct") is not None or row["field_scores"]:
                raise ValueError(error)
        else:
            if (
                status == "needs_business_review"
                or type(row.get("correct")) is not bool
                or (status != "scored" and (row["correct"] or row["field_scores"]))
            ):
                raise ValueError(error)
            if status == "scored" and built_in is not None:
                assert isinstance(output, str)
                try:
                    correct, field_scores = _score(output, row["expected"], built_in)
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(error) from exc
                if row["correct"] is not correct or canonical(row["field_scores"]) != canonical(
                    field_scores
                ):
                    raise ValueError(error)
        if scorer == "custom_rules":
            score: Any = row.get("business_score")
            reason = row.get("scoring_reason")
            scoring_recipe = protocol.get("custom_scoring_recipe")
            if not isinstance(scoring_recipe, dict):
                raise ValueError(error)
            threshold: Any = scoring_recipe.get("pass_threshold")
            if (
                type(score) not in (int, float)
                or not math.isfinite(score)
                or not 0 <= score <= 1
                or (status != "scored" and score != 0)
                or row["field_scores"]
                or not isinstance(reason, str)
                or not reason.strip()
                or type(threshold) not in (int, float)
                or not math.isfinite(threshold)
                or not 0 <= threshold <= 1
                or (status == "scored" and row["correct"] is not (score >= threshold))
            ):
                raise ValueError(error)
    valid = sum(row["status"] == "scored" for row in rows)
    generated = sum(row["output"] is not None for row in rows)
    metrics: dict[str, Any] = {
        "total": total,
        "scored": valid,
        "generated": generated,
        "scorable_coverage": valid / total,
        "generation_coverage": generated / total,
        "exact_match": sum(row["correct"] is True for row in rows) / total
        if scorer not in {"open_review", "custom_rules"}
        else None,
        "field_accuracy": {
            name: sum(row["field_scores"].get(name, False) for row in rows) / total
            for name in fields
        },
    }
    if scorer == "custom_rules":
        metrics.update(
            business_score=sum(row["business_score"] for row in rows) / total,
            pass_rate=sum(row["correct"] is True for row in rows) / total,
        )
    return metrics


def verify_evaluation_metrics(model: Any, protocol: Any, total: Any) -> None:
    if not isinstance(model, dict):
        raise ValueError("评测模型结果格式无效。")
    expected = evaluation_metrics(model.get("rows"), protocol, total)
    if canonical(model.get("metrics")) != canonical(expected):
        raise ValueError("业务指标与全量评测行不一致；失败及截断必须保留在分母中。")


def _report_questions(model: dict[str, Any]) -> list[tuple[str, str]]:
    return [
        (row["prompt"], row["expected"])
        for row in sorted(model["rows"], key=lambda row: row["index"])
    ]


def verify_evaluation_report(report: EvaluationReport) -> None:
    """Check self-consistency; source-data binding remains a separate validation."""
    if (
        not isinstance(report.dataset, dict)
        or not isinstance(report.protocol, dict)
        or not isinstance(report.models, list)
        or not isinstance(report.created_at, str)
        or not report.created_at.strip()
        or report.status
        not in (
            "running",
            "completed",
            "completed_with_failures",
            "needs_business_review",
            "release_failed",
        )
        or not isinstance(report.notes, list)
        or any(not isinstance(note, str) for note in report.notes)
        or type(report.dataset.get("row_count")) is not int
        or report.dataset["row_count"] < 1
        or report.protocol.get("scorer")
        not in ("classification_exact", "json_fields_exact", "open_review", "custom_rules")
        or (report.status != "running" and not report.models)
    ):
        raise ValueError("业务评测报告格式无效。")
    if report.comparison_key != comparison_key(report.dataset, report.protocol):
        raise ValueError("评测报告身份与数据/协议内容不一致。")
    questions: list[tuple[str, str]] | None = None
    sources: list[Any] | None = None
    token_inputs: dict[int, tuple[list, list]] = {}
    has_gguf = any(
        isinstance(model, dict)
        and (
            isinstance(model.get("requested_model"), dict)
            and (
                model["requested_model"].get("gguf_path")
                or model["requested_model"].get("gguf_runtime_path")
            )
            or isinstance(model.get("identity"), dict)
            and (model["identity"].get("gguf") or model["identity"].get("format") == "gguf")
        )
        for model in report.models
    )
    if has_gguf and report.protocol.get("generation") != TOKEN_GENERATION:
        raise ValueError("GGUF 评测缺少经过核验的 token 生成协议。")
    if report.protocol.get("generation") == TOKEN_GENERATION and (
        any(report.protocol.get(key) != value for key, value in TOKEN_CONTRACT.items())
        or not isinstance(report.protocol.get("decoder_version"), str)
        or not report.protocol["decoder_version"].strip()
    ):
        raise ValueError("token 生成协议的分词、解码、版本或停止规则无效。")
    labels: set[str] = set()
    for model in report.models:
        if not isinstance(model, dict):
            raise ValueError("评测模型结果格式无效。")
        label, errors, requested = (
            model.get("label"),
            model.get("errors", []),
            model.get("requested_model"),
        )
        if (
            not isinstance(label, str)
            or not label.strip()
            or label in labels
            or not isinstance(errors, list)
            or any(not isinstance(error, str) for error in errors)
            or (requested is not None and not isinstance(requested, dict))
        ):
            raise ValueError("评测模型名称或状态记录格式无效。")
        labels.add(label)
        verify_evaluation_metrics(model, report.protocol, report.dataset.get("row_count"))
        if has_gguf:
            from src.workbench.gguf_evaluation import verify_gguf_report_identity

            verify_gguf_report_identity(model)
        rows = sorted(model["rows"], key=lambda row: row["index"])
        if report.protocol.get("generation") == TOKEN_GENERATION:
            for row in rows:
                verify_generation_token_proof(row, report.protocol)
                if row.get("token_proof") is not None:
                    proof = row["token_proof"]
                    inputs = (proof["prompt_token_ids"], proof["eos_token_ids"])
                    if row["index"] in token_inputs and inputs != token_inputs[row["index"]]:
                        raise ValueError("同题模型的实际输入 token 或 EOS 规则不同。")
                    token_inputs[row["index"]] = inputs
        if any(
            not isinstance(row.get("prompt"), str)
            or not isinstance(row.get("expected"), str)
            or not isinstance(row.get("source"), dict)
            for row in rows
        ):
            raise ValueError("评测报告缺少逐题实际提示、标准答案或来源。")
        current_questions = _report_questions(model)
        current_sources = [row.get("source") for row in rows]
        if questions is not None and (
            current_questions != questions or canonical(current_sources) != canonical(sources)
        ):
            raise ValueError("报告内各模型的实际提示、标准答案或题目来源不同，不能作为同题对照。")
        questions, sources = current_questions, current_sources
        if report.protocol.get("prompt_digest") != content_digest([row["prompt"] for row in rows]):
            raise ValueError("评测报告的实际提示与声明的提示指纹不一致。")
        if "answers_digest" in report.protocol and report.protocol[
            "answers_digest"
        ] != content_digest([row["expected"] for row in rows]):
            raise ValueError("评测报告的实际标准答案与声明的答案指纹不一致。")
    if report.status == "completed" and any(
        row["status"] in {"failed", "truncated"} for model in report.models for row in model["rows"]
    ):
        raise ValueError("评测包含失败或截断，不能标记为完整无失败。")
    if report.status in {"completed", "completed_with_failures"} and any(
        error.startswith("模型释放失败")
        for model in report.models
        for error in model.get("errors", [])
    ):
        raise ValueError("评测记录模型释放失败，不能标记为完整对照。")


class BusinessEvaluationService:
    def __init__(self, root: str | Path, *, read_only: bool = False):
        self.root = Path(root)
        self.read_only = read_only
        if not read_only:
            self.root.mkdir(parents=True, exist_ok=True)
        self.load_errors: list[dict[str, str]] = []

    def get_report(self, evaluation_id: str) -> EvaluationReport:
        if not re.fullmatch(r"[0-9a-f]{32}", evaluation_id):
            raise ValueError("无效业务评测 ID。")
        try:
            data = json.loads((self.root / f"{evaluation_id}.json").read_text(encoding="utf-8"))
            report = EvaluationReport(**data)
            if report.evaluation_id != evaluation_id:
                raise ValueError("评测报告身份与数据/协议内容不一致。")
            try:
                verify_evaluation_report(report)
            except ValueError as exc:
                raise ValueError(f"已保存的评测报告被修改或内容无效：{exc}") from exc
        except FileNotFoundError as exc:
            raise ValueError("找不到这个业务评测报告。") from exc
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError("业务评测报告格式无效。") from exc
        return report

    def list_reports(
        self,
        dataset_version: str | None = None,
        *,
        suite_id: str | None = None,
        purpose: Literal["development_only", "final_acceptance"] | None = "development_only",
    ) -> list[EvaluationReport]:
        if purpose not in (None, "development_only", "final_acceptance"):
            raise ValueError("评测报告用途必须为开发对照或最终验收。")
        reports = []
        self.load_errors = []
        for path in self.root.glob("*.json"):
            if not re.fullmatch(r"[0-9a-f]{32}", path.stem):
                continue
            try:
                reports.append(self.get_report(path.stem))
            except (ValueError, OSError) as exc:
                self.load_errors.append({"evaluation_id": path.stem, "reason": str(exc)})
        return sorted(
            (
                report
                for report in reports
                if (dataset_version is None or report.dataset.get("version") == dataset_version)
                and (
                    purpose is None or report.dataset.get("purpose", "development_only") == purpose
                )
                and (
                    suite_id is None
                    or (report.dataset.get("evaluation_suite") or {}).get("suite_id") == suite_id
                )
            ),
            key=lambda report: report.created_at,
            reverse=True,
        )

    def _save(self, report: EvaluationReport) -> None:
        from src.workbench.readonly import require_writable

        require_writable(self.read_only)
        path = self.root / f"{report.evaluation_id}.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(asdict(report), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.replace(path)

    def compare(
        self,
        session: IntakeSession,
        models: list[EvaluationModel],
        protocol: EvaluationProtocol,
        *,
        runtime_factory: Callable[[EvaluationModel], EvaluationRuntime] | None = None,
    ) -> EvaluationReport:
        """Compare only the fixed development partition; final-test evaluation is separate."""
        from src.workbench.readonly import require_writable

        require_writable(self.read_only)
        protocol.validate()
        if (
            len(models) < 2
            or len({model.label for model in models}) != len(models)
            or any(not model.label.strip() for model in models)
        ):
            raise ValueError("至少提供两个名称不重复的模型，通常为基座与微调版本。")
        return self._evaluate(
            session,
            models,
            protocol,
            split="validation",
            purpose="development_only",
            runtime_factory=runtime_factory,
        )

    def evaluate_final(
        self,
        session: IntakeSession,
        model: EvaluationModel,
        protocol: EvaluationProtocol,
        *,
        runtime_factory: Callable[[EvaluationModel], EvaluationRuntime] | None = None,
    ) -> EvaluationReport:
        """Evaluate one previously selected model on fixed final-test cases only."""
        from src.workbench.readonly import require_writable

        require_writable(self.read_only)
        if not isinstance(model, EvaluationModel) or not model.label.strip():
            raise ValueError("最终验收只接受一个已选定且名称明确的模型。")
        if model.gguf_path or model.gguf_runtime_path:
            raise ValueError("GGUF 当前仅支持开发同题对照；最终验收尚未支持量化产物身份冻结。")
        if not dataset_is_current(session) or not session.dataset.evaluation_suite:
            raise ValueError("最终验收需要当前有效数据绑定已冻结的固定测试套件。")
        return self._evaluate(
            session,
            [model],
            protocol,
            split="test",
            purpose="final_acceptance",
            runtime_factory=runtime_factory,
        )

    def _evaluate(
        self,
        session: IntakeSession,
        models: list[EvaluationModel],
        protocol: EvaluationProtocol,
        *,
        split: str,
        purpose: str,
        runtime_factory: Callable[[EvaluationModel], EvaluationRuntime] | None,
    ) -> EvaluationReport:
        from src.workbench.readonly import require_writable

        require_writable(self.read_only)
        protocol.validate()
        if not dataset_is_current(session):
            raise ValueError("请先确认当前全量资料并生成有效的数据版本。")
        recipe = session.analysis.recipe
        scoring_recipe, scoring_identity = confirmed_scoring_identity(protocol, session)
        default = default_evaluation_protocol(session)
        if protocol.scorer == "classification_exact" and (
            default is None or default.scorer != "classification_exact"
        ):
            raise ValueError(
                "分类精确评分仅用于已确认的单字段类别或短值抽取任务；开放任务需要业务评分规则。"
            )
        if protocol.scorer == "json_fields_exact" and (
            recipe.output_format != "json"
            or not set(protocol.fields) <= {target.label for target in recipe.targets}
        ):
            raise ValueError("结构化评分字段必须属于已确认的 JSON 答案方案。")
        from src.data.loaders import render_alpaca_prompt
        from src.workbench.training_preflight import _verified_partition_package

        verification = {"issues": []}
        manifest, partitions = _verified_partition_package(session, verification)
        records = partitions[split]
        if any(issue["severity"] == "blocking" for issue in verification["issues"]):
            raise ValueError("当前分区存在交叉泄漏，不能用于独立评测。")
        suite = None
        evaluation_key = None
        if getattr(session.dataset, "evaluation_suite", None):
            from src.workbench.evaluation_suites import _evaluation_cases_from_verified

            selected = _evaluation_cases_from_verified(session, split, records)
            records = selected["records"]
            # The report carries the full suite reference (manifest location included)
            # so the lineage is auditable from the report alone; the per-split
            # question identity lives in the protocol, where the comparison key
            # already binds it.
            suite = dict(session.dataset.evaluation_suite)
            evaluation_key = selected["evaluation_key"]
        if not records:
            raise ValueError("当前评测套件没有可评分样本。")
        if protocol.scorer == "json_fields_exact":
            for row in records:
                target = _strict_object(row["output"])
                if not set(protocol.fields) <= set(target):
                    raise ValueError("评测集标准答案缺少已声明业务评分字段。")
        artifact = session.dataset
        prompts = [render_alpaca_prompt({**row, "output": ""}) for row in records]
        protocol_identity = {
            **protocol_settings(protocol),
            **scoring_identity,
            "generation": "greedy_v1",
            "prompt_renderer": "render_alpaca_prompt_without_answer",
            "prompt_digest": content_digest(prompts),
            "answers_digest": content_digest([row["output"] for row in records]),
        }
        token_contract = any(model.gguf_path or model.gguf_runtime_path for model in models)
        if token_contract:
            import transformers

            protocol_identity.update(generation=TOKEN_GENERATION, **TOKEN_CONTRACT)
            protocol_identity["decoder_version"] = transformers.__version__
        if evaluation_key is not None:
            protocol_identity["evaluation_key"] = evaluation_key
        dataset = {
            "name": artifact.name,
            "version": artifact.version,
            "source_digest": artifact.source_digest,
            "recipe_digest": artifact.recipe_digest,
            "split": split,
            "purpose": purpose,
            "split_sha256": manifest["splits"][split]["sha256"],
            "row_count": len(records),
        }
        if suite:
            dataset["evaluation_suite"] = suite
        report = EvaluationReport(
            uuid4().hex,
            datetime.now(timezone.utc).isoformat(),
            dataset,
            protocol_identity,
            comparison_key(dataset, protocol_identity),
            notes=["全部开发集行纳入分母，包括生成失败与截断；独立测试集不用于此对照或自动选参。"],
        )
        if suite:
            report.notes[0] = (
                "全部固定开发评测题纳入分母，包括生成失败与截断；独立测试集不用于此对照或自动选参。"
            )
            report.notes.append("仅固定套件的评分题纳入分母；同组新增保留行不悄悄扩充评分题。")
        if token_contract:
            report.notes.append(
                "GGUF 独立生成并评分；合并、量化与运行器的综合差异不等于单独的量化损失。"
                "本报告核验输入 token、EOS、长度和源 HF 解码规则；旧 greedy_v1 报告需重新运行后比较。"
            )
        if purpose == "final_acceptance":
            report.notes[0] = (
                "仅验收已选定模型的固定最终测试题；全部题纳入分母，包括生成失败与截断，不用于模型筛选或调参。"
            )
        if protocol.scorer == "open_review":
            report.notes.append(
                "开放任务尚无可执行业务评分规则，仅保留输出供核对，不宣称质量达标。"
            )
        self._save(report)
        identity_cache: dict[Path, dict[str, Any]] = {}
        token_inputs: dict[int, tuple[list, list]] = {}
        for model in models:
            outcome: dict[str, Any] = {
                "label": model.label,
                "requested_model": asdict(model),
                "identity": {},
                "rows": [],
                "errors": [],
            }
            runtime = None
            current_token_inputs: dict[int, tuple[list, list]] = {}
            paths: tuple[Path | None, ...]
            try:
                if model.gguf_path or model.gguf_runtime_path:
                    from src.workbench.gguf_evaluation import (
                        GGUFLocalEvaluationRuntime,
                        verified_gguf_model,
                    )

                    outcome["identity"] = verified_gguf_model(model)
                    resolved = EvaluationModel(
                        model.label,
                        outcome["identity"]["tokenizer"]["directory"],
                        gguf_path=outcome["identity"]["gguf"]["file"],
                        gguf_runtime_path=outcome["identity"]["runtime"]["binary_path"],
                    )
                    outcome["requested_model"] = asdict(resolved)
                    paths = ()
                else:
                    base = _model_directory(model.base_model, model.revision)
                    adapter = _model_directory(model.adapter_path) if model.adapter_path else None
                    paths = (base, adapter)
                for path in paths:
                    if path is not None:
                        current_identity = _model_identity(path)
                        previous = identity_cache.get(path)
                        if (
                            previous
                            and previous["content_digest"] != current_identity["content_digest"]
                        ):
                            raise ValueError(
                                "同一对照运行期间模型文件发生变化，不能复用旧模型身份继续比较。"
                            )
                        identity_cache[path] = current_identity
                if not (model.gguf_path or model.gguf_runtime_path):
                    outcome["identity"] = {
                        "base": identity_cache[base],
                        "adapter": identity_cache.get(adapter),
                    }
                    resolved = EvaluationModel(
                        model.label, str(base), str(adapter) if adapter else None, model.revision
                    )
                if runtime_factory:
                    runtime = runtime_factory(resolved)
                elif model.gguf_path:
                    runtime = GGUFLocalEvaluationRuntime(resolved, identity=outcome["identity"])
                elif token_contract:
                    runtime = LocalEvaluationRuntime(resolved, enforce_token_contract=True)
                else:
                    runtime = LocalEvaluationRuntime(resolved)
                for index, (row, prompt) in enumerate(zip(records, prompts)):
                    result: dict[str, Any] = {
                        "index": index,
                        "source": row["metadata"],
                        "prompt": prompt,
                        "expected": row["output"],
                        "output": None,
                        "status": "failed",
                        "correct": False if protocol.scorer != "open_review" else None,
                        "field_scores": {},
                        "truncated": False,
                        "generated_tokens": None,
                        "error": "",
                    }
                    generation_valid = False
                    try:
                        generation = runtime.generate(prompt, protocol)
                        if (
                            not isinstance(generation, Generation)
                            or not isinstance(generation.text, str)
                            or type(generation.truncated) is not bool
                            or (
                                generation.generated_tokens is not None
                                and (
                                    type(generation.generated_tokens) is not int
                                    or generation.generated_tokens < 0
                                )
                            )
                        ):
                            raise ValueError("模型生成器没有返回有效 Generation。")
                        result.update(
                            output=generation.text,
                            truncated=generation.truncated,
                            generated_tokens=generation.generated_tokens,
                        )
                        if token_contract:
                            result["token_proof"] = generation.token_proof
                            verify_generation_token_proof(result, report.protocol)
                            proof = generation.token_proof
                            assert proof is not None
                            inputs = (proof["prompt_token_ids"], proof["eos_token_ids"])
                            if index in token_inputs and token_inputs[index] != inputs:
                                raise ValueError("同题模型的实际输入 token 或 EOS 规则不同。")
                            current_token_inputs[index] = inputs
                        generation_valid = True
                        if generation.truncated:
                            result.update(
                                status="truncated",
                                error="达到生成长度限制，输出可能不完整；未作为成功答案。",
                            )
                        else:
                            if scoring_recipe is not None:
                                result["status"] = "awaiting_custom_score"
                            else:
                                result["correct"], result["field_scores"] = _score(
                                    generation.text, row["output"], protocol
                                )
                                result["status"] = (
                                    "needs_business_review"
                                    if protocol.scorer == "open_review"
                                    else "scored"
                                )
                    except Exception as exc:
                        # Invalid generation evidence cannot become a scorable output.
                        if token_contract and not generation_valid:
                            result.update(output=None, truncated=False, generated_tokens=None)
                            result.pop("token_proof", None)
                        result["error"] = f"{type(exc).__name__}: {exc}"
                    outcome["rows"].append(result)
                try:
                    if model.gguf_path:
                        if verified_gguf_model(model) != outcome["identity"]:
                            raise ValueError("GGUF、来源或运行器在评测期间发生变化。")
                    elif any(
                        path is not None and _model_identity(path) != identity_cache[path]
                        for path in paths
                    ):
                        raise ValueError("HF 模型在评测期间发生变化。")
                except Exception as exc:
                    # Token-contract comparisons keep their stricter all-or-nothing
                    # behavior. For ordinary HF evaluations retain generated text
                    # as audit evidence, but do not attribute scores to a model
                    # whose identity no longer matches the recorded snapshot.
                    if token_contract:
                        raise
                    error = f"评测后模型身份无法核验：{type(exc).__name__}: {exc}"
                    outcome["errors"].append(error)
                    for result in outcome["rows"]:
                        previous_error = result.get("error")
                        result.update(
                            status="truncated" if result["truncated"] else "failed",
                            correct=None if protocol.scorer == "open_review" else False,
                            field_scores={},
                            error=f"{error}；原记录：{previous_error}" if previous_error else error,
                        )
                token_inputs.update(current_token_inputs)
            except Exception as exc:
                outcome["errors"].append(f"{type(exc).__name__}: {exc}")
                outcome["rows"] = [
                    {
                        "index": index,
                        "source": row["metadata"],
                        "prompt": prompt,
                        "expected": row["output"],
                        "output": None,
                        "status": "failed",
                        "correct": False if protocol.scorer != "open_review" else None,
                        "field_scores": {},
                        "truncated": False,
                        "generated_tokens": None,
                        "error": outcome["errors"][-1],
                    }
                    for index, (row, prompt) in enumerate(zip(records, prompts))
                ]
            finally:
                if runtime is not None:
                    try:
                        runtime.close()
                    except Exception as exc:
                        outcome["errors"].append(f"模型释放失败：{exc}")
                runtime = None
                gc.collect()
            if scoring_recipe is not None:
                for row in outcome["rows"]:
                    row.update(
                        business_score=0.0, scoring_reason=row.get("error") or "尚未完成业务评分。"
                    )
                try:
                    scored = custom_score_observations(scoring_recipe, outcome["rows"], records)
                    for row in outcome["rows"]:
                        if row["index"] in scored:
                            observation = scored[row["index"]]
                            row.update(
                                business_score=observation["score"],
                                scoring_reason=observation["reason"],
                                correct=observation["score"] >= scoring_recipe.pass_threshold,
                                status="scored",
                            )
                except (ValueError, OSError, TypeError) as exc:
                    for row in outcome["rows"]:
                        if row["status"] == "awaiting_custom_score":
                            row.update(
                                status="failed",
                                correct=False,
                                error=f"自定义评分失败：{exc}",
                                scoring_reason=f"自定义评分失败：{exc}",
                            )
            outcome["metrics"] = evaluation_metrics(outcome["rows"], report.protocol, len(records))
            report.models.append(outcome)
            self._save(report)
            if any(error.startswith("模型释放失败") for error in outcome["errors"]):
                report.status = "release_failed"
                self._save(report)
                return report  # Do not load another model while release is uncertain.
        report.status = (
            "needs_business_review"
            if purpose == "final_acceptance" and protocol.scorer == "open_review"
            else "completed_with_failures"
            if any(
                row["status"] in {"failed", "truncated"}
                for model in report.models
                for row in model["rows"]
            )
            else "completed"
        )
        self._save(report)
        return report
