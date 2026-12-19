"""训练前的样本长度检查：有多少条会超过最大长度、被截掉结尾。

与训练时用的是同一个编码函数（``tokenize_sft_record``，不传 max_length 即得到完整长度，
含结束标记），所以这里数出来的 token 数就是训练时实际看到的。
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from src.data.sft_protocol import LEGACY_PROTOCOL, tokenize_sft_record

# 最多检查多少条：分词是逐条做的，上万条的数据集等不起，前面的样本足够代表。
MAX_RECORDS_CHECKED = 500


@dataclass(frozen=True)
class LengthReport:
    """n_checked 实际检查的条数；over 是超长样本的 (记录序号, 完整 token 数)，最长在前。"""

    n_checked: int
    max_length: int
    over: tuple[tuple[int, int], ...]

    @property
    def worst(self) -> int:
        return self.over[0][1] if self.over else 0


def report_lengths(
    records: Sequence[dict[str, Any]],
    tokenizer: Any,
    max_length: int,
    limit: int = MAX_RECORDS_CHECKED,
    protocol: str = LEGACY_PROTOCOL,
) -> LengthReport:
    """数出前 limit 条样本里，完整编码后超过 max_length 的有哪些。"""
    over: list[tuple[int, int]] = []
    for index, row in enumerate(records[:limit], 1):
        n_tokens = len(tokenize_sft_record(row, tokenizer, protocol=protocol)["input_ids"])
        if n_tokens > max_length:
            over.append((index, n_tokens))
    over.sort(key=lambda item: item[1], reverse=True)
    return LengthReport(n_checked=min(len(records), limit), max_length=max_length, over=tuple(over))


@dataclass(frozen=True)
class DPOLengthReport:
    """DPO：问题部分和两个回答各有上限，分别数超长的条数，并记下最长的一条。"""

    n_checked: int
    max_length: int
    prompt_limit: int
    prompts_over: int
    completions_over: int
    worst_prompt: int
    worst_completion: int


def report_dpo_lengths(
    records: Sequence[dict[str, Any]],
    tokenizer: Any,
    max_length: int,
    limit: int = MAX_RECORDS_CHECKED,
) -> DPOLengthReport:
    """按训练时的同一套规则数：问题截到最大长度的三分之一，两个回答各截到最大长度。

    规则来自 ``PreferenceDataset.format_for_training``。问题被截比回答被截更要紧：
    模型看到的是半截问题。
    """
    rows = records[:limit]
    prompt_limit = max_length // 3

    def lengths(texts: list[str]) -> list[int]:
        return [len(ids) for ids in tokenizer(texts, padding=False, truncation=False)["input_ids"]]

    prompts = lengths([row["prompt"] for row in rows])
    completions = lengths([row[key] for row in rows for key in ("chosen", "rejected")])
    return DPOLengthReport(
        n_checked=len(rows),
        max_length=max_length,
        prompt_limit=prompt_limit,
        prompts_over=sum(1 for n in prompts if n > prompt_limit),
        completions_over=sum(1 for n in completions if n > max_length),
        worst_prompt=max(prompts, default=0),
        worst_completion=max(completions, default=0),
    )


# ── 分词器下载 ────────────────────────────────────────────────────────────────
# 与训练启动器（src/tracking/runner.py）同一条规则：用户没设 HF_ENDPOINT 时走国内镜像。
DEFAULT_HF_ENDPOINT = "https://hf-mirror.com"
_DOWNLOAD_TIMEOUT_SECONDS = 300
_TOKENIZER_DOWNLOAD_SCRIPT = (
    "import sys; from transformers import AutoTokenizer; "
    "AutoTokenizer.from_pretrained(sys.argv[1], trust_remote_code=False)"
)


def looks_like_repo_id(name: str) -> bool:
    """是否像在线模型名（``组织/模型``，恰好一个斜杠）。多级路径按本地路径对待。"""
    parts = name.strip().split("/")
    return (
        len(parts) == 2 and all(parts) and "\\" not in name and not any(ch.isspace() for ch in name)
    )


def subprocess_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
    """单独一层，方便测试替换。"""
    return subprocess.run(cmd, capture_output=True, text=True, **kwargs)


OFFICIAL_HF_ENDPOINT = "https://huggingface.co"
# 还有下一个地址可试时，第一个地址只给这么久：分词器只有几 MB，等满等于白等
_FIRST_TRY_TIMEOUT_SECONDS = 60


def download_tokenizer(repo_id: str, *, timeout: int = _DOWNLOAD_TIMEOUT_SECONDS) -> str:
    """下载并加载一次分词器，文件留在 Hugging Face 缓存里；只下载分词器，不下载模型。

    在子进程里做：镜像地址是库在导入时读取的，页面进程里改环境变量不生效，而训练
    本身就是在子进程里按同样方式下载的。失败时抛 RuntimeError，带上日志结尾。

    返回实际下载成功的地址。第一个地址失败后会再试一次官方地址：有的网络下
    镜像站把文件请求整站跳转到官方地址，而 huggingface_hub 不跟跨域跳转，直接报
    找不到文件。用户的地址（有就用，没有用镜像站）总是先试；官方地址只是最后的
    兜底——国内用户的 shell 里常年导出镜像地址，「设了就只试这一个」会让回退永远
    不生效。
    """
    if not looks_like_repo_id(repo_id):
        raise ValueError(f"不是在线模型名，不能下载：{repo_id!r}")
    env = dict(os.environ)
    # 每个地址各给一次完整的超时时间
    attempts = [env.get("HF_ENDPOINT") or DEFAULT_HF_ENDPOINT]
    if attempts[0] != OFFICIAL_HF_ENDPOINT:
        attempts.append(OFFICIAL_HF_ENDPOINT)
    last_error: RuntimeError | None = None
    for index, endpoint in enumerate(attempts):
        env["HF_ENDPOINT"] = endpoint
        short = min(timeout, _FIRST_TRY_TIMEOUT_SECONDS)
        budget = short if index == 0 and len(attempts) > 1 else timeout
        try:
            _download_once(repo_id.strip(), env, budget)
            return endpoint
        except RuntimeError as exc:
            last_error = exc
    assert last_error is not None
    raise last_error


def _download_once(repo_id: str, env: dict[str, str], timeout: int) -> None:
    try:
        proc = subprocess_run(
            [sys.executable, "-c", _TOKENIZER_DOWNLOAD_SCRIPT, repo_id],
            env=env,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"下载超过 {timeout} 秒仍未完成。") from exc
    if proc.returncode != 0:
        # 取日志的最后一行（异常类型和原因）；往前截一段只会得到半截路径
        lines = [ln.strip() for ln in (proc.stderr or proc.stdout or "").splitlines() if ln.strip()]
        raise RuntimeError((lines[-1] if lines else "没有输出")[:300])
