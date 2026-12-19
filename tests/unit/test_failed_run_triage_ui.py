"""00 页失败 run 非专家急救包（R124）：红徽章之后不能是死胡同。

选点依据：下一步面板门 `status == "finished"` 把失败 run 排除——失败是
非专家最需要帮助的时刻，却只有红徽章 + 日志 expander，无「为什么失败/
怎么重试」指引。本文件钉两层：
① 纯函数层：_diagnose_failure 签名匹配（ast 沙箱提取，免整页 exec 的
   Streamlit 副作用——00 页模块级有 `with tab_activity:` 会真渲染整页）；
② 接线层：AppTest 造 failed run（returncode 1 + OOM 日志），急救包
   expander 内的 markdown 必须带出匹配诊断与重试指路。

对策口径与 CLAUDE.md OOM 恢复一致（降 max_length / 降 LoRA r / 换小模型），
签名表为通用训练失败设计，不绑任何域（评测行另有重试指路分支）。
"""

import ast
import json
from pathlib import Path

import pytest

pytest.importorskip("streamlit")

ROOT = Path(__file__).resolve().parents[2]
PAGE_LAB = ROOT / "ui" / "views" / "00_Training_Lab.py"


def _load_triage() -> tuple[list, object]:
    """ast 沙箱提取 _FAILURE_TRIAGE + _diagnose_failure（只 exec 这两个
    顶层定义，页面其余模块级代码不跑）。提取失败即红（结构变更须连测试改）。"""
    tree = ast.parse(PAGE_LAB.read_text(encoding="utf-8"))
    wanted: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_diagnose_failure":
            wanted.append(node)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            # _FAILURE_TRIAGE 是带注解赋值（AnnAssign），普通 Assign 分支抓不到
            if node.target.id == "_FAILURE_TRIAGE":
                wanted.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "_FAILURE_TRIAGE" for t in node.targets
        ):
            wanted.append(node)
    assert len(wanted) == 2, "页内 _FAILURE_TRIAGE / _diagnose_failure 必须都在场"
    ns: dict = {}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), str(PAGE_LAB), "exec"), ns)
    return ns["_FAILURE_TRIAGE"], ns["_diagnose_failure"]


def test_diagnose_matches_oom_signature_case_insensitive():
    """OOM 签名钉：真实 traceback 大小写（OutOfMemoryError / CUDA out of
    memory）小写化后必须命中「显存/内存不足」。"""
    _, diagnose = _load_triage()
    hits = diagnose("RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB")
    assert [d for d, _ in hits] == ["显存/内存不足"], hits
    hits2 = diagnose("torch.OutOfMemoryError: CUDA error OOM")
    assert hits2, "OutOfMemoryError 驼峰写法同样命中"


def test_diagnose_matches_data_and_multi_signatures_in_order():
    """数据路径签名 + 多命中按表序钉：一条日志同时命中 OOM 与依赖问题时，
    返回顺序必须与签名表一致（表序即产品优先序）。"""
    triage, diagnose = _load_triage()
    hits = diagnose("FileNotFoundError: outputs/wizard/x/train.json does not exist")
    assert [d for d, _ in hits] == ["文件/数据路径问题"], hits
    both = diagnose("ImportError: bitsandbytes; CUDA out of memory")
    assert [d for d, _ in both] == ["显存/内存不足", "依赖/环境问题"], (
        f"多命中必须按签名表序:{[d for d, _ in both]}"
    )
    assert len(triage) == 6, f"签名表六类不得静默增删:{len(triage)}"


def test_diagnose_a_mirror_that_redirects_to_the_official_hub():
    """真实日志（2026-12-19）：hf-mirror.com 把文件请求 308 到 huggingface.co，
    huggingface_hub 不跟跨域跳转 → LocalEntryNotFoundError。对策不能只说「去设镜像」
    ——用户本来就设着镜像。"""
    _, diagnose = _load_triage()
    log = (
        "requests.exceptions.ConnectionError: HEAD https://hf-mirror.com/Qwen/Qwen3-0.6B/"
        "resolve/main/config.json \n"
        "huggingface_hub.errors.LocalEntryNotFoundError: An error happened while trying to "
        "locate the file on the Hub and we cannot find the requested files in the local cache"
    )
    hits = diagnose(log)
    assert hits and "镜像" in hits[0][0], hits
    assert "https://huggingface.co" in hits[0][1] and "hf download" in hits[0][1]
    assert [d for d, _ in hits][1:] == ["模型下载/网络问题"], hits


def test_diagnose_a_gated_model_needing_login():
    _, diagnose = _load_triage()
    for log in (
        "OSError: You are trying to access a gated repo, but the user does not appear "
        "to be logged in",
        "401 Client Error: Unauthorized for url: https://huggingface.co/meta-llama",
    ):
        hits = diagnose(log)
        assert hits and hits[0][0] == "模型需要登录授权", (log, hits)
        assert "hf auth login" in hits[0][1]


def test_diagnose_a_plain_network_failure_keeps_the_mirror_advice():
    _, diagnose = _load_triage()
    hits = diagnose("urllib3.exceptions.ReadTimeoutError: Read timed out.")
    assert [d for d, _ in hits] == ["模型下载/网络问题"], hits
    assert "hf-mirror.com" in hits[0][1]


def test_diagnose_clean_or_empty_log_returns_no_hits():
    """无命中钉：正常日志与空日志（无日志文件 → read_recent_logs 返回 ""）
    都必须返回空列表，走未命中分支的通用三步。"""
    _, diagnose = _load_triage()
    assert diagnose("") == []
    assert diagnose("epoch 1: train_loss=2.31, eval_loss=2.44\nsaved checkpoint") == []


def _stage_run(tmp_path: Path, returncode: int, log_text: str | None) -> None:
    """复刻 test_next_steps_eval_button_ui 的 staging 法：.run_meta.json +
    config yaml + 日志文件；returncode 0→finished、1→failed。"""
    out = tmp_path / "outputs" / "run-x"
    out.mkdir(parents=True, exist_ok=True)
    cfg = tmp_path / "outputs" / "configs" / "run-x.yaml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(
        "model:\n"
        "  name: Qwen/Qwen2.5-1.5B-Instruct\n"
        "training:\n"
        f"  output_dir: {out}\n"
        "data:\n"
        "  dataset_name: yahma/alpaca-cleaned\n",
        encoding="utf-8",
    )
    log_path = tmp_path / "outputs" / "logs" / "run-x.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_text is not None:
        log_path.write_text(log_text, encoding="utf-8")
    (tmp_path / "outputs" / ".run_meta.json").write_text(
        json.dumps(
            {
                "run-x": {
                    "technique": "sft",
                    "config_path": str(cfg),
                    "log_path": str(log_path),
                    "pid": 123,
                    "start_time": 0.0,
                    "returncode": returncode,
                }
            }
        ),
        encoding="utf-8",
    )


def _boot_lab(monkeypatch, tmp_path: Path):
    from streamlit.testing.v1 import AppTest

    import ui.config

    monkeypatch.setattr(ui.config, "PROJECT_ROOT", tmp_path)
    page = AppTest.from_file(str(PAGE_LAB), default_timeout=30)
    page.run()
    return page


def test_triage_block_renders_matched_hint_for_failed_run(tmp_path, monkeypatch):
    """接线钉（主旅程）：failed run + OOM 日志 → 急救包 markdown 带出
    「从最近日志匹配到可能原因」+ 匹配诊断 + 重试指路（配置页）。"""
    _stage_run(
        tmp_path,
        1,
        "Traceback (most recent call last):\n"
        "RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB\n",
    )
    page = _boot_lab(monkeypatch, tmp_path)
    assert not page.exception, [e.message for e in page.exception]
    md = [m.value for m in page.markdown]
    assert any("从最近日志匹配到可能原因" in v for v in md), "命中态标题必须在场"
    assert any("显存/内存不足" in v and "LoRA r 16→8" in v for v in md), "匹配诊断与对策必须在场"
    assert any("回到「配置」标签页即可重新启动" in v for v in md), "重试指路必须在场"


def test_triage_absent_for_finished_run_and_expander_label_pinned(tmp_path, monkeypatch):
    """极性钉：finished run 不渲染急救包（急救包专属失败态）；expander
    标签「🩹 失败诊断与重试」源码钉（AppTest 树不暴露 expander 标签）。"""
    _stage_run(tmp_path, 0, "epoch 1 done")
    page = _boot_lab(monkeypatch, tmp_path)
    assert not page.exception, [e.message for e in page.exception]
    md = [m.value for m in page.markdown]
    assert not any("失败诊断与重试" in v or "匹配到可能原因" in v for v in md), (
        "finished run 不得渲染急救包"
    )
    source = PAGE_LAB.read_text(encoding="utf-8")
    assert 'st.expander("🩹 失败诊断与重试")' in source, "急救包 expander 标签钉"
    assert 'if status == "failed":' in source, "急救包必须以 failed 状态门控"


def test_run_row_is_titled_by_model_and_data_not_by_its_id(tmp_path, monkeypatch):
    """R190：「训练动态」里一条已完成的运行，标题只有 run id（一串哈希），
    小字是「技术：workbench_sft | PID」。哪个底座、哪份数据、什么时候跑的，
    整行都没说。标题改成可读名称；id 保留在小字里（下一步与 Chat 的指引用它）。"""
    _stage_run(tmp_path, 0, "epoch 1 done")
    meta_path = tmp_path / "outputs" / ".run_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["run-x"]["start_time"] = 1_800_000_000.0
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    page = _boot_lab(monkeypatch, tmp_path)
    assert not page.exception, [e.message for e in page.exception]
    titles = [m.value for m in page.markdown if m.value.startswith("**")]
    assert "**SFT · Qwen/Qwen2.5-1.5B-Instruct · yahma/alpaca-cleaned**" in titles, titles
    assert "**run-x**" not in titles
    caption = next(c.value for c in page.caption if "运行 ID：run-x" in c.value)
    assert "技术：SFT" in caption and "开始" in caption


def test_run_without_exit_record_explains_what_unknown_means(tmp_path, monkeypatch):
    """R271 走查：本机 7 条运行里 5 条显示「未知」——进程没了、也没留结束记录。
    「未知」要说明是什么情况，不能只丢两个字。"""
    from streamlit.testing.v1 import AppTest

    import ui.config

    log = tmp_path / "outputs" / "logs" / "run-x.log"
    log.parent.mkdir(parents=True)
    log.write_text("step 1\n", encoding="utf-8")
    (tmp_path / "outputs" / ".run_meta.json").write_text(
        json.dumps(
            {
                "run-x": {
                    "technique": "sft",
                    "config_path": str(tmp_path / "outputs" / "configs" / "run-x.yaml"),
                    "log_path": str(log),
                    "pid": 999999,  # 不存在的 PID:进程已不在
                    "start_time": 0.0,
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(ui.config, "PROJECT_ROOT", tmp_path)
    at = AppTest.from_file(str(Path(__file__).resolve().parents[2] / "ui" / "app.py"))
    at.run()
    monkeypatch.setattr(ui.config, "PROJECT_ROOT", tmp_path)
    at = at.switch_page("views/00_Training_Lab.py").run()
    assert not at.exception, [e.message for e in at.exception]
    assert any(m.value.endswith("未知") for m in at.metric if m.label == "状态")
    hint = next(c.value for c in at.caption if "没有留下结束记录" in c.value)
    assert "中断" in hint and "日志" in hint, hint


def test_long_run_id_is_shortened_in_the_caption_and_still_copyable(tmp_path, monkeypatch):
    """R274：「运行 ID：」后面是 33 个字符的哈希，窄一点的卡片里在连字符处折行
    （`wb-` 换行 `0dfbf…`）。小字里显示够区分的短前缀（与任务总览页同一约定），
    完整 ID 放进可复制的代码块。"""
    _stage_run(tmp_path, 0, "epoch 1 done")
    meta_path = tmp_path / "outputs" / ".run_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    long_id = "wb-0dfbfbee65f040e3bf4e2d023646783e"
    meta[long_id] = meta.pop("run-x")
    for key in ("config_path", "log_path"):
        meta[long_id][key] = meta[long_id][key].replace("run-x", long_id)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    page = _boot_lab(monkeypatch, tmp_path)
    assert not page.exception, [e.message for e in page.exception]
    caption = next(c.value for c in page.caption if "运行 ID：" in c.value)
    assert long_id not in caption, "小字里不放整条哈希"
    assert "运行 ID：wb-0dfbfbee" in caption, caption
    assert any(long_id in code.value for code in page.code), "完整 ID 要能复制"


def _run_with_pid(tmp_path, monkeypatch, pid: int | None):
    """一条没有结束记录的 run：pid 为活进程时状态是「运行中」，否则「未知」。"""
    from streamlit.testing.v1 import AppTest

    import ui.config

    log = tmp_path / "outputs" / "logs" / "run-x.log"
    log.parent.mkdir(parents=True)
    log.write_text("step 1\n", encoding="utf-8")
    meta = {
        "run-x": {
            "technique": "sft",
            "config_path": str(tmp_path / "outputs" / "configs" / "run-x.yaml"),
            "log_path": str(log),
            "start_time": 0.0,
        }
    }
    if pid is not None:
        meta["run-x"]["pid"] = pid
    (tmp_path / "outputs" / ".run_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setattr(ui.config, "PROJECT_ROOT", tmp_path)
    at = AppTest.from_file(str(ROOT / "ui" / "app.py")).run()
    monkeypatch.setattr(ui.config, "PROJECT_ROOT", tmp_path)
    at = at.switch_page("views/00_Training_Lab.py").run()
    assert not at.exception, [e.message for e in at.exception]
    return next(c.value for c in at.caption if "运行 ID：" in c.value)


def test_a_finished_run_does_not_show_its_dead_pid(tmp_path, monkeypatch):
    """R281：真实浏览器里每张已结束的卡片都带「PID：23761」。进程已经退出，
    这个号对用户没有任何用处，只占一行。"""
    caption = _run_with_pid(tmp_path, monkeypatch, pid=None)
    assert "PID" not in caption, caption


def test_a_running_run_still_shows_its_pid(tmp_path, monkeypatch):
    import os

    caption = _run_with_pid(tmp_path, monkeypatch, pid=os.getpid())  # 一个活着的进程
    assert f"PID：{os.getpid()}" in caption, caption


def test_the_long_unknown_hint_is_repeated_only_in_short_form(tmp_path, monkeypatch):
    """R282：本机 7 条运行里 5 条是「未知」，每张卡都带同一段三行说明，列表被拉长。
    最新的一条说完整，后面的只留一句短的——单独看到后面任何一张，仍然知道发生了什么。"""
    from streamlit.testing.v1 import AppTest

    import ui.config

    runs = {}
    for i in range(3):
        log = tmp_path / "outputs" / "logs" / f"run-{i}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("step 1\n", encoding="utf-8")
        runs[f"run-{i}"] = {
            "technique": "sft",
            "config_path": str(tmp_path / "outputs" / "configs" / f"run-{i}.yaml"),
            "log_path": str(log),
            "pid": 999999,  # 不存在的 PID
            "start_time": float(i),
        }
    (tmp_path / "outputs" / ".run_meta.json").write_text(json.dumps(runs), encoding="utf-8")
    monkeypatch.setattr(ui.config, "PROJECT_ROOT", tmp_path)
    at = AppTest.from_file(str(ROOT / "ui" / "app.py")).run()
    monkeypatch.setattr(ui.config, "PROJECT_ROOT", tmp_path)
    at = at.switch_page("views/00_Training_Lab.py").run()
    assert not at.exception, [e.message for e in at.exception]
    hints = [c.value for c in at.caption if "结束记录" in c.value]
    assert len(hints) == 3, hints
    assert "重启电脑" in hints[0] and "日志仍可查看" in hints[0], hints[0]
    assert all("重启电脑" not in h for h in hints[1:]), hints
    assert all("中断" in h and "日志" in h for h in hints[1:]), hints
    assert max(len(h) for h in hints[1:]) <= 30, hints
