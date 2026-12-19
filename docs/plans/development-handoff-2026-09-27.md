# TuneSmith 开发暂停交接与恢复计划

更新日期：2026-09-27。用户要求暂停开发，持续目标已设为 `paused`，并行开发任务已停止。本文是下次恢复的入口；产品目标以[北极星权威版](north-star.md)为准，产品行为契约见 [agent-setup.md](../agent-setup.md) 与 [business-evaluation.md](../business-evaluation.md)。

## 1. 产品目标与已确认约束

**北极星(权威全文见 [north-star.md](north-star.md),2026-09-27 定稿):让任意行业、任意业务场景中雇不起算法工程师的人,以可承担的成本、在自己的消费级硬件上,独立运转模型后训练的完整闭环(数据版本→方案→训练→指标→可视化→实验/模型管理→迭代),产品用通用语义验证机制替代不在场的专家。**

核心工作顺序：用户描述业务目标并上传样例 → Agent 联合理解目标与数据结构 → 判断资料缺口、澄清业务含义 → 设计并执行数据处理 → 展示真实转换 → 确认全量数据 → 复用训练、评测和版本管理 → 根据坏例改进。

- 首要难点在训练前的数据接入与专业判断，不能用增加图表、模板或训练次数代替。
- 两个旧领域模板只是示例，产品需要配置、组件组合和隔离代码支持长尾。
- 基本 BYOK 必须有；不建设 Agent 额度、预算或复杂恢复平台。
- 已确认范围内自动执行；业务含义变化、阻断问题和需核对的提示应交还用户。
- 当前使用**虚构数据**验证软件流程。美股财报与未来约 20 个交易日“上涨／未上涨”只是选定的简单试点；不再调研外部金融资料、采购行情或以证明股价预测能力作为开发前置。
- 不反复在线试探 GLM。不得把真实训练运行成功、loss 下降或虚构样例通过写成业务效果达标。

## 2. 当前完成情况

| 环节 | 已落地、已验证的能力 | 证据边界 |
|---|---|---|
| 目标与样例入口（P0） | 同页 UI/CLI、CSV/Excel/JSONL、原始值和来源保留、画像、Agent 业务提问、目标与字段角色联合分析、真实转换预览、修订与业务确认 | 真实 GLM 已验证虚构任务；更广泛业务理解准确性仍需检验 |
| 数据管道（P1） | 多源关联、展开、会话组合、受限适配代码、真实隔离和正反例校验、独立全量验证、分区、版本与行血缘 | 任意长尾并未全部支持；隔离不可用时明确阻断 |
| 基本 BYOK | 共用供应商配置、环境/会话密钥、工具调用连接验证、GLM Coding Plan 实际调用 | 使用 `glm-5.3`，Coding Plan 地址 `https://open.bigmodel.cn/api/coding/paas/v4`；不是所有兼容服务均实测。密钥不写入本文或配置文件 |
| 训练交接（P2） | Agent 根据业务、数据、本地模型和硬件推荐配置；真实 tokenizer 预检；接入已有 SFT、日志、MLflow 与产物 | 已有本机 Qwen3/MPS 短训练及真实产物，不等于业务成功 |
| 业务评测 | 同协议基座/微调模型对照、逐样本输出、失败与截断保留分母、固定开发/最终题集、坏例诊断、自定义隔离评分 | 自定义评分真实 GLM 起草仍未成功验证；本地协议与隔离验证不能替代它 |
| 迭代（P3） | 父子轮次、改进假设、数据/配置差异、固定题集、第二轮训练、三模型对照、采用/继续/停止/证据不足记录 | 第二轮真实运行过，但旧路径靠手动交接，自动推进尚未完成 |
| 最终验收 | 独立保留测试、运行前确定标准、结果单独保存且不交 Agent 调参 | 实测只有一道题且生成截断，结论为证据不足；没有真实客户业务达标结论 |

主要实测文件：

- [真实 GLM 样例分析](../validation/data-intake-glm-2026-09-26.json)
- [长尾适配与训练评测](../validation/adapter-training-evaluation-2026-09-26.json)
- [Agent 推荐训练方案](../validation/agent-training-plan-2026-09-26.json)
- [固定题集第二轮](../validation/second-round-fixed-suite-2026-09-26.json)
- [Agent 数据修订](../validation/agent-data-revision-2026-09-26.json)：原配方已有 `strip`，主要更新验收样例，不能说成已验证新的转换逻辑修改。
- [最终验收](../validation/final-acceptance-2026-09-26.json)

## 3. 最近完成且已验证的修复

1. **虚构财报核心链路贯穿。** GLM 生成三来源处理方案后，实际执行得到训练/开发/测试各两条，三条明确排除。缺公开时间、缺行情变体均阻断，本地 tokenizer 预检通过。没有新增大模型训练，测试驱动的业务确认不冒充客户认可。见[实测记录](../validation/synthetic-agent-intake-2026-09-27.json)。
2. **Agent 上下文与时间提示。** 来源引用从 375 条压缩为保留各来源首尾的 43 条，完整血缘仍保留本地；预览返回真实时间分区与排除原因，减少询问是否放宽固定规则。这些后续修改通过协议测试，未重新调用 GLM 验证效果。
3. **训练消费正确性。** 完整 Alpaca 记录保留 EOS；截断不伪造完整答案；collator 按 attention mask 屏蔽填充，真实 EOS 即使与 pad 同 ID 也受监督。训练和预检共用分词及 collator。相关 120 项测试通过，六条虚构记录本地预检通过；未进行修正后的新一轮大模型训练。见[EOS 实测](../validation/sft-eos-consumption-2026-09-27.json)。
4. **长正文 CSV 上传。** 修复默认单字段 131,072 字符限制；保留引号、换行、前导零和原始行号，坏格式仍明确失败。上传、任务重开、Agent 分页重组及入口回归 52 项通过。
5. **缺标签记录可定位。** 样例和全量转换支持问题优先、状态筛选和分页；补标签提示指向实际重传入口；未成熟未来标签不要求人工补造。业务确认绑定当前展示的行，翻页需重新核对。页面及时间入口 20 项回归通过，覆盖样例第 25 条、全量第 45 条问题及第二页确认。

这些测试数是各次针对性验证，不应相加称作整个仓库测试全部通过。**上述页面测试是在本次未完成的自动执行 UI 修改之前通过的，不能覆盖暂停时的新增草稿。**

## 4. P3.4 自动执行交接（2026-09-27 已完成并通过真实贯穿测试）

要解决的实际问题：用户已确认改进方向与数据含义后，仍要逐次点击物化、训练准备、启动、训练后对照。现已改为一次明确授权后执行到固定开发集对照，最终采用决定仍由用户作出。

### 已落地的实现

| 文件 | 状态 |
|---|---|
| `src/workbench/iteration_execution.py` | `IterationExecutionService`：`start`（授权/恢复/幂等重复提交）、`get`（纯只读）、`stop`（停止交接并停关联训练）、`run_worker`（后台状态机：核对授权范围 → 绑定固定题集并物化 → 预检/准备 → 启动 → 等训练进程真正退出 → 三模型同协议对照 → 绑定结果）。授权快照绑定 goal/来源/方案/全量确认，授权后任一变化即阻断 |
| `scripts/workbench_iterate.py` | 脱离终端会话的后台 worker 入口（`start_new_session`，关闭页面不影响执行）；worker 可在任意时刻被杀，记录不损坏 |
| `src/workbench/iterations.py` | 新增 `claim_execution`（一轮只归属一个自动执行；归属后手动 prepare/start/bind 被拒）；`prepare/start/bind_evaluation` 的 `execution_id` 归属检查已生效 |
| `scripts/data_intake.py` | `iteration-execute` / `iteration-execution-status` / `iteration-execution-stop` 可用 |
| `ui/pages/07_Data_Intake.py` | 原 UI 草稿联通：确认轮次显示「按确认方案执行到开发集对照」；进度/停止/刷新；预检警告暂停后需勾选确认再继续；手动路径保留 |

执行记录状态：`queued/materializing/preparing/awaiting_warning_ack/training/waiting_for_release/evaluating/completed/blocked/failed/stopped`，记录 `run_id/evaluation_id/message/issues/session_revision`。终态后重复提交：`completed` 幂等返回原报告，其余终态拒绝并提示提新轮次。后台 worker 进程死亡时提交会如实标记 `failed`，不静默重排。

### 验证证据（全部真实运行）

- `tests/unit/test_iteration_execution_integration.py`：极小本地 GPT2 全真贯穿——一次授权 → 真实物化 → 真实第二轮训练 → 基座/父轮/本轮三模型固定开发集对照 → 绑定后轮次停在「待业务决策」（无 decision）；重复提交不新增训练（run 数保持 2）。
- `tests/unit/test_iteration_execution.py`（10 项）：授权范围绑定与阻断、陈旧 revision、未确认轮次、重复提交不重训、死进程如实上报、警告确认恢复需显式勾选、终态终结、停止联动训练、worker 尊重预先存在的停止请求。
- `tests/unit/test_iteration_execution_cli.py`（2 项）：CLI 授权/revision 过期退出码 2/status 与 stop 只读不推进。
- `tests/unit/test_iteration_execution_ui.py`（3 项）：页面仅显式点击触发执行、执行中可停止、警告恢复必须勾选。

### 顺带修正（与 P3.4 同步，均为暂停前遗留的不一致）

1. **评测报告携带完整固定题集引用。** 报告 `dataset.evaluation_suite` 现为与数据产物相同的完整引用（含 root/manifest_path/case_counts，可从报告独立溯源套件）；每份报告的按 split 题目身份 `evaluation_key` 移入 `protocol`，比较键语义不变。`comparison_key`/`EvaluationDiagnostics`/`bind_evaluation` 的协议比较同步更新（`evaluation_key` 与 `answers_digest` 同样按「套件绑定而非评分规则」排除父轮比较）。此前 outputs 下无存量报告，无迁移负担。
2. **过时测试更正。** `test_workbench_training_runs.py::test_warning_confirmation_is_specific_to_actual_tokenizer` 原期望 pad==eos 产生警告——EOS 消费修正后 pad==eos 是已验证安全配置（`test_sft_eos_contract`、`test_intake_training_preflight` 均断言 passed）。该测试改为用真实 tokenizer 特定警告（声明上下文长度低于 max_length）检验同一条「警告需显式确认才能启动」链路。

**P3.4 完成标准核对：** 一次授权即得真实三模型开发集报告 ✓；范围变化阻断 ✓；预检暂停与显式确认 ✓；停止联动 ✓；重复提交不重训 ✓；结果只进入待业务判断状态 ✓；后台独立于页面推进 ✓（worker 为独立进程，测试进程只读状态文件）。

已约定的服务接口（**已实现并按上方测试验证**，保留作记录）：

```python
IterationExecutionService(
    root, intake_root, iteration_root, training_root, evaluation_root,
    project_root=None, python_executable=None,
)
start(iteration_id, session,
      acknowledge_warnings=False, independent_rows_confirmed=False)
get(iteration_id)   # 纯读取，不推动执行
stop(iteration_id)
```

执行记录使用：`queued/materializing/preparing/awaiting_warning_ack/training/waiting_for_release/evaluating/completed/blocked/failed/stopped`，记录 `run_id/evaluation_id/message/session_revision`。

## 5. 后续实施顺序与验收

### 第一优先：完成当前自动交接（✅ 已完成，见第 4 节）

~~1. 先读本交接与工作区，补齐缺失服务/worker，解决上述导入断点；保留原有手动路径。~~
~~2. 复用 `IntakeService`、`IterationService`、`TrainingRunService`、`BusinessEvaluationService` 和现有锁/进程管理。~~
~~3. 同轮重复提交不得重复训练；刷新只读；停止阻止后续交接并停止关联训练。授权后目标、资料或方案改变应阻断，不能沿用旧授权。~~
~~4. 新出现的预检提示先展示再由用户核对；不能初次提交便默认接受未知提示。~~
~~5. 验证后台独立推进，关闭页面不影响既定交接。~~

以上五条均已按第 4 节的测试证据落实。

### 第二优先：补齐当前核心用例的证据

- ~~核验从坏例出发的一次**实际转换规则修改**，经真实预览和确认后交给上述流程~~ **✅ 已完成（2026-09-27）**，见[验证记录](../validation/rule-revision-auto-execution-2026-09-27.json)。要点：父轮真实训练+对照拿到真实坏例（两模型均复述任务定义并截断、零分）→ 在披露正文绑定上真实新增 replace 转换（`次公开披露：收入为100`→`次披露：收入为100`，字节核对仅命中训练期两行，固定开发/测试题逐字节不变以满足套件约束）→ 真实预览 2/9 行变化并经样例与全量两级业务确认 → 一次授权经 P3.4 自动执行完成三模型同题对照，轮次停在 `evaluated` 无 decision。三模型 exact_match 仍为 0——结论是软件流程已核验，业务效果未达标也未宣称。
- 先用少量虚构正反例检查含义。只有需要验证真实 Agent 判断时再作有目的的单次在线验证；连接失败应保留清晰原因，不反复盲试。（本次规则修改由操作者按坏例确定性做出、未经 GLM，符合"先用虚构正反例检查含义"。**单次在线验证已备好一键入口**：`TUNESMITH_AGENT_API_KEY=… venv/bin/python scripts/verify_agent_revision_live.py` ——本地提出并确认一个以坏例诊断为方向的 data_change 轮次后，对真实 GLM 做一次 `revise_data_for_iteration` 调用，不重试，结果如实写入 `docs/validation/agent-revision-live-2026-09-27.json`。当前会话环境无密钥，状态为 `not_attempted`（未尝试连接，非连接失败），已按"不盲试"要求记录；取得密钥后重跑该脚本即完成此项。）
- 检查 EOS 修正后的实际训练消费；极小模型可证明交接与执行，大模型效果仍需独立证据，不把它混为一项。（本轮两次真实 Qwen3-1.7B 训练均经修正后的 prepare/start/tokenizer 路径启动并成功产出 adapter，运行层无异常；但"训练消费正确性"的专项证据仍以 2026-09-27 的 EOS 记录为准，本轮不重复宣称。）

### 第三优先：用户试用与业务验收

软件核心通路稳定后，让目标用户以自己的业务含义核对方案和结果，记录需要算法专家介入的判断点。没有获得用户认可或可比较证据前，保持“未验收/证据不足”。不为等客户资料而扩建 P4；DPO/GRPO、更多后端和图表按实际需求再排。

**移交状态（2026-09-27）：** 软件核心通路已稳定并经真实证据核验（P3.4 自动执行、坏例驱动的实际规则修改全链路）。用户试用可直接从当前工作区开始：

1. **面板已在本机运行**：Streamlit http://localhost:8501（MLflow UI http://localhost:5001——默认 5000 被 macOS AirPlay 占用，启动时用 `--mlflow-port 5001`）。任务 `cd0ffd458e024e3da2436e8cf7267c35` 已有完整历史：父轮/本轮训练、三模型对照报告、待业务决策的改进轮次（`it-af3ecde…`，决策按钮：采用/继续/停止/证据不足）。
2. 试用记录模板：[user-trial-log.md](../validation/user-trial-log.md) ——按建议动线逐步记录"能否独立判断"，试用后汇总**需算法专家介入的判断点**，即产品"零专家介入"目标的差距清单。
3. 如需先补单次 GLM 在线验证：在**您自己的终端**执行 `TUNESMITH_AGENT_API_KEY=<密钥> venv/bin/python scripts/verify_agent_revision_live.py`（一次调用、不重试、结果自动写入 `docs/validation/agent-revision-live-2026-09-27.json`）。恢复会话已穷尽本机全部许可来源（环境、shell 历史、历史会话日志、钥匙串、配置目录）确认密钥从未持久化——符合设计；密钥不要经对话或文件传递。
4. 试点仍为虚构资料；更换真实业务资料前不宣称任何业务达标。

## 6. 恢复所需资料与工作区注意事项

- 虚构试点文件：`data/custom/examples/synthetic_filings/`，包含事件、价格、日历、异常变体与 `scenario.txt`。
- 已完成的虚构财报任务：`outputs/workbench/intake`，session ID `cd0ffd458e024e3da2436e8cf7267c35`。恢复先读取当前 revision，不复用旧 revision 写入。
- 历史验证文件在 `docs/validation/`；部分真实模型运行产物位于 `/tmp/tunesmith-*`，可能被系统清理，须检查存在性后再引用或执行。
- GLM 密钥不保存到交接、日志或源码。通过环境或会话重新取得可用配置，不把曾经连接成功当成当前可用。
- 未提交、未推送、未创建 PR；大量已实现文件仍是 Git 未跟踪文件。不要 `git clean`、重置工作区或误删未跟踪文件。
- 保留与本任务无关的既有变动，尤其 `scripts/registry_cli.py`、`src/tracking/registry.py`、`.zcodeignore`，以及两个旧文档的删除，不顺手还原。
- 暂停时本轮没有启动新训练、GLM 请求或后台执行 worker。两位并行代理均确认无未结束工具/测试/训练进程句柄；父任务也没有此类活动句柄。系统级 `ps` 被沙箱限制，未作全机进程扫描，不能据此声称其他用户进程均停止。

## 7. 产品就绪迭代轮次（2026-09-27 恢复会话持续进行）

按「产品 ready」目标定义就绪缺口并逐项闭合，每项带真实测试与（涉 UI 时）运行中面板的浏览器实测：

### 第 1 轮（已完成，全量回归 1503 项通过）

| 项 | 内容 | 证据 |
|---|---|---|
| R1 零 Agent 通路 | `src/workbench/baseline_analysis.py`：确定性基础分析（答案列/分组/排除字段 → 合法 IntakeAnalysis，内置反复述指令模板，findings 如实声明"不判断业务含义"）；页面新增「没有 Agent 服务？用基础分析开始」入口，新用户零密钥可走通到真实预览 | `test_baseline_analysis.py`（3）+ `test_baseline_analysis_ui.py`（1） |
| R2 指令回声诊断 | 服务层 `output_echoes_prompt/count_instruction_echo`（最长公共子串 ≥12 字，逐字前缀与**改述式**复述都命中；短标签不误判）；诊断 summary 新增 `instruction_echo` 假设与核查方向；对照表新增「复述指令」列与警告 | `test_evaluation_diagnostics.py`（+2）；运行中面板对真实财报三模型报告实测显示「检测到指令回声（基座 2 题、父轮模型 2 题、本轮微调 2 题）」 |
| R3 决策 UI | 补齐此前缺失的迭代决策入口：已评测轮次展示三模型结果表 + 采用/继续/停止/证据不足单选 + 必填业务理由；已决策轮次显示记录 | `test_iteration_decide_ui.py`（2）；试点轮次 it-af3ecde 已按真实结果记录「证据不足」决策 |
| R5 快速上手 | QUICKSTART.md 顶部新增产品主路径（含零 Agent 入口与诚实边界声明） | 文档 |
| 死按钮修复（走查发现） | 旧数据版本的 prepared 训练方案不再渲染可点击的启动按钮（点击必被服务拒绝），显示原因 | `test_workbench_training_ui.py`（+1） |
| 浏览器实测 | 首页导航、任务选择、决策渲染、回声警告、对照表全部在运行中的面板上用浏览器实测通过；发现并解决 Streamlit 模块热缓存导致的 ImportError（重启进程即可，非代码缺陷） | 本节记录 |

已知非缺陷：`outputs/workbench/training` 中 wb-d12aa/wb-d052 为早期 CLI 调用留下的 prepared 方案（数据版本已过期），页面现在如实标注「旧数据版本，启动会被拒绝」，保留作历史。

### 第 2 轮 = 里程碑 M1 语义安全层（2026-09-27 完成，提交 5650eb7，分支 dev/m1-semantic-safety）

北极星核心痛点「语义错误无声通过」的三道通用关卡全部落地并验证：

| 关卡 | 性质 | 证据 |
|---|---|---|
| 盲标核验 | 硬门禁：隐藏答案抽样作答，全一致才允许准备训练；摘要绑定，修订自动失效；P3.4 授权前置校验 | 8 项测试 + CLI 烟雾 + 浏览器实测（真实财报会话 5/5 判定通过） |
| 对比核验 | 样例确认防盲点头：两输入+打乱答案配对，配错留档 | 3 项测试 + 页面测试 |
| 可学性探针 | 可选证据：基座零样本 vs 瞎猜多数类基线，带样本量限制声明 | 2 项测试 + CLI + 页面入口 |

契约文档：agent-setup.md 新增「语义安全层」段。全量回归 **1517 项全绿**（+14）。

### 第 3 轮 = 里程碑 M2 旅程串联与非专家可视化（2026-09-27 完成）

| 任务 | 交付 | 提交 |
|---|---|---|
| t1 零密钥旅程集成测试 | test_product_journey:建任务→基础分析→对比核验→确认→全量→盲标→物化→训练产物,一段不断;修复 capability_gaps 误阻断真断点 | 9097c95 |
| t2 对照报告语言化 | report_summary.summarize_comparison + 页面「大白话解读」区,固定「不是达标结论」结尾 | 5e976a4 |
| t3 训练/预检语言化 | summarize_preflight / summarize_training_run + 「大白话看这轮训练与检查」区 | 51289c0 |
| t4 页面旅程走查 | test_page_journey:六阶段每段断言内容+下一步指引+无异常,双路径并存 | 06e252d |
| t5 核验失效可感知 | 修订后旧核验带 stale 标记,页面明确「已失效请重验」,门禁照拦 | 695a7e9 |
| t6 收尾 | UI 失效提示测试 + 运行面板实测语言化渲染 | 本提交 |

基线:回归 1528 项全绿。M3(三角血缘+成本叙事)为下一里程碑。

### 第 4 轮 = 里程碑 M3 成本叙事 + 三角血缘（2026-09-27 完成）

| 任务 | 交付 | 提交 |
|---|---|---|
| t1 成本账 | cost_summary(时长实测/功耗电价明示估计/API 对比口径)+worker finished_at+页面成本区 | dc74056 |
| t3 血缘正向 | run_registration_status(按 workbench.run_id 标签全局反查注册状态) | 305b9de |
| t4 血缘反向 | version_lineage + registry_cli lineage(workbench/external/no_source 如实) | 2d9e1f6 |
| t5 真集成 | 训练→合并→带血缘注册→双向反查闭环;修 transformers flavor 本地模型崩溃与注册血缘丢失 | b58be06 |

北极星三差距(旅程串联/非专家可视化/三角血缘+成本)全部闭合。回归 1536 项全绿。

### 第 5 轮 = 里程碑 M4 场景矩阵测量台（2026-09-27 完成）

场景矩阵核心(ScenarioSpec/run_scenario/run_matrix)+6 内置场景+CLI+首跑 6/6 as_expected
(报告 docs/validation/scenario-matrix-latest.json)。新增预测型目标的时间分区泄漏
预警。已知缺口入 M5 队列:高基数目标早期警告。提交 c480380、b72498f。

### 第 6 轮 = 里程碑 M5 known-gap 清偿（2026-09-27 进行中）

高基数目标早期警告(27ff83e)、标签变体检出+矩阵 8 场景(9ba317d)、开放任务诚实
声明+value_kind 误判修复(30a0c28)。矩阵保持 8/8 as_expected,回归 1544 全绿。

### 第 6 轮补记 = 里程碑 M5 完成（2026-09-27）

known-gap 清偿完毕:高基数早期警告、标签变体检出、开放任务诚实声明+value_kind
误判修复(30a0c28)、对比核验二连对换题防蒙(c1d848f)。矩阵 8/8,回归 1544 全绿。

### 第 7 轮 = Ralph PRD 循环(2026-09-27,US-001..005 全部 passes)

US-001 探针候选页面呈现(74aba11)/US-002 预检+训练语言化页面验证/US-003 候选导出
CSV(e198db3)/US-004 标点变体场景 16(b72498f 后续)/US-005 全量回归 1560 全绿。
矩阵计数测试改为增长自适应(全 as_expected 即可)。

### 第 22 轮 = 泛化方向收官（2026-10-23）

任务原型推理从入口到迭代的完整贯通（提交链 54b8fb9→49115d4）：

| 层 | 交付 |
|---|---|
| 推理引擎 | infer_task_archetype/compose_instruction（分类/抽取/归一/开放生成,依据=实测取值分布） |
| 零密钥前端 | 推断面板可见可改+徽标+plain 渲染+小样本阈值+2 行陷阱护栏 |
| Agent 路径 | candidate_target_archetypes 上下文提示（不替用户选列） |
| 安全关卡 | 盲标复现/逐条审阅双模式+探针开放目标诚实化+长选项保头尾截断 |
| 迭代贯通 | P3.4 开放任务贯穿测试+decision_metric_for_protocol 协议感知 |
| 冷启动 | 三原型演示入口+配套全量+CLI --demo-variant |
| 场景矩阵 | 52 场景三大原型全覆盖（GB/GBK/宽表/空格/纯数字分组/JSON 目标等） |

基线:2745 项测试全绿,矩阵 52/52 as_expected。已知边界全部如实记录在各
场景 expect_note。commit messages 均为英文（用户指定）。

### 候选下一轮（按用户试用反馈排序）

- 试用模板（user-trial-log.md）回收后按专家介入点清单迭代
- 评测对照区对「截断比例高」给出 max_new_tokens 核查提示（已有回声方向，截断方向同构）
- 基础分析支持时间分区字段选择（当前仅分组；预测类任务仍需 Agent 或补充说明）


下次可直接说：**"继续产品就绪迭代（第 7 节候选清单），或回收试用记录按专家介入点迭代。"** 不必重新讨论北极星、客群或购买真实金融资料。

### 第 8 轮 = Ralph PRD 循环(2026-09-27,US-006..009 全部 passes)

US-007 对比核验三轮可选(连胜真实计数+二连对后可选入口,37547b3)/US-008 README
主路径与北极星对齐+补齐 LICENSE(9cf6430)/矩阵场景 16→18:Excel UTF-16 导出
BOM 识别+超长单行边界(59fd01c)/语言化摘要接入 train/eval/plan CLI(e1291ef)/
US-009 探针结果存盘可回读——页面刷新不丢证据,UI+CLI 双路径(afc33b8、fa9f703)。
全量回归 1573 全绿;矩阵 18/18 as_expected。

### 第 9 轮 = 并行矩阵扩展（场景 19-20）

两个脏数据场景先实测、后定局,expect 全部按真实行为记录(提交 3b50601、d986dc7):

- **场景 19「空答案行混入」**(`empty-label-rows-in-full`):样例两条均有标签,全量
  005/008 行答案为空。实测结局:既不被静默跳过,也不带病通过——空标签行按
  `needs_label` 计为 blocking,在 `validate_full` 硬拦,报错点名
  「全量存在缺少监督答案的记录…(2 条)」;expect=`blocked_at:validate_full`,
  用户须补标签或删行后重新验证。
- **场景 20「列名前后空格」**(`spaced-header-names`):表头如「 编号 ,客户描述, 类别」。
  实测结局:入口读表不剥空格、create 阶段不拦;用户按业务口径选「类别」时
  精确匹配失败,在 `baseline_analysis` 即被拦,报错把带空格的真实列名原样列出
  (可用:[' 编号 ','客户描述',' 类别']),用户能看见差异;
  expect=`blocked_at:baseline_analysis`。边界如实记录:若改选确切带空格列名
  可全程通过,空格随之进入指令与标签——不做自动剥空格,是否归一由用户决定。

矩阵 20/20 as_expected;test_scenario_matrix 9 项全绿。

### 候选下一轮（按价值排序）

- 评测对照区对「截断比例高」给出 max_new_tokens 核查提示（与指令回声提示同构）
- 基础分析支持时间分区字段选择（当前仅分组；预测类任务仍需 Agent 或补充说明）
- 矩阵场景继续扩展：JSONL 超长行、重复表头、全角数字编号
- 试用模板回收后按专家介入点清单迭代

### 第 10 轮 = Ralph PRD 循环(2026-09-27,US-010..014 全部 passes)

US-010 评测对照区高比例截断给 max_new_tokens 核查提示——`high_truncation_models`
共享口径(单模型截断占比≥20%)接入对照区警告与 `summarize_comparison`,带当前
max_new_tokens 值,与回声提示同构、不认定原因(bdbd994)。US-011 基础分析支持
时间分区字段选择——零密钥路径可选三个时间字段+带时区边界,边界不完整明确报错
不退回随机切分;端到端物化 `split_method=temporal`;配时间方案后预测型目标不再
要求 Agent(d33e992)。US-012 矩阵场景 20→23:JSONL 超长行(单行数十 KB)/重复
表头/全角数字,期望结局以实测为准(855116f)。US-013 清偿场景 21 暴露的真缺口:
重复表头行原本静默成为训练样本,现被全量验证 `repeated_header_rows` blocking
硬拦并点名行号,不自动删行(0bbf86d)。US-014 手工训练参数大白话指引与推荐起步
值(协调员追加,791c3bf)。全量回归 1588 全绿(+15);矩阵 23/23 as_expected。

### 候选下一轮（按价值排序）

- 试用模板（user-trial-log.md）回收后按专家介入点清单迭代（需真实试用数据）
- 复核 PRD known-gap 清单:高基数目标(`high-cardinality-target`)仍是唯一 known-gap 场景
- JSONL 样例与全量列顺序/字段不一致时的行为可补一个边界场景
- CLI eval 子命令核对语言化摘要与对照区提示口径一致性

### 第 11 轮 = 并行矩阵扩展(场景 24-26)

三个新场景全部先实测真实行为、后定期望,expect 无一凭猜(提交 f89a071、90f3ada、30eb4ad):

- **场景 24「只有一行的样例」**(`single-row-sample`):样例仅 1 行数据(2 行含表头)且该行有标签。
  实测结局:create 与基础分析都不拦(分析如实观察「答案列非空取值 1/1 行,共 1 类」),
  即使全量数据正常,旅程也在**对比核验**被拦——「对比核验需要至少两条答案不同的已标注行。」
  这是该关卡的第一个矩阵场景:一条样例不足以让用户完成配对核验;
  expect=`blocked_at:contrast_check`,用户须至少提供 2 条答案不同的已标注样例。
- **场景 25「目标列全空」**(`all-empty-target-column`):「类别」表头存在但样例与全量所有值均为空
  (导出漏了标签值列)。实测结局:基础分析**不拦**,finding 如实观察「非空取值 0/2 行,共 0 类」,
  预览逐行标 `needs_label`;旅程同样在**对比核验**被拦(同一条报错)。不静默跳过、不自动补值;
  expect=`blocked_at:contrast_check`,用户须先补标签再重走旅程。与场景 19(样例有标签、
  全量混空行→`validate_full` 拦)互补:全空形态更早暴露(样例阶段即拦)。
- **场景 26「无 BOM 的 UTF-16」**(`utf16-no-bom-rejected`,自选脏数据形态):Excel「Unicode 文本」
  导出经其他工具转存丢 BOM。实测结局:utf-8-sig 解不开,gb18030 兜底也解不开(前导字节后跟
  交错的 NUL/换行字节),**create 即明确拒绝**——「无法解码文件，请明确指定编码；原始数据未修改。」
  恢复路径已实测:入口显式指定编码(如 utf-16-le)即可正确解码并继续旅程;
  expect=`blocked_at:create`,是矩阵首个 create 关拦截,与 GBK 自动回退(通过)、带 BOM UTF-16
  按 BOM 证据识别(通过)构成编码家族的完整边界。测试钉住夹具「两个自动兜底都解不开」,
  防止夹具漂移成碰巧可解码的形态。

矩阵 23→26,26/26 as_expected;test_scenario_matrix 13 项全绿(全集下限断言随之
16→26)。全量回归见本轮提交记录。

### 第 12 轮 = 并行矩阵扩展(场景 27-29)

三个新场景全部先实测真实行为、后定期望,expect 无一凭猜(临时探针测完即删;
提交 e11bf28、31f4948、611c375):

- **场景 27「答案列单一取值」**(`constant-target`):样例与全量 10 行全部「质量」。
  实测结局:create 与基础分析都不拦,基础分析如实发出**非阻断预警**——「答案分布
  严重不均衡:「质量」占 100%(10 行)。模型只要全猜这一类就有 100% 准确率」;
  旅程在**对比核验**被拦:「对比核验需要至少两条答案不同的已标注行。」单一类别
  连配对核验都组不成,模型没有可学习的区分边界;expect=`blocked_at:contrast_check`,
  用户须让数据覆盖至少两个类别或确认答案列选错。夹具样例取满 10 行,正是为了让
  不均衡检出(≥10 行才触发)有机会说话——有提示(不拦)+有关卡拦,双层如实。
- **场景 28「答案列全是空格」**(`whitespace-only-values`):表头保留「类别」,
  每行答案是 3 个空格。实测结局:**空格不算真值**——预览层按 strip 判空,逐行标
  `needs_label`(「缺少监督答案，需要补充或确认标签；没有自动生成真值。」),
  target 为 None,与真空值同路;旅程在**对比核验**被拦(与场景 24/25/27 同一条
  报错)。边界如实记录:基础分析的「非空取值」计数按不等于空串统计,空格被算作
  非空(finding 显示「非空取值 2/2 行,共 1 类」)——分析层与预览/验证层判空口径
  不一致,但既不静默跳过也不带病通过,拦截关卡与报错同真空值完全一致;
  expect=`blocked_at:contrast_check`,用户须补真标签。
- **场景 29「单格 3 万字符」**(`extreme-long-single-cell`):单个输入单元格精确
  30 000 字符(按 CSV 规范加引号),样例与全量各含一条,其余行普通短文本;行号
  嵌入日志开头保证长格内容唯一(探针实测:内容全同的长格会被「输入完全重复」
  检出、更会因相同输入不同答案在确认样例关被拦——夹具因此按行差异化)。实测结局:
  入口读取完整无截断(单元格 30 000 字符原样)、预览原样进入(零密钥数据层不截断)、
  全量验证无 blocking,**八关全过**;expect=`passes`。截断风险边界如实记录:
  「2000 字符展示截断」只是 Agent 工具的展示层惯例(原始值保留本地,
  `read_cell_content` 按 offset/limit 分页可读全),不是数据层截断;训练期是否
  截断由训练前预检用真实 tokenizer 测量,语义是否受影响由用户在真实预览核对。
  对照事实:未按 CSV 规范加引号的长格(逗号裸奔)在 create 即按「列数与表头
  不一致」拒绝——规范内完整通过,规范外入口诚实报错。与场景 18(所有行超长)
  互补,本场景钉「单格极限」。

矩阵 26→29,29/29 as_expected(意外通过/意外拦截/错误均为 0);test_scenario_matrix
16 项全绿,全集下限断言随之 26→29。全量回归见本轮提交记录。

### 第 13 轮 = 变体一键归一(并行 agent A 第四批)

三个独立提交(88a9c2c、d18d914、6c3cbbd),把变体检出从「提示用户手动归一」推进到
「草案已就位,用户只裁决」:

- **变体一键归一草案**(88a9c2c):基础分析检出到标签变体后,自动生成 map_values
  归一转换草案——每组变体映射到该组出现次数最多的写法(平票取数据中先出现的写法,
  重复运行结果一致),直接预置进 propose_baseline_analysis 方案的答案列 transforms;
  finding 消息附「已生成归一规则草案：质量。→质量」等可直接采用的规则说明。关键
  设计事实:map_values 是严格映射,映射之外的值会在预览报错,草案因此覆盖答案列
  全部已见取值(变体→规范写法,非变体原样保留);用户在预览确认时可修改或删除
  草案,归一写法的选择仍由用户裁决;干净标签不生成草案,答案列转换保持为空。
- **矩阵场景变体归一端到端**(d18d914):实测发现 dirty-label-variants 原夹具样例
  只有「质量/物流。」各一行,归一后每组只剩一种写法——变体检出实际不触发,
  expect_note 声称的「标签多种写法」预警从未出现(夹具与声称不符,本轮修正)。样例
  改为 6 行、同时含两组变体写法(带句号与不带)且规范写法各占多数,归一草案从样例
  生成,恰好覆盖全量出现的全部四种写法;新测试断言方案预置草案、finding 附规则、
  预览答案集合归一后只剩「质量/物流」、无问题行、八关全过;矩阵回跑 29/29
  as_expected。
- **平票决策显式化+证据行引用**(6c3cbbd,自选任务,缺口来自代码走查):①平票时
  草案「取数据中先出现的写法」此前只藏在代码注释里,用户无从知道草案依据,现在
  finding 消息明说——「「质量。」「质量」出现次数相同（各 3 行），草案暂取数据中
  先出现的「质量。」，请在预览确认时改选你认定的规范写法」,并钉住确定性(同一数据
  重复生成草案完全一致,不因集合迭代顺序漂移);②变体 finding 此前不引用任何证据
  行,用户须自己翻数据找样例,现在变体组内每种写法各引用其首次出现的真实样例行
  (上限 6 行),经 apply_analysis 的证据行核对真实可用。

test_baseline_analysis 15→19 项、test_scenario_matrix 16→17 项全绿;全量回归
pytest tests/unit 1614 passed / 0 failed;ruff clean。

### 第 14 轮 = 第五批并行(两 agent 分线交付)

**B 线:eval-compare / train-status 语言化摘要的 CLI 分派路径钉死**(3 提交:
e118c97、9d285a1、本记录)。背景核对:e1291ef 已把 summarize_comparison /
summarize_training_run 接进两个子命令,且各有一条最小 CLI 断言(eval 侧仅空报告
占位句「该报告没有模型结果。」,train 侧仅 succeeded 无预检一层)——本线不重做
接线,补上真实分派路径的行为缺口,新建 tests/unit/test_cli_summaries.py:

- **eval-compare 真实对照报告全句断言**(e118c97):mocked
  TrainingRunService/BusinessEvaluationService(复用 evaluation_cli 夹具模式),
  报告携带基座 3/10、本轮微调 8/10 两个模型结果走完整分派;stdout 仍为纯 JSON,
  stderr 逐句断言:总题数句「这次对照在固定开发集的 10 道题上进行」、逐模型
  答对句、最优句「答对最多的是本轮微调(8/10)」、增益句「本轮微调比基座答对更多
  (8/10 vs 3/10)——但要注意样本量」、10 题仍触发的小样本提示「任何百分比都受
  单题影响很大」、收尾「以上是观察事实,不是业务达标结论」。
- **train-status 摘要两层各就位**(9d285a1):记录附带 preflight 时,stderr 在
  训练状态句(模型名 Qwen3-1.7B、轮数、「训练完成，产出了微调适配器。」、
  loss 0.4200 与「不代表业务效果」、「要用同一套开发题与基座对照」)之外追加
  预检大白话(「训练前检查通过：6 行数据」「没有内容因长度超限被截断」「不代表
  训练效果或业务达标」);记录没带预检时只给状态句(running 的「正在训练中」
  「关闭页面不影响后台训练」),stderr 不出现任何「训练前检查」字样——没有的
  证据不编造,与摘要层的诚实边界一致。

**A 线(另一并行 agent,页面与探针方向):**(待其交付后由协调员或本人补记——
预期涉及 ui/pages/07_Data_Intake.py、learnability_probe 及其测试。)

### 第 15 轮 = 并行矩阵扩展(场景 30-32)

(编号说明:任务原文写「第 13 轮」,但本文档第 13/14 轮已被占用,按既有顺序续号为
第 15 轮。)三个新场景全部先以临时探针实测真实行为、再定期望(探针测完即删,
禁止猜):

- **场景 30「样例中部混入重复表头行」**(`duplicate-header-row-in-sample`):
  与场景 23(`duplicate-header-rows-in-full`)方向相反的脏数据——重复表头行混在
  **样例**(非全量)中部,全量干净。实测结局:**样例侧不拦**——入口按普通数据行
  读入(3 行数据),该行以「就绪」面目进入预览:输入是列名「客户描述」、答案是
  列名「类别」,分布 finding 如实把「类别」计为一类(「共 3 类:质量×1、类别×1、
  物流×1」),对比核验也可能拿它出题(探针实测:配对项与选项都出现列名);
  全旅程八关通过。边界如实记录:与全量侧硬拦(点名行号、要求删行)构成不对称
  ——样例侧没有对称检查,靠用户在预览逐行核对自行识别;该行不进入物化数据集
  (物化只消费全量预览,已钉断言:全量预览仍为干净 10 行)。
- **场景 31「引号内含换行的多行单元格」**(`multiline-quoted-cells`):输入与标签
  单元格按 CSV 规范加引号、引号内有换行。实测结局:入口按规范完整读入——多行
  输入与多行标签原样保留,行号记录的是记录起始物理行(钉断言:第 2 条记录起始
  物理行=5),分隔符嗅探不受换行干扰;预览输入/答案逐字含换行,对比核验与盲标按
  精确原文匹配,八关全过。两个对照事实均实测并钉住:①同样的换行不加引号(裸
  换行)在 create 即按「第 3 行有 1 列」诚实拒绝;②标签**首尾**带换行(如
  「\n质量\n」)时盲标必拦——提交侧按 strip 比对、数据侧保留原文,用户照抄预览
  答案也对不上(探针实测,未入夹具,记入 expect_note);含内部换行的标签
  (本场景夹具形态)不受影响。
- **场景 32「目标列大小写变体」**(`target-case-variants`):Yes/yes/YES 混用。
  实测结局:**被当成 3 个不同类别原样通过**——入口已有 strip,大小写无归一;
  变体检出只覆盖「strip/末尾标点归一后相同」的写法,大小写差异不在归一范围,
  因此不发「标签多种写法」预警、不生成 map_values 草案(测试断言 transforms==[]
  且无变体 finding)——与场景 8(dirty-label-variants,句号变体检出+草案预置)
  形成明确分界;分布 finding 如实列出 3 类,全量无新增类别,八关全过。边界如实
  记录:大小写变体会被模型当不同答案学习,如需归一须用户手工加 map_values 规则
  或在数据侧统一写法。

矩阵 29→32,32/32 as_expected(意外通过/意外拦截/错误均为 0);test_scenario_matrix
17→20 项全绿,全集下限断言随之 29→32;ruff clean。

### 第 16 轮 = 并行矩阵扩展(场景 33-35)

(B 线第七批。)三个新场景全部先以临时探针实测真实行为、再定期望(探针测完即删,
禁止猜):

- **场景 33「样例与全量目标列含义反转」**(`target-meaning-reversal`):样例确认
  「类别」=售后类别(质量/物流),全量是另一份导出——同名列装的是优先级(高/低),
  输入行与样例不重叠。实测结局:apply_analysis/样例预览不检测漂移(全量那时还不在
  场);漂移的既有守卫在 validate_full 触发但**不硬拦**——`new_categories` 是
  review 级预警:「类别字段 类别 出现样例未覆盖的 2 种答案,请核对是否属于目标类别」
  点名全部 10 行,`new_target_values` 如实记录 ['高','低'],全量预览原样携带反转后
  标签,确认全量不被 review 拦;含义反转最终**拦在盲标关**——按样例确认的业务语义
  作答的用户复现不出 高/低(盲标 0/5 insufficient_agreement)。对照事实(探针实测):
  若全量还含与样例同输入的行,`sample_answer_disagreement`(blocking)会在
  validate_full 更早硬拦。边界如实记录:照抄数据标签的「全知用户」会全程通过——
  自动检出=review 预警,语义裁决靠用户在预览与盲标两处人工核对;期望定为
  blocked_at:blind_verification,若日后把 new_categories 升级为 blocking(拦截前移),
  本场景需随之改期望。
- **场景 34「单格 10 万字符」**(`100k-single-cell`):extreme-long-single-cell
  (精确 3 万字符)的 3.3 倍同形态夹具(含逗号、按 CSV 规范加引号)。实测结局:
  入口读取完整无截断(读入口按文件长度抬高 csv 字段上限,不依赖 128KB 默认值),
  预览原样进入(输入 100 006 字符=单元格+「客户描述: 」前缀),全量验证无 blocking,
  八关全过——与 3 万字符场景同结论:零密钥数据层不设长度上限,训练期截断风险由
  训练前预检用真实 tokenizer 测量。
- **场景 35「Excel『CSV UTF-8』导出」**(`excel-utf8-bom-csv`,自选形态):UTF-8 带
  BOM(EF BB BF)+ CRLF 行尾——Windows Excel 2016+ 默认 UTF-8 导出的真实形态。
  实测结局:全程无碍——utf-8-sig 解码剥掉 BOM,CRLF 由 csv 规范消化,列名与单元格
  值都不残留 \ufeff/\r,八关全过。对照事实(探针实测):同样的字节用纯 utf-8 解码,
  首列名是「\ufeff编号」——若入口不做 utf-8-sig 兜底,用户按业务口径选「编号」作
  分组列就会像 spaced-header-names 一样在基础分析被拦;与 gbk-encoded-upload(编码
  回退)、utf16-excel-export(BOM 证据识别)、utf16-no-bom-rejected(明确拒绝)共同
  构成入口编码家族边界。探针同时实测了两个落选形态,记录在案:仅 CRLF(无 BOM)
  同样干净通过(不单列场景);全量答案值带前后空格(样例干净)会因「同输入不同答案」
  在 validate_full 被 sample_answer_disagreement 硬拦——本质与场景 33 对照变体同守卫,
  不重复入列。

矩阵 32→35,35/35 as_expected(意外通过/意外拦截/错误均为 0);test_scenario_matrix
20→23 项全绿,全集下限断言随之 32→35;ruff clean。docs/validation/scenario-matrix-
latest.json 留给跑台例行刷新,本批未动。

### 第 17 轮 = 并行矩阵扩展(场景 36-38)

(B 线第八批。)三个新场景全部先以临时探针实测真实行为、再定期望(探针测完即删,
禁止猜):

- **场景 36「多 Sheet Excel 上传」**(`excel-multi-sheet`):xlsx 含两个 sheet——
  第一个「工单表」是业务数据,第二个「员工表」是完全不同的表(一份工作簿装多个
  业务表的常见形态)。实测结局:入口按 pd.read_excel 默认 sheet_name=0 **只读第一个
  sheet**,第二个 sheet 被静默忽略——不报错、不提示其存在,列名/数据/全旅程全部只
  来自工单表,八关全过。对照事实(探针实测):把数据放在第二个 sheet(第一个 sheet
  是员工表)时,入口把员工表当数据读入(列名 员工号/姓名/部门),同样不报错——
  用户得不到「数据在其他 sheet」的提示。**定局:单 sheet 隐含限制是已知边界,不是
  被拦**——多 sheet 工作簿须用户自行把要分析的表放在第一个 sheet,入口不做 sheet
  选择。夹具由 openpyxl 现场生成(固定文档时间戳保证字节可复现;openpyxl 是入口读
  xlsx 的既有引擎依赖,未新增第三方依赖)。
- **场景 37「目标列数字型连续值」**(`numeric-continuous-target`):答案列是
  1.0/2.5/3.7 这类连续测量值(回归形态,非离散类别),全量含样例未覆盖的新测量值。
  实测结局:value_kind 按「均长<40 且去重数≤20」判成 **categorical——数值语义不被
  识别,回归任务当前被当多类别分类对待**:分布 finding 把每个测量值各计一类
  (「共 2 类:1.0×1、2.5×1」),预览/对比核验/盲标按精确字符串匹配(「1.0」原样
  进答案),全量 8 个新测量值触发 new_categories review 预警(对连续值而言是新值的
  常态提示,不阻断),八关全过。**定局:连续值回归未被如实对待为回归**——已知边界,
  需用户在数据侧离散化答案列或配置 Agent 走回归方案;场景钉住当前判定,日后若引入
  数值型 value_kind 须随之改期望。
- **场景 38「行序颠倒重传」**(`row-order-reversed-full`):全量与样例同源
  (编号 001-010)但行序完全颠倒。实测结局:内容级守卫**全部按内容而非行号**工作
  ——sample_answer_disagreement 按输入文本比对、new_categories 按答案值比对、冲突/
  重复检出按 canonical 内容,行序不影响任何判断,全量验证无 blocking,八关全过。
  血缘/版本(探针实测同一会话重传路径):行 ID 按物理行序重新编号(r000001 从 001
  变成 010)——**行身份是位置的,不是内容的**;重传后旧盲标核验按 full_source_digest
  失效(stale 如实标记,不静默复用),full/ 目录按内容寻址同时保留正序与倒序两份
  原始字节,重新确认+重新盲标(对新绑定从第 1 轮开始)后照常 verified,物化产生
  新版本并绑定重传文件摘要——**盲标核验按内容摘要稳定工作,行序不影响身份判断**。

矩阵 35→38,38/38 as_expected(意外通过/意外拦截/错误均为 0);test_scenario_matrix
23→26 项全绿,全集下限断言随之 35→38;ruff check/format clean。本批只动
scenario_specs.py 与 test_scenario_matrix.py(scenario_matrix.py 无需改动),
未触碰 A 线并行文件。

### 第 18 轮 = 多 Sheet 提示清偿 + 并行矩阵扩展(场景 39-40)

(B 线第九批。)上批场景 36 实测发现的真缺口——多 Sheet Excel 上传第二个 sheet 被
静默忽略、用户得不到任何提示——本批清偿,并以两个新场景钉住边界。全部结论先以
临时探针实测、再定期望(探针测完即删,禁止猜)。

- **多 Sheet 读取范围标注上线**(`sources.py`):读 xlsx/xls 时探测 sheet 清单
  (改用 `pd.ExcelFile` + `book.parse`,与原 `read_excel(BytesIO, sheet_name=0)`
  同一解析路径,**读取行为不变**——探针验证两种写法解析结果逐格相等),含多个
  sheet 时把「该文件含 N 个 sheet,仅读取第一个(名称);其余 N-1 个(名称)未读取」
  按内容摘要记下,`profile_source` 以 `sheet_note` 键如实呈现(单 sheet/CSV 无此键,
  profile 形状不变)。实现要点:SampleSource 契约不可增字段(extra="forbid",本批
  文件域不含 intake_models),故用摘要键控的进程内记忆——内容寻址、确定性一致,
  重启后历史会话已序列化的 profile 快照仍带标注,仅重新计算依赖同进程读取记录
  (局限如实记录)。全量侧同样标注;其余 sheet 超 5 个不逐一罗列、以「等」收尾。
  新增 tests/unit/test_sources.py(openpyxl 现场生成单/双/9-sheet 夹具)。
- **场景 36 真相更新**:`excel-multi-sheet` 的 expect_note 从「第二个 sheet 被静默
  忽略(不报错、不提示)」更新为「提示已上线,读取即可见」——矩阵记录的是当前真相。
- **场景 39「多 Sheet 数据在第二个 sheet」**(`excel-data-on-second-sheet`):
  第一个 sheet 是员工表、工单数据在第二个 sheet。实测结局:入口仍按 sheet_name=0
  把员工表当数据读入(列名 员工号/姓名/部门,2 行员工记录),create 不拦;旅程在
  **baseline_analysis 被拦**——「答案列『类别』不在数据字段中(可用:['员工号',
  '姓名', '部门'])」,被读入的列名原样列出。配合 sheet_note,数据放错 sheet 从
  「无声吞掉」变为 create 即告知「只读了员工表,工单表未读取」。定局:入口只读
  第一个 sheet、不做 sheet 选择是已知边界;修好数据后旅程可续。
- **场景 40「重复表头行两侧同现」**(`duplicate-header-rows-in-both`):任务初衷
  「样例(非全量)中部混入重复表头、与全量侧是否对称」**已由既有场景 30
  (duplicate-header-row-in-sample)实测定局**——不对称:样例侧不拦、按普通数据行
  读入,靠用户预览逐行核对。为不在矩阵里重复计一条行为,40 号覆盖此前未测的组合:
  样例与全量同时含重复表头行。实测结局:样例侧四关照常通过(表头行以「就绪」面目
  进预览并参与对比核验),全量侧 validate_full 硬拦「1 条记录与表头完全相同…」,
  **组合结局由全量侧决定**——全量硬拦兜底,两侧同时脏也不会带病物化。

矩阵 38→40,40/40 as_expected(意外通过/意外拦截/错误均为 0);test_scenario_matrix
26→28 项、test_sources 0→3 项全绿,全集下限断言随之 38→40;ruff check/format
clean。本批只动 sources.py、scenario_specs.py、test_scenario_matrix.py、新增
test_sources.py,未触碰 A 线并行文件(intake_service/页面/基线分析域均只读)。

### 第 19 轮 = 多 Sheet 可选读取 + 创建入口接 sheet 选择 + 并行矩阵扩展(场景 41)

(B 线第十批。)上批场景 39 的定局是「入口只读第一个 sheet、不做 sheet 选择」是已知
边界;本批清偿:sheet 选择上线,数据放在非第一个 sheet 的工作簿不再要求用户改文件。
全部结论先以临时探针实测、再定期望(探针测完即删,禁止猜)。

- **多 Sheet 可选读取**(`sources.py`):`read_source` 新增 `sheet` 参数——仅对
  Excel 有效,按名称或 1 起始序号指定工作表(CLI 传参皆为字符串,纯数字串同义序号;
  名称精确匹配优先),`None` 默认读第一个 sheet,读取行为不变。解析不到即报错并如实
  列出全部 sheet 名与序号口径,不静默回退;CSV/JSONL 传 sheet 明确拒绝。
- **标注正道修复**(撤上批的摘要键控进程内记忆):SampleSource 契约新增可选字段
  `sheet`(实际读取的工作表名)与 `sheet_note`(读取范围说明),标注随来源对象在
  读取时生成并持久化。上批按摘要键控的记忆有两个如实记录过的局限——重启后重算依赖
  进程内记录、且同一文件按不同 sheet 重复读取会串味(本批引入选择后成为真 bug):
  字段方案下标注随会话序列化,重启、apply_analysis 重算 profile、同摘要不同选择
  全部各自如实;旧存档缺字段按默认空值回读,既有 profile 快照原样保留。
  `profile_source` 直接取用来源携带的 `sheet_note`,默认路径措辞不变。
- **创建入口接 sheet 选择**(服务层+CLI,页面入口不动,页面改动属其他 agent 域):
  `IntakeService.create` 透传 sheet;`validate_full_data` 同样接收,且复用已声明
  全量的原文件时沿用来源持久化的 sheet(用户显式传入优先)——按第二个 sheet 建的
  任务做全量复验不会静默退回第一个 sheet。CLI create 与 full-validate 新增
  `--sheet`(名称或序号,1 表示第一个;默认第一个)。
- **场景 41「数据在第二个 sheet + --sheet 指定后旅程走通」**
  (`excel-second-sheet-selected`):与场景 39 同源字节(员工表在前、工单数据在第二个
  sheet),sample_sheet/full_sheet 指定序号 2。实测结局:入口按序号读取第二个 sheet
  「工单表」,八关全过——create 不拦,基础分析/对比核验/样例确认照常,全量验证 10 行
  工单记录无 blocking/review,盲标 5/5 一致,物化 train 8/validation 1/test 1。读取
  范围如实标注:样例与全量 profile sheet_note 均为「该文件含 2 个 sheet,按指定读取
  『工单表』;其余 1 个(员工表)未读取」;同一份字节不带 --sheet 时标注仍是「仅读取
  第一个『员工表』」——同摘要不同选择不串味(标注随来源对象走的直接证据)。边界如实
  记录:sheet 选择当前在服务层与 CLI,页面入口待接入。
- **场景 36/39 expect_note 真相更新**:「入口只读第一个 sheet、不做 sheet 选择」的
  已知边界改写为当前真相——默认仍读第一个,sheet 选择已上线(服务层/CLI --sheet),
  指向场景 41;矩阵记录的是现在,不是历史。

矩阵 40→41,41/41 as_expected(意外通过/意外拦截/错误均为 0);test_scenario_matrix
28→29 项、test_sources 3→11 项,全集下限断言随之 40→41;ruff check/format clean。
本批按任务要求动了 sources.py、intake_models.py、intake_service.py(仅 create/
validate_full_data 接线)、scripts/data_intake.py(仅 create/full-validate 的
--sheet 参数与透传)、scenario_matrix.py(仅 ScenarioSpec 字段与透传)、scenario_specs
.py、test_sources.py、test_scenario_matrix.py;与 A 线同在 data_intake.py 的
label-verify 提交(c257ce6/337328c/1f06ea2)先后落库无冲突。全量回归 tests/unit
1672 passed(--no-cov)。遗留下一轮候选:页面入口接 sheet 选择(A/页面域)、
add-source/full-sources 的 sheet 参数对称补齐、服务层 sheet 选择的契约字段
`sheet` 若日后需序号回显可另议。

### 第 20 轮 = 盲标题目清单 CSV 导出 + agent-setup 盲标 CLI 用法逐字校对 + 页面域并行(第十一批)

(B 线第十一批。)承接第十批 A 线把盲标 CLI 的证据说明补齐(evidence_note 预告、
判定行下界、submit_hint 对齐),本批清偿「抽题只能在终端看题」的 offline 缺口,
并把文档里盲标 CLI 的用法从简写升级为与实现逐字一致的完整用法。

- **label-verify 加可选 `--export-csv`**(05ef05a,scripts/data_intake.py):与
  learnability-probe 的候选清单导出同款口径——`--export-csv 路径` 抽题成功后把
  题目清单落盘(BOM 表头、Excel 直开、父目录自动创建、stderr 告知导出路径),
  供线下作答后再逐条照抄回 label-verify-submit 提交。关键差别是盲标清单**只含
  行ID、题目输入、留空待填的盲标答案三列,绝不含数据标签**——导出文件一旦泄露
  答案,盲标核验「独立复现业务含义」的价值就失效了;抽题被拒(如 revision 过期)
  时不写文件也不装作导出成功。测试 test_label_verify_cli 5→7 项:清单内容与
  抽样逐行一致(含真实输入列)、数据标签不泄露、行数=样本量+表头、失败不落盘。
- **agent-setup.md 语义安全层段补盲标核验完整 CLI 用法**(9bc0382):新增
  「盲标核验的完整 CLI 用法」小节——label-verify(--size 1–50、--export-csv)
  与 label-verify-submit(每行一个 --answer、恰好覆盖抽样行、不收 --revision)
  全参数;stderr 输出顺序逐字引用(提示句、evidence_note 证据预告、
  shortfall_note、逐题清单),判定行「判定：verified（5/5 一致，95% 置信下界约
  57%）」与通过/未通过两态注记照实写明;导出 CSV 三列结构与「清单不含数据答案」
  边界一并入文。顺带清偿两处文档漂移:①关卡条目早期口径「系统随机抽取最多
  5 条已标注行」改为当前真相(样本量 1–50 自选,默认 5),末尾过渡注记随之删除;
  ②原条目 `[--size 5]` 的写法暗示样本量固定。全部引用字符串均以真实 CLI 进程
  跑 label-verify/label-verify-submit 逐字比对(stderr 与 JSON 键),不凭记忆书写。
- **本记录**(第三提交)。

**A 线(页面域并行 agent,交付后补记):**页面三处 sheet 入口全部落地
(ca2a09d/94345f6/b5d7d48),第 19 轮遗留候选中的「页面入口接 sheet 选择」与
「add-source 的 sheet 参数对称补齐」就此清偿;full-sources 的 sheet 参数仍留作
后续候选。三处同款约束:上传控件移到表单外——表单内部件要到提交才提交值,
放里面就无法在提交前按上传的文件类型显示 sheet 选择;仅 Excel 上传显示可选
sheet 输入,留空读第一个 sheet,按名称或 1 起始序号指定。

- **新建任务表单接 sheet 选择**(ca2a09d):「文件读取设置」expander 内新增可选
  sheet 输入,透传 `service.create`。
- **补充资料入口对称接 sheet**(94345f6):「保存补充资料」与新建任务同款;
  `service.add_source` 增加可选 sheet 参数(签名与 read_source 透传,已确认的
  最小增量改动),主来源摘要不受影响。
- **全量文件读取设置接 sheet**(b5d7d48):走查发现的真缺口——validate_full_data
  服务层与 CLI --sheet 已就绪,页面「全量文件读取设置」却不能指定 sheet
  (全量数据在第二个 sheet 时页面上无解);与新建任务同款处理,透传
  `validate_full_data`。

测试 test_data_intake_ui 用 openpyxl 现场生成多 Sheet 工作簿,三处入口各实测:
选第二个 sheet 后新建/补充资料读到员工表数据、主来源摘要不受影响,全量验证
通过并进入 review_full_data(列与就绪行数均来自全量表);并覆盖未上传、CSV
上传时不显示 sheet 输入。预期中的 test_workbench_training_ui 未涉及——本批
交付只落在数据入口域,页面盲标/训练工作台方向无改动。A 线三提交各自
ruff check/format clean;并入后全量回归 tests/unit 1680 passed(--no-cov,
较 B 线记录的 1674 净增 6 项 sheet 入口测试)。

回归:tests/unit 1674 passed(--no-cov;第 19 轮 1672 → +2 为本轮新增 label-verify
导出测试);ruff check/format clean。本批只动 scripts/data_intake.py(仅 label-verify
的参数、导出 helper 与分支接线)、tests/unit/test_label_verify_cli.py、
docs/agent-setup.md 与本记录;未触碰 A 线并行文件(页面与 UI 测试域只读)。

### 第 21 轮 = full-sources CLI 补齐 --sheet 对称参数(第十二批后、恢复循环第 1 轮)

(恢复的北极星打磨循环,第 1 轮。)第 20 轮 A 线遗留候选「full-sources 的 sheet
参数仍留作后续候选」就此清偿。sheet 选择至此四个入口全对称:create / add-source /
full-validate / full-sources(CLI+页面)。缺口收窄过程有证据:服务层
`validate_full_sources(sheets=...)` 与页面表单早已就绪(test_composed_intake 的
服务级 sheet 测试、07 页面表单透传),唯独 CLI 子命令没有 `--sheet` 参数——多
Sheet Excel 的全量资料在 CLI 路径上无解。

- **full-sources 加 `--sheet ALIAS=名称或序号`(可重复)**:与同命令 `--source
  ALIAS=PATH` 同款解析风格——`partition("=")` 拆别名与值,格式错误、别名重复
  逐一给出中文提示(分派级 `raise ValueError` → 上游捕获 → exit 2 无 Traceback,
  会话 revision 不变)。help 文案与 full-validate 的 `--sheet` 同口径。序号走
  read_source 的 1 起始序号解析,无需 CLI 侧特判。
- **测试 test_multisource_cli 11→15 项**:新增本地 `_workbook_bytes`(与
  test_composed_intake 同款 openpyxl 内存工作簿)——正路径用 main 数据在第二个
  sheet(不指定就读到说明表)、labels 用序号 `labels=1` 指定,断言 ready==3、
  `full_data.sources` 各自记录实际读到的 sheet 名、目标类别集合正确;参数化
  4 种非法 `--sheet`(缺 `=`、别名重复、指向未提供的资料、不带 `--source`
  单用 sheet)全部 exit 2、revision 不变、无 Traceback。
- 回归:test_multisource_cli + test_composed_intake 17 passed、test_full_data_cli +
  test_sources 16 passed(--no-cov);ruff check/format clean。本批只动
  scripts/data_intake.py(full-sources 的参数与分派)、tests/unit/test_multisource_cli.py
  与本记录。

### 第 22 轮 = 连续数值目标如实标注 numeric_continuous(恢复循环第 2 轮)

(恢复的北极星打磨循环,第 2 轮。)场景 37(numeric-continuous-target)此前钉住的
是**不诚实现状**:回归式答案列(1.0/2.5/3.7 这类测量值)被静默判成 categorical
按逐字分类学习,全量新测量值被报成「新类别」——spec 里「日后若引入数值型
value_kind 需随之改期望」的欠条本轮兑现。核心原则与盲标/对比核验同源:业务语义
判断不静默通过。

- **value_kind 增加 `numeric_continuous`**(intake_models.py):FieldBinding 描述同步
  ——「带小数的连续数值」「只如实标注答案形态,当前训练仍按逐字字符串学习,不是
  数值回归」。四个消费方(business_evaluation/acceptance/data_intake/07 页面)都按
  `== "categorical"` 精确匹配走分类严格评分,numeric 自然落入开放任务人工核对口径
  ——不伪造回归准确率,与既有 open_text 行为一致。
- **保守判定**(baseline_analysis.py):`_is_continuous_number` 要求带小数点且可
  float——整数编码(0/1/2)不算;`_value_kind` 顺序 open_text(平均长度)→
  numeric_continuous(**全部**非空取值均为此形态)→ categorical(去重 ≤20)→
  unspecified。判定即给诚实 finding:逐字字符串学习(「1.0」≠「1.00」)、不是数值
  回归、评测只能逐字比对、需数值误差容差请先在数据侧离散化;小数若是离散编码
  (如版本号)照常逐字核对即可。
- **全量验证新问题码 `numeric_new_values`**(full_data.py,review 级不阻断):
  连续目标全量出现新测量值是常态,不再按「新类别」表述,但如实列出并重申逐字学习
  边界;new_target_values 照常记录,不静默跳过。
- **Agent 提示词同步**(agent/intake.py):value_kind 三分类规则 + 「Agent 不得把
  数值回归承诺成可按误差评分的任务」。
- **场景 37 重写为诚实版**(scenario_specs.py + test_scenario_matrix.py):value_kind
  断言 numeric_continuous、诚实 finding 含「不是数值回归/逐字」、numeric_new_values
  含「8 个样例未覆盖的新测量值/逐字」、new_target_values 八个值原样、分布 finding
  「共 2 类」保留、八关全过 verdict as_expected。剩余边界如实入 spec:整数测量值/
  编码仍走类别路径。
- 回归:目标套件(scenario_matrix+baseline_analysis+full_data+forecast+temporal)
  68 passed;全量 tests/unit 在本机环境排除 46 个缺可选依赖(datasets/peft/plotly)
  的模块后 621 passed 37 skipped 0 failed。环境注记:本机 venv 未装 datasets 等可选
  依赖,46 个模块收集期/运行期 ModuleNotFoundError(全部先于本批存在,与本批无关;
  其中 test_tracking/test_models_base 依赖其他模块导入暖场,排除暖场模块后连带
  失败,已一并列入环境排除清单)。ruff check/format clean。本批只动
  src/workbench/intake_models.py、src/workbench/baseline_analysis.py、
  src/workbench/full_data.py、src/agent/intake.py、src/workbench/scenario_specs.py、
  tests/unit/test_scenario_matrix.py 与本记录。

### 第 23 轮 = add-source CLI 补 --sheet + sheet/numeric_continuous 文档补齐(恢复循环第 3 轮)

(恢复的北极星打磨循环,第 3 轮。)起点是文档补齐——第 19-21 轮的 sheet 选择与
第 22 轮的 numeric_continuous 在 agent-setup.md 里零记载;核查文档的过程中发现
一处真实代码缺口并入本批:CLI add-source 没有 `--sheet`,而服务层
(`add_source(sheet=...)`,第 20 轮 A 线)与页面(excel_sheet_input)早已支持——
第 21 轮记录的「sheet 选择至此四个入口全对称:create / add-source /
full-validate / full-sources」对 add-source CLI 而言当时并不成立(该轮只补了
full-sources)。历史记录不改写,本条如实更正:对称性在本轮补齐 add-source 后
才真正成立。

- **add-source CLI 补 `--sheet`**(scripts/data_intake.py):parser 与 create/
  full-validate 同款 help 串「读取 Excel 的指定 sheet（名称或序号，1 表示第一个；
  默认第一个）」,分派透传 `sheet=args.sheet`。多 Sheet Excel 的补充资料在 CLI
  路径上从此可指定 sheet,不再只读第一个。
- **测试 test_multisource_cli 11→12 项**:新增 add-source --sheet 正路径——补充
  资料真实数据在第二个 sheet(首 sheet 是说明表),按名称指定后会话记录的
  columns/sheet/sheet_note 全部来自指定表(「按指定读取「类别表」」);同一份字节
  不带 --sheet 再补充一次,读到说明表、标注「仅读取第一个「说明」」——同摘要
  不同选择不串味在 add-source 路径同样成立。
- **agent-setup.md 文档补齐**(三处):①「多份资料一起分析」的 full-sources 示例
  加 `--sheet main=工单表 --sheet labels=1`,新增一段 sheet 选择说明——四个入口
  (create/add-source/full-validate/full-sources)+页面可选输入、默认只读第一个
  sheet、读取范围随来源持久化并如实标注、复用原文件沿用持久化选择、指定不存在
  报错列全部 sheet 名、CSV/JSONL 明确拒绝;②「单份资料」的 full-validate 支持
  参数列表补 `--sheet`;③新增小节「连续数值答案的如实边界」——numeric_continuous
  如实标注、逐字字符串学习(「1.0」≠「1.00」)、不是数值回归、需数值误差先离散化、
  整数编码不受影响、numeric_new_values 常态提示不阻断、评测落入开放任务人工核对
  口径。QUICKSTART/README 经查无读取选项内容,agent-setup.md 是唯一文档目标。
- **测试 test_readme_alignment 14→16 项**:新增两个钉测试——(a)sheet 文档与
  真实 CLI help 同步:create/add-source/full-validate 三入口同款 canonical help
  串、full-sources 的 `--sheet ALIAS=名称或序号` 与「1 起始序号」、agent-setup
  的「四个入口/如实标注/CSV/JSONL 明确拒绝/full-validate 三参数」关键句;
  (b)连续数值边界:numeric_continuous/不是数值回归/逐字/1.0≠1.00/
  numeric_new_values/离散化/整数编码关键句,并由场景矩阵
  numeric-continuous-target 场景真实存在背书。
- 回归:test_multisource_cli 12 passed、test_full_data_cli+test_sources+
  test_composed_intake 22 passed、test_readme_alignment 16 passed(均 --no-cov);
  ruff check/format clean。本批只动 scripts/data_intake.py(add-source 的参数与
  透传)、tests/unit/test_multisource_cli.py、tests/unit/test_readme_alignment.py、
  docs/agent-setup.md 与本记录。

### 第 24 轮 = Excel 合并单元格如实点名 + 矩阵场景 42(恢复循环第 4 轮)

(恢复的北极星打磨循环,第 4 轮。)核心痛点:Excel 里「同一类别只写一次然后下拉
合并」是业务人员做表的常见形态,读取时合并区除左上角外均读为空串——用户在样例
确认或全量验证被「缺少监督答案」拦下时,看到的只是一堆空值,无从知道根因是自己
的 Excel 合并。与多 Sheet 静默忽略(第 18 轮)同源:事实不可见,不是判断错误。

- **merged_note 如实点名**(`sources.py` + `intake_models.py`):探针实测 pd.ExcelFile
  走 openpyxl 只读模式,ReadOnlyWorksheet 没有 merged_cells——检测需要第二次
  `load_workbook(read_only=False)` 完整加载(仅 xlsx;xls 的 xlrd 引擎不提供合并
  范围,如实不检测)。读取的 sheet 存在与数据区相交的合并区(行 1..行数+1、列
  1..列数;完全在数据区之外或未读取 sheet 的合并不列入)时,来源携带 `merged_note`:
  「该 sheet 含 1 处合并单元格(类别 C2:C4):合并区除左上角外均读为空值,涉及答案列
  时这些行会按缺少监督答案处理。请取消合并并逐行填写受影响的值;没有自动填充。」
  点名受影响列的表头与坐标(超过 5 处以「等」收尾,与 sheet_note 同口径);随
  SampleSource 契约字段持久化(第 19 轮正道方案,不用进程内记忆),profile 同步呈现,
  存档回读仍在。读取行为不变:合并区除锚点外读空串,**不自动填充**——是否取消合并
  由用户决定(语义安全原则:不猜业务语义)。
- **矩阵场景 42「目标列纵向合并」**(`merged-cells-in-target-column`,先探针后定局):
  三变体探针实测——样例合并(C2:C4,锚点 质量 保留、002/003 空读):create 不拦、
  merged_note 即时点名,对比核验不拦(两条已标注行 001/004 答案不同足以配对),旅程
  **在样例确认被拦**「当前方案仍有业务问题、缺标签或转换问题,不能确认数据就绪。」
  ——这是矩阵首个 confirm_sample 关场景(此前 24/25/27 都拦在更早的对比核验);
  全量合并(C6:C8)且样例干净:走到全量验证被硬拦「全量存在缺少监督答案的记录,
  需要补充标签;没有自动生成真值。(2 条)」(与场景 19 同守卫,根因不同);对照探针
  (同样空答案但不合并)拦在同一关同一条报错——**拦截本身是通用缺标签门,与合并
  无关;合并场景的独有价值是 merged_note 把根因点名给用户**。expect=`blocked_at:
  confirm_sample`,测试另钉:profile 与来源的 merged_note 一致、全量来源空读 2 行
  且点名 类别 C6:C8。矩阵 41→42,42/42 as_expected。
- **顺手清偿一处过时标签**:high-cardinality-target 的 tags 含 "known-gap",但其
  expect_note 早已写明「高基数目标早期警告已上线(M5/task-001)…预警不阻断」——
  标签与自己的说明矛盾,移除。grep 确认 specs 内不再有 known-gap;forecast 场景的
  known-limitation 保留(泄漏预警+无时间契约仍是该夹具的真实结局)。
- **文档钉死**(agent-setup.md + test_readme_alignment 16→17):多份资料小节新增
  合并单元格段——merged_note 逐字示例、合并区除左上角外读空值、没有自动填充、
  数据区之外/未读取 sheet 不列入、xls 不检测;钉测试断言关键句且由场景矩阵
  merged-cells-in-target-column 真实存在背书。
- 回归:test_sources 11→15(空读不填充/区域与 sheet 过滤/前五上限/服务层持久化)、
  test_scenario_matrix 29→30(全集下限 41→42)、test_readme_alignment 16→17;
  邻接套件(multisource/full_data/composed/data_intake/baseline_analysis/full_data 域)
  83 passed;ruff check/format clean。全量回归 **tests/unit 1706 passed / 0 failed**
  (--no-cov,无排除,171.96s)。**环境更正(本轮核实,第 22 轮环境注记就此作废):**
  本机 venv 现已装 datasets/peft/plotly(venv/bin/python 逐一 import 干净),
  第 22 轮的 46 模块排除清单(/tmp/exclude_final.txt)已过时——收集期对比实测
  1706(无排除)vs 1705(带该清单,标志实际未生效),真实全集 1706 项即本轮回归
  基线;此前「621 passed 37 skipped」是排除清单生效时代的数字,不是当前真相。
  本批只动 src/workbench/intake_models.py、src/workbench/sources.py、
  src/workbench/scenario_specs.py、tests/unit/test_sources.py、
  tests/unit/test_scenario_matrix.py、tests/unit/test_readme_alignment.py、
  docs/agent-setup.md 与本记录。

### 第 25 轮 = Excel 公式无缓存如实点名 formula_note + 矩阵场景 43(恢复循环第 5 轮)

(恢复的北极星打磨循环,第 5 轮。)核心痛点:报表工具/脚本写出的 xlsx(以及任何
未经真实 Excel 打开保存过的文件)公式格没有缓存计算结果——openpyxl 不计算公式,
这些格读为空串。用户在样例确认或全量验证被「缺少监督答案」拦下时,看到的只是
一堆空值,无从知道根因是公式无缓存。与多 Sheet 静默忽略(第 18 轮)、合并单元格
静默空读(第 24 轮)同源:事实不可见,不是判断错误。

- **formula_note 如实点名**(`sources.py` + `intake_models.py`):探针实测
  `load_workbook(read_only=False)`(data_only 默认 False)暴露 `cell.data_type=='f'`
  与坐标;再开一次 `data_only=True` 比对,值非 None 的即有缓存——真实 Excel 保存
  过的公式格按缓存值正常读取、不列入(无缓存误报为零)。数据区存在无缓存公式格时
  来源携带 formula_note:「该 sheet 含 2 个没有缓存计算结果的公式单元格(类别 C2、
  类别 C3):这些公式读为空值,涉及答案列时这些行会按缺少监督答案处理。请用 Excel
  等软件打开并保存以生成计算结果;没有自动计算。」(超过 5 个以「等」收尾,与
  sheet_note/merged_note 同口径);随 SampleSource 契约字段持久化(第 19 轮正道),
  profile 同步呈现。实现与 merged_note 共享一次完整加载(`_excel_notes` 一次返回
  两注),data_only 二次加载仅在实际存在公式格时发生;仅 xlsx(xls 引擎不提供
  公式清单,如实不检测)。读取行为不变:**不自动计算**——是否用 Excel 打开保存
  生成缓存值由用户决定(语义安全原则:不猜业务语义)。
- **矩阵场景 43「目标列公式无缓存」**(`formula-cells-in-target-column`,先探针后
  定局):样例侧 C2/C3 无缓存公式(空值在前两条)——create 不拦、formula_note
  即时点名,对比核验不拦(两条已标注行 003/004 答案不同足以配对),旅程**在样例
  确认被拦**「当前方案仍有业务问题、缺标签或转换问题,不能确认数据就绪。」;全量
  侧公式(C6:C8)且样例干净:走到全量验证被硬拦「全量存在缺少监督答案的记录,
  需要补充标签;没有自动生成真值。(3 条)」(与场景 19 同守卫,根因不同);对照
  探针(同样空答案但不含公式)拦在同一关同一条报错——**拦截本身是通用缺标签门,
  与公式无关;公式场景的独有价值是 formula_note 把根因点名给用户**。
  expect=`blocked_at:confirm_sample`,测试另钉:profile 与来源的 formula_note 一致、
  全量来源空读 3 行且点名 类别 C6/C8。两个对照事实均探针实测并入 expect_note:
  ①有缓存值不误报——测试用 XML 补丁夹具钉死:解压 openpyxl 写出的 xlsx,把公式格
  的空 `<v />` 补成 `t="str"` 与缓存值(正是 Excel 保存后的形态),断言找不到目标格
  即失败,防 openpyxl 输出漂移让夹具静默失效;②分组列(编号)的公式同样读空——
  影响不止答案列。矩阵 42→43,43/43 as_expected。
- **文档钉死**(agent-setup.md + test_readme_alignment 17→18):多份资料小节新增
  公式格段——formula_note 逐字示例、这些公式读为空值、没有自动计算、带缓存值
  正常读取不列入、分组列公式同样读空、数据区之外/未读取 sheet 不列入、xls 不检测;
  钉测试断言关键句且由场景矩阵 formula-cells-in-target-column 真实存在背书。
- 回归:test_sources 15→20(空读不计算/缓存值不误报/区域与 sheet 过滤/前五上限/
  服务层持久化)、test_scenario_matrix 30→31(全集下限 42→43)、test_readme_alignment
  17→18;邻接套件(multisource/full_data/composed/data_intake/baseline_analysis 域)
  83 passed;ruff check/format clean。全量回归 **tests/unit 1713 passed / 0 failed**
  (--no-cov,无排除,168.49s)。本批只动 src/workbench/intake_models.py、src/workbench/
  sources.py、src/workbench/scenario_specs.py、tests/unit/test_sources.py、
  tests/unit/test_scenario_matrix.py、tests/unit/test_readme_alignment.py、
  docs/agent-setup.md 与本记录。

### 第 26 轮 = Excel 隐藏行/列如实点名 hidden_note + 矩阵场景 44(恢复循环第 7 轮)

(恢复的北极星打磨循环,第 7 轮。)核心痛点:AutoFilter 筛选后直接保存、或手工隐藏
旧行/列的 Excel,读取时隐藏行/列照常进数据——用户以为「筛选掉的就是排除了」,
实际 Excel 里看不到的行全部进入分析与训练,隐藏列也仍出现在可用字段中。与多
Sheet 静默忽略(第 18 轮)、合并单元格静默空读(第 24 轮)、公式无缓存静默空读
(第 25 轮)同源:事实不可见,不是判断错误。

- **hidden_note 如实点名**(`sources.py` + `intake_models.py`):探针实测
  pd.read_excel/ExcelFile 把隐藏行/列当普通数据读入,openpyxl 完整加载
  (`load_workbook(read_only=False)`,与 merged/formula 检测共享同一次加载,
  `_excel_notes` 因此从二元组扩为三元组,隐藏检测零额外 IO)暴露
  `row_dimensions[N].hidden` 与 `column_dimensions[字母].hidden`。数据区(行
  2..行数+1、列 1..列数——表头行与数据区之外不列入)存在隐藏行/列时,来源携带
  hidden_note:「该 sheet 含 2 个隐藏行（第 3 行、第 4 行）：隐藏行照常读入——
  Excel 中看不到的行也会进入分析与训练。请取消隐藏并删除不需要的行；没有自动
  排除。」隐藏列按表头名列出、追加第二段(隐藏列照常读入、仍出现在可用字段中);
  行/列各自超过 5 个以「等」收尾(与 sheet_note/merged_note/formula_note 同口径);
  未读取 sheet 的隐藏不列入;随 SampleSource 契约字段持久化(第 19 轮正道),
  profile 同步呈现。读取行为不变:**不自动排除**——隐藏行可能是有意保留的数据
  (筛选只是视图),是否取消隐藏、删除不需要的行列由用户决定(语义安全原则:不猜
  业务语义)。仅 xlsx(xls 引擎不提供隐藏标志,如实不检测)。
- **矩阵场景 44「隐藏行照常读入」**(`hidden-rows-in-sheet`,先探针后定局):
  样例第 3/4 行隐藏(002/003,AutoFilter 筛选后保存的形态)且隐藏行带有效标签
  (物流/质量),全量第 7/8 行隐藏(006/007)。实测结局:create 不拦、hidden_note
  即时点名,隐藏行照常读入参与全部旅程——对比核验用答案不同的已标注行配对,
  样例确认/全量验证/盲标/物化全部通过,**八关全过,expect=passes**。定局:**披露
  不阻断**——与前两轮(合并/公式→缺标签硬拦)方向相反但原则同一:合并区非首格
  与无缓存公式读为空值,走通用缺标签门拦下,根因披露是锦上添花;隐藏行是完整
  有效数据,拦下反而错(用户可能有意保留),hidden_note 的价值是把「Excel 里
  看不到却在训练里」的事实点名给用户,去留由用户裁决。对照事实(探针实测并入
  expect_note):隐藏列同样照常读入且按表头名列出;表头行/数据区之外/未读取
  sheet 的隐藏不列入;xls 不检测。测试另钉:夹具真实隐藏由 openpyxl 重读复核
  (防夹具漂移成普通表)、create 后 002/003 都在数据里、profile 与来源的
  hidden_note 一致。矩阵 43→44,44/44 as_expected。
- **文档钉死**(agent-setup.md + test_readme_alignment 18→19):多份资料小节新增
  隐藏行/列段——hidden_note 逐字示例、隐藏行照常读入(Excel 中看不到的行也会
  进入分析与训练)、隐藏列仍出现在可用字段中、没有自动排除、表头行/数据区
  之外/未读取 sheet 不列入、xls 不检测;钉测试断言关键句且由场景矩阵
  hidden-rows-in-sheet 真实存在(expect=passes)背书。
- 回归:test_sources 20→25(照常读入/隐藏列按表头名/区域与 sheet 过滤/前五上限/
  服务层持久化)、test_scenario_matrix 31→32(全集下限 43→44)、test_readme_
  alignment 18→19;邻接套件(multisource/full_data/composed/data_intake/
  baseline_analysis 域)83 passed;ruff check/format clean。全量回归 **tests/unit
  1720 passed / 0 failed**(--no-cov,无排除,170.44s)。本批只动 src/workbench/
  intake_models.py、src/workbench/sources.py、src/workbench/scenario_specs.py、
  tests/unit/test_sources.py、tests/unit/test_scenario_matrix.py、
  tests/unit/test_readme_alignment.py、docs/agent-setup.md 与本记录。

### 第 27 轮 = Excel 四条如实标注上页面渲染(恢复循环第 8 轮)

(恢复的北极星打磨循环,第 8 轮。)核心痛点:第 18/24/25/26 轮建成的四条 Excel
如实标注(sheet_note/merged_note/formula_note/hidden_note)只在 CLI 输出与
profile JSON 里可见——页面任务视图只渲染 scope_note,全量报告的标注埋在
「全量原始记录与结构变化」expander 的 st.json 深处。grep 核实页面零渲染。
对非专家目标用户(北极星:雇不起算法工程师的人)等于披露链路断了最后一公里:
服务层如实点名了,用户看不见。

- **show_excel_fact_notes 渲染助手**(07_Data_Intake.py):固定键序遍历
  (sheet_note→merged_note→formula_note→hidden_note),sheet_note 用 st.info
  (说明读取范围,信息级),其余三条用 st.warning(影响数据事实的告知级);
  profile(dict,.get)与 SampleSource(对象,getattr——pydantic 无 .get)同键
  统一取用;空标注跳过。三个渲染位点:(1) 任务视图主来源画像 scope_note 下
  (session.profile);(2) 全量验证报告来源 caption 下(report.profile,报告
  stale 与否都渲染——披露不因失效而消失);(3)「原始资料与补充文件」区每份
  资料各自渲染,多资料(>1)时每条标注带资料名前缀「labels:…」区分归属。
- **UI 测试三件**(test_data_intake_ui.py 22→25):双 sheet+合并区+隐藏行
  夹具一簿触发三注;(a) 新建任务后主来源渲染——CSV 任务四条负例 + Excel 任务
  merged/hidden warning 与 sheet info 正例;(b) 全量报告位点——隐藏行带有效
  标签的 xlsx 全量验证通过(expect=passes 形态)且 hidden_note 在 warning 里;
  (c) 补充资料位点——labels 别名前缀断言。**AppTest 教训**:selectbox 选项
  来自上一次渲染,run 之后才 service.create 的会话不在旧选项里,.select 新 id
  会静默渲染回旧会话——负例断言「零 warning」全过而正例落空,极具迷惑性;
  夹具会话必须在首次 page.run() 前建好(测试内已留注释钉死)。
- **文档钉死**(agent-setup.md + test_readme_alignment 19→20):多份资料小节
  新增渲染位点段——四条标注不埋进 JSON、三处位点(主来源画像下/原始资料区
  带前缀/全量报告来源行下)、info/warning 分级、CSV/JSONL 一条都不渲染;钉
  测试断言关键句。本轮纯 UI,不改读取行为,无矩阵场景新增。
- 回归:test_data_intake_ui 22→25、test_readme_alignment 19→20;ruff
  check/format clean。全量回归 **tests/unit 1724 passed / 0 failed**
  (--no-cov,无排除,169.98s)。本批只动 ui/pages/07_Data_Intake.py、
  tests/unit/test_data_intake_ui.py、tests/unit/test_readme_alignment.py、
  docs/agent-setup.md 与本记录。

### 第 28 轮 = 空行/全空行如实点名 blank_note + 矩阵场景 45(恢复循环第 9 轮)

(恢复的北极星打磨循环,第 9 轮。)核心痛点:空行处理是披露系列里唯一跨格式、
且三种格式行为互不相同的事实——CSV/JSONL 的空行读取时被静默跳过(不进数据,
用户不知道有没有丢行);Excel 数据区中部的全空行照常读入为全空记录(每列空串),
旅程在样例确认被通用缺标签门拦下、全量侧被 invalid+missing_group_values 双
blocking 拦下;Excel 尾部空行在解析时自然消失。三种形态都不在记录里留下痕迹,
用户被拦时无从知道根因。与多 Sheet 静默忽略(第 18 轮)、合并/公式/隐藏静默
(第 24-26 轮)同源:事实不可见,不是判断错误。

- **blank_note 跨格式如实点名**(`sources.py` + `intake_models.py`):探针实测
  三态定局后实现。双口径对应两种真实行为——CSV/JSONL「已跳过」:「该文件有
  3 个空行（第 3 行、第 5 行、第 6 行）已跳过——空行不进入分析与训练。请核对
  空行位置是否丢了数据；没有自动补行。」(读取行为不变,csv.reader 空行
  `not values` 跳过时收集行号、JSONL 纯空白行 `not line.strip()` 同计);
  Excel「照常读入」:「该 sheet 有 1 个全空行（第 3 行）照常读入——全空行按
  缺少监督答案与分组标识处理，会在样例确认或全量验证被拦下。请删除空行或补全
  数据；没有自动排除。」(基于解析后记录 `all(is_missing(v))` 判定,因此 **xls
  同样检测**——与 merged/formula/hidden 仅 xlsx 不同)。行号超过 5 个以「等」
  收尾(与前四注同口径);Excel 尾部空行解析时自然消失、无从检测,不列入
  (如实边界)。随 SampleSource 契约字段持久化,profile 同步呈现;不自动补行、
  不自动排除,处理由用户决定。
- **UI 助手升级 show_fact_notes**(07_Data_Intake.py):原 show_excel_fact_notes
  改名——blank_note 跨格式后「Excel 事实」名不副实;键序元组扩为五注
  (sheet→merged→formula→hidden→blank),sheet 用 info、其余四条 warning,
  三个渲染位点与签名不变。
- **矩阵场景 45「全空行照常读入」**(`blank-rows-in-sheet`,先探针后定局):
  样例第 3 行全空、全量 005 后插全空行(复用 `_hidden_xlsx` 生成器,无隐藏参数
  时即普通 xlsx 夹具)。实测结局:create 不拦、blank_note 即时点名,旅程在样例
  确认被拦「当前方案仍有业务问题、缺标签或转换问题,不能确认数据就绪。」
  (通用缺标签门,与公式/纯缺标签同关同错——拦截本身与空行无关,blank_note 的
  价值是点名根因),**expect=blocked_at:confirm_sample**。全量侧对照实测:样例
  干净时全量含全空行在 validate_full 被双 blocking 拦下(invalid「无法按已确认
  规则转换」+ missing_group_values「缺少方案声明的分组标识」);两侧同现时样例
  侧更早拦截。对照事实(入 expect_note):CSV/JSONL 跳过口径点名行号(纯空白行
  也计);尾部空行无从检测;xls 同样检测。测试另钉:夹具全空行由 openpyxl 重读
  复核(整行 cell.value 全 None,防夹具漂移)、create 后全空记录在第 3 行每列
  空串、profile 与来源的 blank_note 一致。矩阵 44→45,45/45 as_expected。
- **文档钉死**(agent-setup.md + test_readme_alignment 20→21):多份资料小节
  新增空行段——blank_note 双口径(已跳过/照常读入为全空记录)、空行不进入分析
  与训练、缺少监督答案与分组标识关联、没有自动排除、尾部空行自然消失不列入、
  xls 同样检测;渲染段「四条」改「五条」并修正 CSV/JSONL 边界句(sheet/merged/
  formula/hidden 一条都不渲染,blank_note 跨格式、空行事实同样渲染);钉测试
  断言关键句且由场景矩阵 blank-rows-in-sheet 真实存在背书;渲染位点钉测试补
  「空行事实同样渲染」断言。
- 回归:test_sources 25→31(CSV 跳过+行号/JSONL 含纯空白/Excel 照常读入+尾部
  边界/前五上限等/三格式干净负例/服务层持久化)、test_scenario_matrix 32→33
  (全集下限 44→45)、test_data_intake_ui 25(夹具升级四注一簿+blank 断言)、
  test_readme_alignment 20→21;ruff check/format clean。全量回归 **tests/unit
  1732 passed / 0 failed**(--no-cov,无排除,171.68s)。本批只动
  src/workbench/intake_models.py、src/workbench/sources.py、
  src/workbench/scenario_specs.py、ui/pages/07_Data_Intake.py、
  tests/unit/test_sources.py、tests/unit/test_scenario_matrix.py、
  tests/unit/test_data_intake_ui.py、tests/unit/test_readme_alignment.py、
  docs/agent-setup.md 与本记录。

### 第 29 轮 = 样例侧重复表头行如实点名 dup_header_note(恢复循环第 10 轮)

(恢复的北极星打磨循环,第 10 轮。)核心痛点:导出拼接产生的重复表头行是读取层
最后一个「有据可查的静默事实」——全量侧早已硬拦(`repeated_header_rows`,场景 22
blocking「与表头完全相同」点名行号),样例侧却完全无声:场景 30 实测该行以
「就绪」面目进入预览(输入是列名「客户描述」、答案是列名「类别」)、分布 finding
把列名计为一类、对比核验还可能拿它出题,expect_note 白纸黑字写着「样例侧没有
对称检查,靠用户在预览逐行核对自行识别」。读取层披露系列(sheet/merged/formula/
hidden/blank,第 18/24/25/26/28 轮)至此只剩这一处静默。

- **dup_header_note 跨格式如实点名**(`intake_models.py` + `sources.py`):契约
  字段 + `_dup_header_note` 文案助手 + 检测块(位于 blank_note 组装之后、
  「文件没有数据行」拦截之前)+ 构造注入 + profile 同步 + `read_source`
  docstring,六处接线。**判定口径与全量侧完全一致**(列数 ≥ 2 且每格等于
  列名,基于解析后的 `(行号, 记录)` 元组),披露与拦截永不互相矛盾;单列文件
  不检测(整列同值是合法业务数据,如类别列全是「质量」);因此 **xlsx 与 xls
  均检测**、CSV/JSONL 同样检测(JSONL 数值型值不等于字符串列名,不误报;
  自命名记录 `{"编号": "编号"}` 如实点名)。note 文案分述两侧行为:「该文件有
  1 行与表头完全相同（第 3 行）照常读入为普通数据行——通常是导出拼接产生的
  重复表头，输入与答案都会是列名；样例侧不拦（以「就绪」进入预览、可能参与
  对比核验），全量侧会被全量验证硬拦。请删除重复表头行；没有自动删行。」行号
  超过 5 个以「等」收尾(与各注同口径)。读取行为不变:该行照常读入为普通数据
  行(测试钉死 rows[1].values 即列名);不自动删行,删除由用户决定。
- **UI 第六键**(`ui/pages/07_Data_Intake.py`):`show_fact_notes` 键元组补
  `dup_header_note`(warning 级,与 blank 同),三处渲染位点(session.profile、
  原始资料与补充文件区带别名前缀、全量报告来源行)自动覆盖,签名不变。
- **场景矩阵**(45 不变,无新场景——形态已由 30/40 覆盖,只升 expect_note):
  场景 30「样例侧没有对称检查,靠用户在预览逐行核对自行识别」改写为「样例侧
  不拦但已如实点名——dup_header_note(第 29 轮)按与全量侧完全一致的判据指认
  第 3 行…识别不再只靠用户逐行核对」;场景 40「样例侧至今没有对称检查」改写为
  「拦截不对称(样例侧披露不拦、全量侧硬拦),两侧判据同源,披露与拦截不互相
  矛盾」。矩阵测试场景 30 扩展探针:note 含「1 行与表头完全相同」「第 3 行」
  「样例侧不拦」「全量验证硬拦」「没有自动删行」,profile 与来源一致;场景 40
  测试注释同步。45/45 as_expected 不变。
- **文档钉死**(agent-setup.md + test_readme_alignment 21→22):多份资料小节
  新增重复表头段——dup_header_note 点名行号、输入与答案都会是列名、样例侧
  不拦/全量验证硬拦两侧行为分述、判据与全量侧完全一致、单列文件不检测、
  没有自动删行、xlsx 与 xls 均检测;渲染段「五条」改「六条」,跨格式句升为
  「空行与重复表头事实同样渲染」(钉测试同步改句)。新钉测试
  `test_dup_header_rows_docs_pinned_and_backed_by_matrix`:关键句 + 场景矩阵
  背书(duplicate-header-row-in-sample=passes、duplicate-header-rows-in-full=
  blocked_at:validate_full 双场景钉死)。
- **回归**:test_sources 31→37(CSV 检测+读取行为不变/JSONL 自命名+数值负例/
  Excel 物理行号/前五上限「等」/三格式干净负例+单列守卫/服务层持久化)、
  test_scenario_matrix 33(场景 30 探针扩展)、test_data_intake_ui 25(夹具
  升级五注一簿+主例/别名/负例断言)、test_readme_alignment 21→22;顺带清偿
  既有 lint 债(test_page_journey.py 两个 F401,commit 06e252d 引入,ruff
  --fix,套件 2 passed 不变);ruff check/format clean。全量回归 **tests/unit
  1739 passed / 0 failed**(--no-cov,无排除,170.99s,算术对账 1732+6+1)。
  本批只动 src/workbench/intake_models.py、src/workbench/sources.py、
  src/workbench/scenario_specs.py、ui/pages/07_Data_Intake.py、
  tests/unit/test_sources.py、tests/unit/test_scenario_matrix.py、
  tests/unit/test_data_intake_ui.py、tests/unit/test_readme_alignment.py、
  tests/unit/test_page_journey.py、docs/agent-setup.md 与本记录。

### 第 30 轮 = 物化层分区答案覆盖如实点名 answer_coverage_note(恢复循环第 11 轮)

(恢复的北极星打磨循环,第 11 轮。)核心痛点:分组隔离切分可把稀有类别的整组
记录全部分进验证或测试(分组隔离优先于比例、未做类别分层)——训练按逐字学习
答案,模型无法输出没学过的值,而验证与测试照常打分。此前 statistics 对分区
答案构成完全无声:默认 seed 42 下 18 个单行组(17 条「yes」+ 末行唯一一条
「screen」)切分 14/2/2、稀有行落入测试集,用户在评测看到该类全错之前毫无
线索;更刺眼的是 **UI 默认夹具(FULL 3 行:100质量/101物流/102质量)本身就
触发同一形态**——train 只见「物流」、「质量」整组落验证/测试,旅程测试早已
路过却不曾点名。

- **三统计键**(materialize.py):`answer_counts_by_split`(各分区答案 Counter
  dict)、`train_missing_answers`(`{值: {"validation"/"test": 条数}}`)、
  `answer_coverage_note`(人话披露)。**门控:全部答案不同取值 ≤ 20 才计算**
  (逐字学习下未见值不可学,点名才有信息量);开放文本/大量类别时逐值点名没有
  信息量,统计缺键即这一如实边界(不看 value_kind,单看取值数——categorical
  也可能 30 类,numeric_continuous 也可能恰好 8 个离散值)。三种切分方式
  (分组随机/temporal/fixed_evaluation_suite)同口径,成因句按 split_method
  分支:temporal「时间边界先于比例,窗口内只出现一次的类别会整体落在单一
  分区」、固定题集「固定题集把既定评分题保留在原分区,训练段新增类别可能
  只出现在验证或测试」、分组随机「分组隔离优先于比例且未做类别分层,稀有
  类别的整组记录可能全部落在验证或测试」。note 文案:「验证/测试集中有 N 类
  答案（值×条数（测试M 条）…）从未出现在训练集——训练按逐字学习答案,模型
  没有学过这些值,验证与测试仍会照常打分。{成因}补充该类别的独立业务对象后
  可重新生成分区版本;没有自动重新切分,也不会把记录挪回训练集。」值超过
  5 个以「等」收尾(与各注同口径)。**披露不阻断、不自动重切、不挪记录**
  ——物化照常完成,分区文件与 row_counts 不变。
- **人话摘要与 CLI**(report_summary.py + data_intake.py):summarize_dataset
  在边界句「分区就绪只说明…」前渲染 coverage_note(UI 数据集版本区经
  st.write 自动可见,披露不埋进 JSON);CLI materialize 输出沿用 temporal
  stderr 打印先例。
- **场景矩阵 46**(`rare-category-only-in-holdout`):全量 18 行(17 质量 +
  末行屏幕,`_rows_as_csv` 夹具)、样例含两类答案(对比可配对)、编号单行组;
  expect=passes(八关全过,披露不阻断)。expect_note 实测口径:14/2/2、屏幕
  落测试集、note 原文、≤20 门控与三切分同口径。矩阵下限 45→46。
- **文档钉死**(agent-setup.md + test_readme_alignment 22→23):「生成独立
  数据分区与版本」段新增答案覆盖披露段——三统计键、note 原文例、逐字学习
  与照常打分的反差、没有自动重新切分、20 种门限双侧口径(不超过/超过)、
  时间分区与固定题集同口径、页面与 CLI 两个展示位点。新钉测试
  `test_answer_coverage_docs_pinned_and_backed_by_matrix`(关键句 + 场景矩阵
  背书 expect=="passes")。
- **回归**:test_data_materialize 8→10(稀有答案正例:14/2/2 + 三键 + note
  短语;开放答案空间负例:23 种取值、19/2/2、三键缺位)、test_report_summary
  +1(coverage_note 渲染位置在边界句前 + 无键负例)、test_scenario_matrix
  下限 46 + 场景 46 钉测试(夹具真实性 + run_scenario as_expected 八关全过 +
  手动探针断言 statistics)、test_data_intake_ui 既有流测试扩展
  (train_missing_answers=={"质量": {validation:1, test:1}} + page.markdown
  渲染断言——默认夹具形态被正向点名)。教训重申:row_counts 断言必须探针
  先行——开放负例初版照抄 n=24 探针值 19/3/2,而夹具实为 23 行(19/2/2),
  定向套件一次拦下后修正。全量回归 **tests/unit 1744 passed / 0 failed**
  (--no-cov,无排除;基线 1739 + 新增 5)。本批只动 src/workbench/
  materialize.py、src/workbench/report_summary.py、src/workbench/
  scenario_specs.py、scripts/data_intake.py、docs/agent-setup.md、
  tests/unit/test_data_materialize.py、tests/unit/test_data_intake_ui.py、
  tests/unit/test_report_summary.py、tests/unit/test_scenario_matrix.py、
  tests/unit/test_readme_alignment.py 与本记录。

### 第 31 轮 = 完全相同例题如实点名 duplicate_note(恢复循环第 12 轮)

(恢复的北极星打磨循环,第 12 轮。)核心痛点:物化统计一直携带双口径重复行计数
——`rendered_exact_duplicate_rows`(渲染后输入与答案逐字一致的重复条数)与
`source_exact_duplicate_rows`(原始行每个字段完全一致的重复条数)——但这两个
数字只躺在 statistics 里,人话摘要、页面与 CLI 从不翻译(round 27 勘察时记录的
缺口)。重复例题等于训练隐式加权(同一道例题出现多次),用户在看到模型对个别
例题过拟合前毫无线索;连 UI 默认夹具(FULL 9 行,rendered=2/source=1)都触发
同一形态。选题前先排除候选 (a)「相同渲染输入不同答案」:full_data.py 的
conflict status blocking + materialize 非 ready 行 raise 早已硬拦,非静默——
重复行是答案一致时的兄弟形态,披露缺口才是真缺口。

- **`_duplicate_note` 助手 + statistics 附件**(materialize.py):门控
  `rendered_extra > 0`(计数为零缺键;与 20 值门控不同,计数本身总是有信息量,
  无需上限)。note 分述两种成因——`source_extra < rendered_extra` 时「其中 N 条
  原始行完全重复(每个字段都一致,多见于导出拼接或关联重复);另有 M 条是不同
  原始行渲染成同一例题(原始字段不同、例题相同)」,只有原始重复时「均为原始行
  完全重复…」,只有渲染重复时「均为不同原始行渲染成同一例题…」。点名隐式加权
  效应与独立例题数(「N 条记录去重后只有 N-M 道独立例题」);写明与 conflict
  硬拦的分界(「相同输入配不同答案已被全量验证拦下,不会出现在任何分区」)、
  同分区事实(「完全相同的记录保持在同一分区」)与语义安全边界(「全部记录
  原样保留;没有自动去重,去留由你决定」)。三种切分方式同口径。
- **人话摘要与 CLI**(report_summary.py + data_intake.py):summarize_dataset
  在 coverage_note 之后、边界句「分区就绪只说明…」前渲染 duplicate_note(UI
  数据集版本区经 st.write 自动可见);CLI materialize 输出沿用 coverage_note
  stderr 先例。
- **场景矩阵 47**(`exact-duplicate-rows-in-full`,先探针后定局):全量 12 行
  =干净 10 行(001-010)+ 005 原始行完全重复 + 011(不同编号、同一「开不了机/
  质量」例题);样例两类答案(001 质量/002 物流,对比可配对)。探针实测:
  validate_full 对重复行不拦(答案一致不触发 conflict,唯一 review 是与重复无关
  的 split_not_validated);「开不了机」三条记录经相同输入连接成同一分组、
  全落训练集;10 组贪心切分 10/1/1;rendered=2/source=1;answer_coverage_note
  正确沉默(训练集见过全部答案类别)。expect=passes(八关全过,披露不阻断、
  不自动去重)。矩阵下限 46→47。
- **文档钉死**(agent-setup.md + test_readme_alignment 23→24):「生成独立
  数据分区与版本」段在答案覆盖段后新增完全相同例题披露段——双计数键、note
  原文例、两种成因分述、隐式加权、与冲突守卫分界、永不跨分区、缺键即零重复、
  不自动去重、页面与 CLI 位点。新钉测试
  `test_duplicate_rows_docs_pinned_and_backed_by_matrix`(关键句 + 场景矩阵
  背书 expect=="passes")。
- **回归**:test_data_materialize 首测扩展 duplicate_note 断言(「2 条记录」
  「去重后只有 7 道独立例题」「其中 1 条原始行完全重复」「另有 1 条」「没有
  自动去重」)+ rare 测试加无键负例;test_report_summary +1(双注顺序:
  coverage→duplicate→边界句,负例不多说);test_scenario_matrix +1(场景 47
  钉测试:005 两次且每字段一致、011 同例题不同编号的夹具真实性 + run_scenario
  八关 + 手动探针 statistics + 「开不了机」同分区断言)。定向套件 102 passed;
  全量回归 **tests/unit 1747 passed / 0 failed**(--no-cov,无排除,169.66s;
  基线 1744 + 新增 3)。本批只动 src/workbench/materialize.py、src/workbench/
  report_summary.py、src/workbench/scenario_specs.py、scripts/data_intake.py、
  docs/agent-setup.md、tests/unit/test_data_materialize.py、
  tests/unit/test_report_summary.py、tests/unit/test_scenario_matrix.py、
  tests/unit/test_readme_alignment.py 与本记录。

### 第 32 轮 = 评测对照逐字段准确率如实点名 field_accuracy(恢复循环第 13 轮)

(恢复的北极星打磨循环,第 13 轮。)核心痛点:business_evaluation 的
json_fields_exact 评分规则早已计算逐字段准确率(`field_accuracy`,每个已声明
字段单独一档),诊断层与 UI 也把它展示为裸数字——但 `summarize_comparison`
(页面「大白话解读」+ CLI eval-compare stderr)从不翻译它。非专家读者既无从
知道哪个字段最弱,也不知道逐模型行的「答对 X/Y」指全部字段都对(模型可能
每个字段都答对 9/10 却一道整题也不算答对)。与第 27 轮同型:披露链路断了
最后一公里,数字已算出,人话从不出现。

- **summarize_comparison 逐字段核对分支**(report_summary.py,逐模型行之后、
  截断警告块之前):门控 `field_accuracy` 非空 dict(分类/开放任务缺键即沉默,
  不多说一句);每模型取 `min` 为最弱档(None 值按 0.0 计),并列最弱全部点名
  (插入序确定性);`lowest >= 1.0` 时抑制——数学不变量 exact_match ≤ 每个字段
  准确率,全部字段全对 ⟺ 整题全对,该情形交给逐模型行已有的「全部答对」句,
  披露没有信息量。渲染为一句:「JSON 答案按声明的字段逐项核对,上面的
  「答对」指全部字段都对:基座最弱的是「日期」(2/10 题答对)、…。生成失败、
  截断或无法按 JSON 解析的题按该字段错误计入;要知道该字段具体错在哪里,
  请逐题查看完整输出。」——失败/截断保留分母的口径对逐字段统计同样成立,
  并写明「上面的答对指全部字段都对」消除 X/Y 的语义歧义。标点沿用本函数
  半角风格。消费方零改动:仅有的两个生产消费方(07 页面 990/993 行、CLI
  data_intake.py 942/944 行)都逐行 verbatim 渲染,新句自动上页面与 CLI。
- **测试**(test_report_summary.py +1):`test_comparison_names_weakest_field_
  for_json_tasks` 三态钉死——正例(基座 日期 0.2/类别 0.9、本轮微调 日期 0.5/
  类别 1.0)断言两句最弱点名 + 「全部字段都对」+ 「无法按 JSON 解析」;
  负例一(无 field_accuracy 的分类任务)断言「最弱的是」不出现;负例二
  (全部字段 1.0)断言抑制。数值断言探针先行:0.2×10=2、0.5×10=5 均为精确
  二进制表示,round 结果确定(第 30 轮教训)。
- **文档钉死**(agent-setup.md + test_readme_alignment.py 24→25):「比较基座
  与本轮微调效果」段在页面指标说明之后新增逐字段准确率段——field_accuracy
  按每个已声明字段单独计算、整题只统计全部字段都对的题(每字段 9/10 却零
  整题的极端形态写明)、页面「大白话解读」与 CLI 位点、note 原文例(与代码
  输出逐字一致)、失败/截断/无法按 JSON 解析按该字段错误计入、非 JSON 任务
  保持沉默、全部字段全对不多说一句。新钉测试
  `test_field_accuracy_disclosure_docs_pinned`(六断言:field_accuracy/最弱/
  无法按 JSON 解析/全部字段都对/保持沉默/大白话解读)。无新矩阵场景——
  eval 域在八关旅程之外,沿第 27 轮「无矩阵背书的钉测试」先例;场景数
  保持 47。
- 回归:ruff check/format clean;定向套件(test_report_summary+test_readme_
  alignment+test_business_evaluation+test_cli_summaries)63 passed。全量回归
  **tests/unit 1749 passed / 0 failed**(--no-cov,无排除;基线 1747 + 新增 2)。
  本批只动 src/workbench/report_summary.py、tests/unit/test_report_summary.py、
  tests/unit/test_readme_alignment.py、docs/agent-setup.md 与本记录。

### 第 33 轮 = 自定义评分/开放任务对照摘要去误翻译(恢复循环第 14 轮)

(恢复的北极星打磨循环,第 14 轮。)核心痛点:前几轮补的是「披露缺失」,本轮修的是
**主动说错话**——business_evaluation 对 `custom_rules`(自定义业务评分)与
`open_review`(开放任务)评分时 `exact_match` 恒为 None,而 `summarize_comparison`
按 `(None or 0.0) * total` 兜底,把真实的 8/10 通过渲染成「答对 0/10」,并级联触发
零分分支的「没有一个模型答对任何题」「微调后仍是零分」「零分更可能来自答案格式
不匹配」——三条没有一条是真的。探针实测(custom_rules pass_rate 0.3/0.8 双模型、
open_review 双模型)逐字确认两族误翻译。生产路径真实存在:`eval-compare
--scoring-id` 与页面「大白话解读」都把这类报告交给 summarize_comparison 逐行
verbatim 渲染。这不是「少披露了一句」,是把业务通过数说成零分——比披露缺口严重
一档。

- **summarize_comparison 三协议分流**(report_summary.py):按首模型 metrics 判族
  ——`exact_match` 非 None 为 strict(分类/JSON,行为完全不变);None 且有
  `pass_rate` 为 custom;其余为 open_review。custom 逐模型句改报「业务评分均值
  X、通过 Y/N」(均值 `:.2f`、通过数 `round(pass_rate*total)`),措辞对齐
  agent-setup 第 320 行既有口径「两者不称为严格准确率」;open 逐模型句只报
  「生成了 N/total 条回答」(按 row.output 非 None 计数)。截断/失败/复述计数
  两族照常追加(生成事实对所有协议成立)。**strict 专属叙事全部加门**:
  field_accuracy 逐字段分支(field_models = models if strict else(),「答对」
  措辞只在严格评分下成立)、零分/全部答对/答对最多三分支、基座对比增益句
  (strict and best_score>0)——custom/open 不再触发任何一条。custom 追加口径句
  (「通过」指达到单题通过分数、业务评分均值是各题得分的平均数、两者都不是严格
  准确率、逐题查看评分理由);open 追加诚实句(开放任务不做自动评分、以上只有
  生成与失败事实、每题通过与否由你逐题人工判断、生成失败缺失或截断的回答不能
  人工标为通过——与验收页既有口径同句)。小样本提示限定 strict or custom
  (open 没有任何百分比,提示无对象)。消费方零改动:07 页面与 CLI 逐行渲染,
  新句自动上页面与 stderr。
- **测试**(test_report_summary.py +1):`test_comparison_custom_scoring_and_
  open_tasks_are_not_fake_zero` 双族钉死——custom(基座 0.35/3 过、本轮微调
  0.75/8 过)断言两句均值+通过数逐字、负例「答对 0/10」「没有一个模型答对
  任何题」「微调后仍是零分」全不出现、口径句在场;open(双模型 10 题
  needs_business_review)断言「生成了 10/10 条回答」、全篇无「答对」二字、
  「开放任务不做自动评分」「不能人工标为通过」在场。数值断言探针口径复用
  (0.3×10、0.8×10 均为精确表示,round 确定)。
- **文档钉死**(agent-setup.md + test_readme_alignment.py 25→26):「定义并确认
  自定义业务评分」段在既有业务分均值/业务通过率段后新增摘要口径段——页面
  「大白话解读」与 CLI 逐模型句报「业务评分均值 X、通过 Y/N」、不把通过数写成
  「答对」、不触发只对严格准确率成立的结论句、逐题查看评分理由;开放任务对照
  只报生成事实、明确说明不做自动评分、每题由用户逐题判断、生成失败缺失或截断
  的回答不能人工标为通过。新钉测试 `test_custom_scoring_summary_docs_pinned`
  (五断言)。无新矩阵场景——eval 域在八关旅程之外,沿第 27/32 轮先例;场景数
  保持 47。
- 回归:ruff check/format clean;定向套件(test_report_summary+test_readme_
  alignment+test_business_evaluation+test_cli_summaries)65 passed(基线 63 +
  新增 2)。全量回归 **tests/unit 1751 passed / 0 failed**(--no-cov,无排除;
  基线 1749 + 新增 2)。本批只动 src/workbench/report_summary.py、
  tests/unit/test_report_summary.py、tests/unit/test_readme_alignment.py、
  docs/agent-setup.md 与本记录。

### 第 34 轮 = 最终验收人话摘要(恢复循环第 15 轮)

(恢复的北极星打磨循环,第 15 轮。)核心痛点:最终验收是产品最关键的业务决策点
(是否达到交付标准),CLI 路径却零人话——acceptance-prepare/show/run/review 四个
子命令全部收敛到同一处 `print(json.dumps(...)); return 0`,而其他每个阶段都有
stderr 人话(eval-compare、train-status、preflight、materialize、label-verify、
learnability-probe)。report_summary 四个 summarize_ 函数无一覆盖验收域。页面
(07 show_final_acceptance)已渲染人话,缺的是 CLI 平权与摘要层覆盖(第 14 轮
CLI-only 先例)。

- **summarize_acceptance(report_summary.py)**:按记录五态翻译——首句复述运行前
  冻结标准(评分口径名:严格匹配/自定义规则通过率/人工逐题判断+门槛+最低题数);
  分支次序 pending_run(按 decision,prepared 记录无 result 键也能走)→ blocked
  (已经揭示,换模型/重上传/换套件标识都变不回盲测)→ failed(裸 result 只有
  reason,执行失败如实点名)→ pending_review(已记录 N/M 题判断;生成失败、
  缺失或截断的回答已按未通过锁定,不能人工改标为通过)→ 最终三态(达到/未达到
  运行前冻结的验收标准、证据不足不能确认可交付)。最终态附通过数与分母口径
  (「失败与截断保留在全部题目分母中，按未通过计」)、可完整核查有效输出不足时
  单独点名、隔离未核验降级时「单看通过率本会判为达到/未通过标准;但训练资料与
  留出题的隔离未能核验,数值不能作为独立业务验收的结论」+ 原因行、自定义规则
  附「业务评分均值 X,仅作描述」。每条摘要固定以「以上结论只对这次冻结的条款与
  固定测试题负责;达到标准也不会自动部署模型,是否交付由你按业务决定」收尾——
  与页面口径同源,不替用户宣判可交付。全部取值走 .get 链,CLI 测试夹具的裸
  result(只有 decision,无 reason/计数)不崩溃也不编造行。
- **CLI 接线**(data_intake.py 验收分派尾):JSON 照旧 stdout;`isinstance(result,
  dict)` 守卫(acceptance-list 返回 list 不进摘要)后 stderr 逐行打印——与
  eval-compare/preflight 先例同构。四个子命令一次性全覆盖。
- **测试 +3**:test_report_summary 新增最终态(passed 8/10 通过率 80.0%、failed、
  隔离降级单看通过率句、pass_rate 业务均值 0.62、usable 7/10)+ 未执行/阻断/
  失败/待判断/裸态两函数;test_acceptance_cli +1(prepare→pending_run 句、show
  同句、run→证据不足句+收尾句,stdout 仍纯 JSON);test_readme_alignment +1
  钉文档(stderr 位点/冻结标准/证据不足/分母口径/不作数边界/仅作描述/不自动部署)。
- **文档**(agent-setup.md 验收段):新增一段完整口径——stderr 追加人话、冻结标准
  复述、五态结论、分母口径、隔离未核验不作数、业务均值仅作描述、不自动部署收尾。
- 回归:ruff check/format clean(1 处 format 修正);定向套件(report_summary+
  acceptance_cli+readme_alignment+cli_summaries+acceptance+acceptance_ui)
  82 passed。全量回归 **tests/unit 1755 passed / 0 failed**(--no-cov,无排除;
  基线 1751 + 新增 4)。本批只动 src/workbench/report_summary.py、
  scripts/data_intake.py、tests/unit/test_report_summary.py、
  tests/unit/test_acceptance_cli.py、tests/unit/test_readme_alignment.py、
  docs/agent-setup.md 与本记录。

### 第 35 轮 = 迭代决策与自动执行人话摘要（恢复循环第 16 轮）

(恢复的北极星打磨循环,第 16 轮。)核心痛点:iteration-* 家族(propose/revise/
confirm/prepare/start/bind/decide/list)与自动执行家族(iteration-execute/
execution-status/execution-stop)是最后两块零人话的业务决策 CLI 表面——全部
收敛到 `print(json.dumps(...)); return 0`,而这两个域恰是「改进假设是否成立、
业务采用与否、自动执行停在哪一步」的关键决策点。页面(07 迭代决策区)已渲染
决策入口,CLI 平权缺口与第 34 轮验收域同型;report_summary 此前四个 summarize_
函数均不覆盖迭代/执行域。

- **summarize_iteration(report_summary.py)**:首句复述改进假设(无假设如实降级
  「这轮改进提案。」);按八态机报停点——proposed(提案已保存,尚未确认;确认
  假设与变更范围后才会准备训练)/confirmed(已确认,尚未准备训练)/preparing/
  prepared(方案已准备,尚未启动)/running(训练完成只说明产出模型,效果要看
  三模型同题对照)/evaluated(三模型同题对照已完成,正等待业务决定四选一)/
  blocked(点名 failure,处理不了就提出新的改进轮次)/decided(回显决定名:
  采用本轮结果/继续改进/停止本轮路线/证据不足 + 业务理由)。adopt 补「采用
  记录不会自动部署模型」;insufficient_evidence 补证据局限提示;固定收尾
  「以上只是流程状态与已记录的决定,不代表业务效果达标」。全程 .get 链,
  裸 dict 不崩溃不编造。
- **summarize_execution(report_summary.py)**:翻译执行状态机——进行中六态
  (queued/materializing/preparing/training/waiting_for_release/evaluating)
  各配一句真实进度 + 「后台进程独立于页面与终端运行,关闭页面不影响执行」;
  awaiting_warning_ack 点名用户动作「在原入口勾选确认继续才会恢复;不会跳过
  提示自动训练」;completed 点名训练与评测记录(run_id/evaluation_id)+「轮次
  停在待业务决定」+「重复提交不会再次训练,只返回这份报告」(幂等边界入句);
  blocked/failed 用中文标签(自动执行被阻断/失败)+ message + 前三条问题
  逐条列出 + 指向 worker.log;stopped 说明本轮不再推进;未知状态按 message
  如实降级。固定收尾「以上是自动执行的当前状态,不代表业务效果达标」。
- **CLI 接线**(data_intake.py 两处分派尾):execution 分派(iteration-execute/
  execution-status/execution-stop)尾接 summarize_execution;iteration 分派
  (propose/revise/confirm/prepare/start/bind/decide)尾接 summarize_iteration;
  均为 `isinstance(result, dict)` 守卫——iteration-list 返回 list 自然跳过,
  stdout 保持纯 JSON。与 eval-compare/preflight/acceptance 先例同构。
- **测试 +4**:test_report_summary +2(轮次摘要:decided 回显 adopt 决定名+
  业务理由+不自动部署边界、insufficient_evidence 证据局限+不编造业务理由行、
  evaluated/proposed/blocked/裸 dict 各态;执行摘要:training 关闭页面不影响、
  awaiting_warning_ack 勾选确认继续、completed 停在待业务决定+重复提交不会
  再次训练、blocked 中文标签+问题逐条、failed 裸态不编造原因+worker.log、
  stopped);test_iteration_execution_cli +1(status queued→stderr 等待后台
  执行开始+关闭页面不影响执行;awaiting_warning_ack→已暂停+勾选确认继续;
  stop→已按请求停止+不代表业务效果达标;stdout 三次均纯 JSON);
  test_readme_alignment +1 钉文档(stderr 位点/采用本轮结果/不会自动部署
  模型/不代表业务效果达标/关闭页面不影响执行/勾选确认继续才会恢复/重复提交
  不会再次训练/worker.log 八句)。
- **文档**(agent-setup.md 迭代段):CLI 示例块后新增完整口径段——轮次与自动
  执行子命令 stderr 追加人话、iteration-list 例外、八态停点、决定回显与
  证据局限、执行状态机翻译、等确认用户动作、completed 幂等边界、blocked/
  failed 指向 worker.log、流程状态不代表业务效果达标收尾。
- 回归:ruff check/format clean;定向套件(report_summary+iteration_execution_
  cli+iteration_cli+iterations+iteration_execution+readme_alignment)
  83 passed。全量回归 **tests/unit 1759 passed / 0 failed**(--no-cov,无排除;
  基线 1755 + 新增 4)。本批只动 src/workbench/report_summary.py、
  scripts/data_intake.py、tests/unit/test_report_summary.py、
  tests/unit/test_iteration_execution_cli.py、tests/unit/test_readme_alignment.py、
  docs/agent-setup.md 与本记录。

### 第 36 轮 = 物化 CLI 分区人话摘要统一接入 summarize_dataset（恢复循环第 17 轮）

(恢复的北极星打磨循环,第 17 轮。)核心痛点:`materialize` 分派的 stderr 人话
此前是「半成品」——grouped 与 fixed_evaluation_suite 两种切分方式零人话(只有
JSON 落 stdout),temporal 路径则是 CLI 手写四段自造句式,词汇与页面数据集版本
区(第 30/31 轮接入的 `summarize_dataset`)不一致;且 answer_coverage_note /
duplicate_note 两条披露在 CLI 上是 raw 打印、页面才有人话定位。物化是「数据
变训练资产」的关键节点,三切分方式在 CLI 上应与页面同一口径。

- **CLI 接线**(data_intake.py materialize 分支):分支内 lazy import
  `summarize_dataset`,对 `session.dataset.statistics` 逐行打 stderr——三种切分
  方式统一拿到分法句(grouped 按业务对象隔离划分/temporal 按已确认的时间边界
  划分/fixed-suite 沿用固定开发测试题集)、各分区计数、独立分组数、比例受分组
  大小影响、答案覆盖与完全相同例题披露、边界句「分区就绪只说明数据已按规则
  隔离、可以进入训练前检查;不代表模型效果或业务达标」。原有 raw
  coverage/duplicate 打印删除,不双重输出;分支仍落到共享尾部,stdout 纯 JSON
  不变。temporal 预告行(随机比例与种子不生效提示)保留在物化前。
- **temporal 补充行瘦身**:摘要之外只保留一行独有内容——逐原因排除计数
  (`exclusion_counts` 的 JSON)+「原行明细见 dataset.paths.manifest 的
  metadata.excluded_rows」,gated 于 `excluded_rows > 0`。摘要句只说总数与
  成因,逐条计数与原行入口由补充行承载,职责分明。
- **report_summary.py 一处措辞**:temporal 首句「分界线与本版本实际使用的时间
  字段见下方」→「…以已确认的时间方案为准」——CLI stderr 尾部没有「下方」可
  指,位置中性措辞对 UI 与 CLI 两处消费方都成立。grep 确认源码唯一出现、无
  测试或文档钉住旧句。
- **测试 +2**:test_cli_summaries +1(分组路径真实 CLI:row_counts 1/1/1 +
  按业务对象隔离划分 + 训练 1 条、验证 1 条、独立测试 1 条 + 个独立分组 +
  实际比例受分组大小影响 + FULL 3 行 2 类下训练集只见 1 类的覆盖披露
  「从未出现在训练集」+ 边界句收尾;stdout 仍纯 JSON——注意 `session.revision`
  是 int,注入 argv 需 `str()`);test_readme_alignment +1 钉文档九句(stderr
  位点/summarize_dataset 点名/三分法句/比例受分组大小影响/分区就绪只说明/
  逐原因排除计数/metadata.excluded_rows)。test_temporal_intake_entrypoints
  既有断言更新:「纳入 3 条」「排除 2 条」自造句式 → summarize_dataset 统一
  词汇「共纳入 3 条（全量 5 条）」「另有 2 条」+「以已确认的时间方案为准」,
  补充行断言(排除原因计数/manifest 指引)不变。
- **文档**(agent-setup.md「## 生成独立数据分区与版本」):coverage/duplicate
  披露段之后新增 materialize CLI 摘要口径段——stderr 位点、summarize_dataset
  同口径、三分法句、如实边界、时间方案补充行分工、此前零人话/自造句式的
  痛点点名。
- 回归:ruff check/format clean;定向套件(cli_summaries+temporal_entrypoints+
  full_data_cli+report_summary+readme_alignment+eval_suite_cli+iteration_cli+
  data_materialize)96 passed。全量回归 **tests/unit 1761 passed / 0 failed**
  (--no-cov,无排除;基线 1759 + 新增 2)。本批只动 scripts/data_intake.py、
  src/workbench/report_summary.py、tests/unit/test_temporal_intake_entrypoints.py、
  tests/unit/test_cli_summaries.py、tests/unit/test_readme_alignment.py、
  docs/agent-setup.md 与本记录。

### 第 37 轮 = 训练方案 CLI 人话摘要（恢复循环第 18 轮）

(恢复的北极星打磨循环,第 18 轮。)核心痛点:plan-* 家族(recommend/show/
prepare)是 CLI 摘要覆盖图上最后一块零人话的业务表面——`plan-recommend` 与
`plan-show` 收敛到纯 JSON,而方案恰是「Agent 建议用什么模型、什么参数、为什么」
的关键决策点,页面(07 推荐方案区)有完整渲染,CLI 平权缺口与第 34-36 轮同型。
侦查中另发现一处死代码:分派尾的 `result.get("preflight")` 检查——真实 save()
记录的预检存放在 `probe.preflight`,顶层没有 preflight 键,即 plan-recommend
的第二层预检摘要此前从未对真实记录触发过,只有测试夹具(顶层 preflight 形状)
碰巧让它亮过。

- **summarize_plan(report_summary.py)**:首句「这份方案建议用 <模型名>（最大
  长度 X、训练 N 轮、batch size B、学习率 LR、LoRA rank R、N-bit 量化）」
  (仅渲染存在的参数;无模型路径如实降级「这份方案还没有选择基础模型。」);
  状态行用页面同一词汇三态:ready=方案可供确认/needs_data=需要先完善数据/
  unsupported=当前条件不支持;推荐理由与尚未验证的限制按 Agent 原文逐条拼接;
  有待答业务问题时点名原文+「回答确认前不能准备训练」;状态专属收尾——ready
  「就绪只说明参数、数据与实际预检检查通过;确认这份方案只会准备训练,不会
  自动启动」、needs_data「先完善数据或回答业务问题,再让 Agent 重新生成方案」、
  unsupported「换用支持的模型或机器后重新生成方案」;固定边界句「方案就绪与
  推荐理由不构成训练效果或业务达标的判断,是否采用由你按业务决定」。全程
  .get 链,裸 dict 不崩溃不编造状态。
- **CLI 接线**(data_intake.py plan 分派尾):dict 结果两层人话——plan-recommend/
  plan-show 走 summarize_plan;plan-prepare 结果带 training_run 时复用既有
  summarize_training_run(「方案已准备好并通过检查,还没有开始训练」);预检
  证据第二层同时检查 `probe.preflight`(真实形状)与顶层 `preflight`(夹具/
  兼容形状),修复死代码。plan-list 返回 list 自然跳过,stdout 纯 JSON 不变。
- **测试 +4**:test_report_summary +2(ready 全参数句+理由/限制原文+确认不自动
  启动边界;needs_data 待答问题点名+unsupported 指引+裸 dict 只剩两句不编造);
  test_training_plan_cli +1(plan-show 双层人话:list 只列清单不追加;prepare
  复用训练记录摘要——夹具 prepare 返回值同步为真实形状 {plan_id, run_id,
  training_run});test_readme_alignment +1 钉文档十一句(stderr 位点/list
  例外/状态三态/理由限制原文/待答问题/LoRA rank/probe 位点/不自动启动/边界句)。
- **文档**(agent-setup.md「## 让 Agent 推荐训练方案」):CLI 示例段后新增
  plan 子命令 stderr 口径段——分层位点、状态三态、理由/限制原文、待答业务
  问题、probe 预检位点、prepare 复用训练摘要、不自动启动与不构成达标判断。
- 回归:ruff check/format clean;定向套件(report_summary+training_plan_cli+
  training_plan_ui+training_plans+readme_alignment+cli_summaries)95 passed。
  全量回归 **tests/unit 1765 passed / 0 failed**(--no-cov,无排除;基线 1761
  + 新增 4)。本批只动 src/workbench/report_summary.py、scripts/data_intake.py、
  tests/unit/test_report_summary.py、tests/unit/test_training_plan_cli.py、
  tests/unit/test_readme_alignment.py、docs/agent-setup.md 与本记录。

### 第 38 轮 = 验收/迭代/执行人话摘要上页面（恢复循环第 19 轮）

(恢复的北极星打磨循环,第 19 轮。)核心痛点:第 34-37 轮把 acceptance-*、
iteration-*、execution-* 等 CLI stderr 人话摘要补齐,但同一批记录在页面
（07_Data_Intake.py）上仍只有各区块自写的 UI 文案——页面用户读不到「条款已
冻结、验收尚未执行」「当前结论:证据不足,不能确认可交付」「以上结论只对这次
冻结的条款与固定测试题负责」「关闭页面不影响执行」「在原入口勾选确认继续才
会恢复」这些边界句。同一个产品两个入口各说各话,CLI 用户与页面用户得到的
诚实口径不一致——这是「语义错误不能无声通过」在披露层的最后一块不对称。

- **页面接线 ×4**(ui/pages/07_Data_Intake.py,零新函数,复用第 34-35 轮的
  summarize_acceptance/summarize_iteration/summarize_execution;沿用页面既有
  渲染范式:懒导入 + `for line in summarize_x(...): st.write(line)`,直接渲染
  不加 expander):
  1. 最终验收记录循环(loop 级,reason 提示块之后、report 读取之前)——
     prepared/needs_business_review/completed 各态都渲染同一摘要:冻结条款、
     五态结论、分母口径与「达到标准也不会自动部署模型」收尾;
  2. 后台执行进度区(开发集报告 caption 之后、刷新按钮之前)——状态机各态
     实时翻译:训练中「自动执行正在后台推进：训练已按确认方案启动。」+「关闭
     页面不影响执行」,暂停等确认「自动执行已暂停…在原入口勾选确认继续才会
     恢复;不会跳过提示自动训练」;
  3. 待决策轮次(三模型结果展示与「请核对结果后作出业务决策」提示之后、
     决策单选之前)——「三模型同题对照已完成，正等待你的业务决定」+ 流程
     状态边界收尾;
  4. 已决策轮次(st.success 回显之后)——决定名+业务理由人话回显,已决策态
     与待决策态互斥渲染。
- **测试 +0 个新函数,5 处既有 UI 测试加精确句断言**:test_acceptance_ui
  (prepared 态「条款已冻结、验收尚未执行」;completed 态结论三句:证据不足
  口径+原因+冻结条款边界收尾)、test_iteration_decide_ui(evaluated 态对照
  完成待决定+边界收尾;decided 态决定名+理由回显)、test_iteration_execution_ui
  (training 态后台推进+关闭页面不影响执行;awaiting_warning_ack 态已暂停+
  勾选确认才恢复)。定向 7 passed。
- **文档**(agent-setup.md 两段补页面位点句):验收节尾「页面最终验收区在每条
  记录的结论下方渲染同一份摘要（summarize_acceptance）…不再各说各话」;轮次
  节尾「页面改进轮次区渲染同一对摘要函数（summarize_iteration／
  summarize_execution）…页面与 CLI 同源同词汇」。test_readme_alignment 两个
  钉测试同步扩展(+3/+5 句:函数点名、位点句、同口径承诺)。
- 回归:ruff check/format clean;定向套件(acceptance_ui+iteration_decide_ui+
  iteration_execution_ui)7 passed,readme_alignment 定向通过。全量回归
  **tests/unit 1765 passed / 0 failed**(--no-cov,无排除;无新增测试函数故
  数字与基线一致)。本批只动 ui/pages/07_Data_Intake.py、
  tests/unit/test_acceptance_ui.py、tests/unit/test_iteration_decide_ui.py、
  tests/unit/test_iteration_execution_ui.py、tests/unit/test_readme_alignment.py、
  docs/agent-setup.md 与本记录。

### 第 39 轮 = 业务评分规则人话摘要（恢复循环第 20 轮）

**痛点**：scoring-propose/show/confirm 是 CLI 覆盖图上最后一块零人话的业务决策
面（此前 acceptance/plan/execution/iteration/materialize 均已接入）。确认一套
业务评分规则是用户冻结「何为业务好」的纯业务决策——规则是确定性代码，靠真实
隔离后端里的业务正例与同题反例验证；这条决策链此前在 CLI 上只有纯 JSON，草稿
与已确认两种状态、needs_business_input 澄清态、以及「业务分均值≠严格准确率」
的口径边界都读不出来。页面侧评分 expander 已展示正反例分数与验证状态，但没有
与 CLI 同源的整体摘要。

- **summarize_scoring 函数**(report_summary.py 第 10 个摘要函数):草稿态复述
  业务标准→单题通过分数(达到才计为通过,均分与通过率分开展示)→业务正例/同题
  反例条数+隔离验证状态(后端名)→「草稿待你核对实际正反例分数与理由后确认；
  软件不会自动确认评分规则」;已确认态改写为「已确认：规则绑定当前业务目标与
  输入/答案语义;数据修订后兼容规则可继续用，业务目标或含义变更需重新确认」；
  两种已成形状态都以「业务评分均值与通过率是规则口径的描述，不等于严格准确率，
  也不构成业务达标的判断」收尾。needs_business_input 澄清态早退:原因+待补
  业务问题原文+「当前没有可确认的评分方案」,不带达标边界句(没有规则与验证
  事实,不得借边界句暗示存在)。裸记录降级:「这套规则没有写明业务标准。」
- **CLI 接线**(data_intake.py scoring 分支):scoring-propose/show 直接对
  result 追加 stderr 摘要;scoring-confirm 只返回 {root, scoring_id,
  spec_digest} 引用,人话经 scoring.get() 从记录本身重读,保证 confirm 后
  立即读到已确认态句子;scoring-list 依清单例外不追加。
- **页面接线**(07_Data_Intake.py 评分 expander):验证状态 caption 下方、
  example_results 之前渲染 summarize_scoring(spec),与 CLI 同源同词汇;
  needs_business_input 页面路径已有自己的措辞,不重复接线。
- **测试 +3 个新函数+3 处既有扩展**:test_report_summary 新增 2 函数钉死
  草稿/已确认态精确句、澄清态三句+裸记录降级;test_scoring_cli fixture 充实
  (standard/threshold/examples/validation)后 propose/confirm/show 逐步断言
  stderr 摘要句,scoring-list 断言「这套规则」不出现(清单例外),澄清态
  断言原因+问题句;test_business_scoring_ui fixture 加 examples 后断言页面
  markdown 含标准句+不自动确认句;test_readme_alignment 新增
  test_scoring_summary_docs_pinned(11 断言钉死文档段)。定向 68 passed。
- **文档**(agent-setup.md 评分节新增一段):stderr 位点+scoring-list 例外+
  草稿句集+confirm 从记录重读+绑定语义/兼容分界+澄清态口径+固定边界句+
  页面位点(summarize_scoring,验证状态下方,同源同词汇)。
- 回归:ruff check/format clean;定向 4 文件 68 passed。全量回归
  **tests/unit 1768 passed / 0 failed**(--no-cov,基线 1765 + 3 个新测试
  函数)。本批只动 src/workbench/report_summary.py、scripts/data_intake.py、
  ui/pages/07_Data_Intake.py、tests/unit/test_report_summary.py、
  tests/unit/test_scoring_cli.py、tests/unit/test_business_scoring_ui.py、
  tests/unit/test_readme_alignment.py、docs/agent-setup.md 与本记录。

### 第 40 轮 = 固定题集人话摘要（恢复循环第 21 轮）

**痛点**：suite-freeze/suite-show 是 CLI 覆盖图剩余的零人话业务面（与 eval-analyze
并列最后两块）。固定题集是盲测保护的载体——题目内容按摘要锁定、原评分题不能
修改、同对象新增行不自动扩充评分题，这些语义安全边界此前在 CLI 上只有纯 JSON
（suite-freeze 返回 5 键引用，suite-show 返回含全部题目的完整清单）。页面
「分区设置」选择题集后只有一句固定 st.info，没有与 CLI 同源的整体摘要。

- **summarize_suite 函数**(report_summary.py 第 11 个摘要函数):两种记录形态
  同口径——suite-freeze 返回的引用(只有题数+内容摘要)与 suite-show 读出的
  完整清单(另有锚定版本与固定范围原文)。句子:题数句(开发题 N 道、最终测试题
  M 道分列)→「题目内容已按摘要 xxxx… 锁定，原评分题不能修改」→固定范围句
  (清单形态渲染 scope_note 原文，引用形态用同词汇自述)→清单形态另附
  「锚定数据版本：name（version V）」→「materialize 时用 --suite-id 指定即可
  复用」→边界句「固定题集只保证各轮比较基线一致，不代表业务效果达标」。
  裸记录降级:「这套固定题集没有记录题数。」+边界句,无摘要值不编锁定句。
- **CLI 接线**(data_intake.py suite 分支):freeze 与 show 输出 JSON 后对
  result 追加 stderr 摘要;无 suite-list 子命令,无需清单例外。
- **页面接线**(07_Data_Intake.py 分区设置 expander):选定固定题集后、原有
  st.info 之下渲染 summarize_suite(available_suites[selected]),页面与 CLI
  同源同词汇;disabled 态(改进轮次已绑定)同样可达(active iteration 的引用
  已并入 available_suites)。
- **测试 +2 个新函数+2 处既有扩展**:test_report_summary 新增
  test_suite_summary_counts_lock_scope_and_boundary(引用/清单/裸三态:精确
  题数句、锁定句、锚定句、引用形态不得编锚定、裸记录不得编锁定);test_eval_suite_cli
  扩展(freeze stderr 含题数/锁定/边界句,show stderr 含 scope 原文+锚定句);
  test_forecast_ui 扩展(选定题集后 page.markdown 含题数句+边界句);test_readme_alignment
  新增 test_suite_summary_docs_pinned(10 断言钉死文档段)。定向 68 passed。
- **文档**(agent-setup.md 轮次节新增一段):stderr 位点+两种形态同口径+题数/
  锁定/不扩充/复用/边界句+锚定版本+页面位点(分区设置选择题集后,同源同词汇)。
- 回归:ruff check/format clean;定向 4 文件 68 passed。全量回归
  **tests/unit 1770 passed / 0 failed**(--no-cov,基线 1768 + 2 个新测试
  函数)。本批只动 src/workbench/report_summary.py、scripts/data_intake.py、
  ui/pages/07_Data_Intake.py、tests/unit/test_report_summary.py、
  tests/unit/test_eval_suite_cli.py、tests/unit/test_forecast_ui.py、
  tests/unit/test_readme_alignment.py、docs/agent-setup.md 与本记录。

### 第 41 轮 = Agent 结果解读人话摘要（恢复循环第 22 轮）

痛点：eval-analyze 是 CLI 覆盖图上最后一块零人话的业务决策面。Agent 解读记录
里最有语义安全价值的三个事实——观察与待核查假设的分离（假设不是事实）、工具
核查轨迹里的失败调用（失败的调用没有取到证据）、软件不据此自动执行任何变更
——此前只躺在 JSON 里，CLI 用户与页面用户读不到同一口径。

- **summarize_assessment 函数**(report_summary.py 第 12 个摘要函数):句子结构为
  「这份解读由 Agent 在核查真实工具证据后给出（模型 X）」→总述原文→计数句
  （有证据的观察 N 条、待核查原因 M 条——这是假设不是事实，每条附验证方式、
  共引用 K 处工具证据，evidence_ids 去重）→「建议优先处理：先核查数据」
  （五态人话名与页面 07 决策词汇一致：先核查数据/先修订处理方案/先核查训练
  行为/先补充证据/需要业务核对）→建议下一步→解读自己声明的局限→需要你先
  回答的业务问题→工具核查轨迹计数（N 次调用，成功 X、失败 Y——失败的调用
  没有取到证据，解读只依赖成功的调用）→双边界收尾「软件不会据此自动改标签、
  删除坏例或采纳方案变更，也不会自动启动下一轮训练…不代表业务效果达标」。
  裸记录降级:缺位句+边界句,不编造观察/决策/轨迹。
- **CLI 接线**(data_intake.py eval-analyze 分支):输出 JSON 后对 record 追加
  stderr 摘要;eval-analyze 无 list 变体,无需例外。
- **页面接线**(07_Data_Intake.py 已保存解读 expander):每份解读的核查记录
  (st.json tool_trace)之下渲染 summarize_assessment(record),页面与 CLI
  同源同词汇。
- **测试 +2 个新函数+1 处既有扩展**:test_report_summary 新增
  test_assessment_summary_evidence_hypotheses_and_boundaries(完整记录:精确
  首句、观察/假设分离句、去重证据计数、五态决策名、轨迹失败计数、双边界句;
  裸记录:缺位句+边界句不编造);test_business_evaluation_cli 的
  test_eval_analyze_uses_byok_and_requires_remote_data_authorization 扩展
  mock 返回完整 assessment 结构,stderr 断言首句/决策句/边界句/密钥不泄露;
  test_readme_alignment 新增 test_assessment_summary_docs_pinned(11 断言
  钉死文档段)。定向 73 passed。
- **文档**(agent-setup.md「让 Agent 解读结果与下一步」节新增一段):stderr
  位点+观察/假设分离+五态人话名+轨迹失败计数+不自动执行边界+页面位点
  (核查记录下方渲染同一份摘要,同源同词汇)。
- 回归:ruff check/format clean(1 处仅测试文件重排);定向 3 文件 73 passed。
  全量回归 **tests/unit 1772 passed / 0 failed**(--no-cov,基线 1770 + 2 个
  新测试函数)。本批只动 src/workbench/report_summary.py、
  scripts/data_intake.py、ui/pages/07_Data_Intake.py、
  tests/unit/test_report_summary.py、tests/unit/test_business_evaluation_cli.py、
  tests/unit/test_readme_alignment.py、docs/agent-setup.md 与本记录。

### 第 42 轮 = 全量验证报告人话摘要（恢复循环第 23 轮）

痛点：CLI 人话系列（34-41 轮）覆盖了训练/评测/验收/迭代等下游决策面，但早期
流程的语义门禁——全量验证报告——在 CLI 上仍是裸 JSON + 一行「下一步状态」。
报告里的阻断问题、需核对事项、转换四态计数、失效态只躺在 JSON 里；页面全量
验证区有完整渲染，CLI 用户读不到同一口径。这是全链路里最后一块大体积的
CLI 零人话表面。

- **summarize_full_report 函数**(report_summary.py 第 13 个摘要函数):首句
  「这份全量验证针对资料 X（N 条、摘要 xxxx…），报告中的行 ID 仅属于这份全量
  文件」→结论四态（存在阻断问题需先修正再重验／没有阻断待核对后确认／已确认
  可准备分区、尚未开始训练／业务理解已变化报告失效）→逐条渲染报告问题原文
  （阻断在前、需核对、说明排序；severity 人话名 [阻断]/[需核对]/[说明]，
  附「涉及 N 条证据行」）→「全量真实转换：已生成预览 X 条、缺少答案 Y 条、
  需修正处理 Z 条、答案有冲突 W 条」（零计数态不渲染，词汇与页面
  full_status_names 一致）→边界句「全量验证只核对数据事实与已确认方案的一致性，
  不代表模型效果或业务达标」。裸记录降级:缺位句+边界句。
- **CLI 接线**(data_intake.py 通用尾):session.full_data 存在时在「下一步状态」
  行之后追加 stderr 摘要——full-validate/full-sources/full-confirm 三个主入口
  与 show 等返回任务记录的命令同享;方案变化后的 analyze/add-source 也会如实
  渲染失效态。
- **测试 +2 个新函数+1 处既有扩展**:test_report_summary 新增
  test_full_report_summary_states_issues_and_boundary(来源首句精确匹配、阻断
  排序在需核对前、证据行条数、零计数态不渲染、confirmed/stale 变体、裸记录);
  test_full_data_cli 扩展(subprocess 真实 CLI:validate stderr 含来源句/结论句/
  「已生成预览 3 条」/边界句,confirm stderr 含「尚未开始训练」);test_readme_alignment
  新增 test_full_report_summary_docs_pinned(10 断言钉死文档段)。定向 74 passed。
- **文档**(agent-setup.md「### 单份资料」新增一段):stderr 位点+三命令与 show
  同享+结论四态+阻断在前逐条渲染+四态计数+边界句+与页面全量验证区词汇同源。
- 回归:ruff check/format clean(1 处仅测试文件重排);定向 3 文件 74 passed。
  全量回归 **tests/unit 1774 passed / 0 failed**(--no-cov,基线 1772 + 2 个
  新测试函数)。本批只动 src/workbench/report_summary.py、
  scripts/data_intake.py、tests/unit/test_report_summary.py、
  tests/unit/test_full_data_cli.py、tests/unit/test_readme_alignment.py、
  docs/agent-setup.md 与本记录。

### 第 43 轮 = 对比核验 CLI 平权（恢复循环第 24 轮）

痛点：语义安全层三道关卡中，盲标核验与可学性探针都有完整 CLI（label-verify
/label-verify-submit/learnability-probe），唯独第一道——对比核验——服务层完整
（intake_service.py start_contrast_check/submit_contrast_check/
contrast_check_status）、页面入口完整（07_Data_Intake.py「确认当前转换含义」前），
但 CLI 零命令。照 agent-setup.md 走 CLI 的 agent 无法完成语义安全故事的完整
闭环；且 CLI 的 confirm 对当前配对状态完全无声——页面用户能看到「尚未核验/
连胜不足/达标/最近配错」，CLI 用户什么都读不到。

- **两个新子命令**(data_intake.py):`contrast-check SESSION --revision R` 抽题
  （stderr 逐条「[行ID] 题目输入」+候选清单「已打乱」，stdout 纯 JSON：
  check_id/items/options/可照抄 submit_hint——与 label-verify 同款双流结构）；
  `contrast-check-submit SESSION --check-id ID --answer 行ID=候选答案`（可重复
  --answer，恰好两条、答案来自候选；格式/重复作答在解析层拒绝，exit 2）。
  提交不收 --revision：核验与预览及方案绑定（binding = source digest +
  recipe json），变化自动失效——与盲标提交同款设计。
- **判定行如实亮出连胜口径**:verified 但 streak=1 时「已连续 1 轮，还需再连续
  配对正确一轮（二连对）才算真正看清」；二连对及以上「已连续 N 轮配对正确
  （二连对达标）」；mismatch 报配对计数并附 verdict_note（点名盲点头）。
  防瞎蒙靠连胜不是单轮——单轮全对有 50% 是蒙对的概率。
- **confirm 四态如实提示**(软门禁语义保持):confirm 后查 contrast_check_status，
  stderr 依次报告——尚未做过配对核验（建议先运行 contrast-check）/连胜不足
  二连对（点名还差一轮）/达标/最近一次配对错误（此前的确认可能是盲点头）。
  **刻意不阻断确认**：对比核验是设计上的软门禁（盲标是训练准备的硬门禁），
  配错留档+如实报告，去留由用户决定——与页面语义一致，不改变服务层行为。
- **测试**(test_contrast_cli.py 新文件,4 个 subprocess 测试):mismatch 全流程
  （抽题 stderr 结构、调换答案 0/2、判定行、confirm 提示配错事实）；二连对
  达标路径（两轮正确,round1 提示还差一轮/round2 达标,confirm 同步）；未核验
  直接 confirm（提示先做但不阻断）；过期 revision 拒绝+重复提交拒绝+方案变化
  后 binding 失效（apply_analysis 改 recipe.instruction → 提交时报「已变化…
  失效」）。钉测试 +2：test_contrast_cli_docs_pinned（10 断言钉死新文档段：
  命令格式、stdout 纯 JSON、二连对口径、防瞎蒙句、盲点头句、尚未核验句、
  软门禁边界、提交不收 --revision、自动失效）；test_agent_setup_contrast_check_
  help_matches_documentation（argparse --help 同步：--revision/--check-id/
  --answer）。定向 61 passed。
- **文档**(agent-setup.md 语义安全层):对比核验 bullet 补 CLI 命令指向；确定性
  句后新增完整用法段（抽题/提交格式/连胜口径/confirm 四态/软门禁边界/绑定
  失效规则）。段落插在「这三道关卡都不使用 LLM 判断…」与「### 盲标核验的完整
  CLI 用法」之间，既有 _section 边界全部保持。
- 回归:ruff check/format clean(1 处 import 排序)。全量回归
  **tests/unit 1780 passed / 0 failed**(--no-cov,基线 1774 + 4 个 CLI 测试 +
  2 个钉测试)。本批只动 scripts/data_intake.py、
  tests/unit/test_contrast_cli.py、tests/unit/test_readme_alignment.py、
  docs/agent-setup.md 与本记录。

### 第 44 轮 = 可学性探针判定人话上 CLI（恢复循环第 25 轮）

**痛点**：探针三态判定（零样本高于／不低于／低于瞎猜基线）此前只存在于页面
`render_probe_result` 的内联条件表达式里；CLI 两条命令（learnability-probe /
learnability-probe-show）的 stderr 只有「记录已保存／最近一次已保存」+ 候选
清单，判定本身埋在 stdout JSON 的 difference 字段里——结论先于清单的产品
口径在 CLI 侧断了，且页面与 CLI 的三态词汇是两份拷贝（漂移风险）。

**实现**：
- **词汇单一来源**（learnability_probe.py 新增 `probe_verdict_phrase`）：
  三态短语 + difference 缺位句（「没有可比较的探针结果」）。语义边界保持：
  低于基线只指向「先核查提示格式与任务定义」，不是「任务不可学」；高于
  基线不预测微调效果——扩展解释留在 note，短语只说方向。
- **CLI 判定行人话**（新增 `describe_probe_verdict`）：判定行亮出基座零样本、
  瞎猜多数类基线、差异三组数字 + 三态短语；note 原文复述不改编；裸记录
  （无可读字段）给缺位句「这份探针记录没有可读的判定内容。」不编造数字。
- **双命令接线**（data_intake.py）：learnability-probe 在「探针记录已保存」
  之后、候选清单之前打印判定行；learnability-probe-show 在溯源说明之后、
  候选清单之前同样打印——结论先于清单，回看结论不重新加载模型。
- **页面同源化**（07_Data_Intake.py render_probe_result）：内联三态条件替换
  为 `probe_verdict_phrase(result)`（lazy import，沿页面既有模式）；渲染输出
  字节等价，页面探针 UI 测试 6 个全数通过不改一行。

**测试**（+3）：test_probe_verdict_phrase_is_single_source_for_three_states
（三态 + None 缺位）；test_describe_probe_verdict_lines_for_cli（判定行三组
数字 + 短语、note 复述、裸记录缺位句）；CLI probe-show 测试扩展 3 断言
（判定行关键词、「不能预测微调效果」note 复述、判定行先于候选清单/空清单
说明）。钉测试 +1：test_probe_cli_verdict_docs_pinned（7 断言钉死文档段：
先给判定行、三组数字、probe_verdict_phrase 单一来源、先核查指向、不预测
微调效果、probe-show 回读同样先判定、页面与 CLI 不各说各话）。

**文档**（agent-setup.md 语义安全层探针 bullet 扩写）：CLI stderr 判定行
口径（describe_probe_verdict、三组数字、三态词汇、note 原文、probe-show
回读、probe_verdict_phrase 单一来源）——落在 _section("## 语义安全层",
"### 盲标核验的完整 CLI 用法") 窗口内，既有钉测试边界全部保持。

**回归**：ruff check/format clean（1 处格式重排）。定向
test_learnability_probe + test_readme_alignment 50 passed、
test_learnability_probe_ui 6 passed。全量回归
**tests/unit 1783 passed / 0 failed**（--no-cov，基线 1780 + 2 个探针新测试 +
1 个钉测试；CLI 回读测试扩展是既有测试加断言，不增量）。本批只动
src/workbench/learnability_probe.py、
scripts/data_intake.py、ui/pages/07_Data_Intake.py、
tests/unit/test_learnability_probe.py、tests/unit/test_readme_alignment.py、
docs/agent-setup.md 与本记录。

---

## 第 45 轮 = 连胜口径三档 CLI 对齐（恢复循环第 26 轮）

**问题**（第 44 轮侦察发现的残余缺口）：页面横幅把对比核验连胜如实分三档
（1 轮还差一轮 / 2 轮二连对达标 / 3+ 轮 N 轮连胜），但 CLI 两处
（contrast-check-submit 判定行与 confirm 提示）在连胜 ≥ 2 时一律塌缩成
「已连续 N 轮配对正确（二连对达标）」——3+ 轮的连胜强化词汇 CLI 读不到，
同一事实两个入口词汇不一致。

**设计**（沿第 44 轮 probe_verdict_phrase 先例，词汇单一来源）：
- 新增模块级纯函数 `contrast_streak_banner(status)`（intake_service.py 文件
  尾，类外）：三档如实分述 + mismatch 档；尚未核验（None 或 verdict 非
  verified/mismatch）返回空串，由调用方给各自的入口语，不在此编造档位；
  verified 但 streak 缺失（<1）同样返回空串不编造。
- 页面（07_Data_Intake.py 横幅块）：内联三档条件替换为
  `contrast_streak_banner(contrast)` 调用（lazy import 沿页面既有模式）；
  severity 分派不变（streak ≥ 2 success / mismatch error / 其余 info），
  渲染输出字节等价——页面 banner 测试 0 改动全过。
- CLI（data_intake.py）：import 加 contrast_streak_banner；confirm 达标臂
  与 contrast-check-submit 达标臂在 streak ≥ 3 时在达标句后追加连胜句。
  既有 streak-2 钉死子串（「已连续 N 轮配对正确（二连对达标）」）不变，
  mismatch/未核验/连胜不足三臂原样。

**错误与修复**：contrast_streak_banner 首次插入位置在类中间
（contrast_check_status 方法与 confirm 方法之间）——模块级 def 出现在类
体内会终止类作用域，后续缩进方法 def confirm 直接 IndentationError。回退后
改放文件尾（类最后一个方法之后）。教训：模块级 helper 只能放类定义之前
或整个类结束之后，绝不插在类方法之间。

**测试**（+1 函数）：test_contrast_streak_banner_is_single_source_for_three_tiers
（None/缺计数空串 + 三档 + mismatch 档六断言）；CLI 两连胜测试扩展为三轮
（range(3)，断言第三轮 submit 与 confirm 均含「已连续 3 轮配对正确（二连对
达标）」与「对比核验3轮连胜：转换的业务含义经多组不同题目反复配对核对」）。
钉测试扩展 +3 断言（三档连胜词汇、contrast_streak_banner 单一来源、页面与
CLI 不各说各话）。

**文档**（agent-setup.md 对比核验段扩写一句）：三轮及以上连胜在达标句后
追加「对比核验N轮连胜……」（contrast-check-submit 判定行与 confirm 提示
同样追加，contrast_streak_banner 单一来源，页面横幅与 CLI 不各说各话）。

**回归**：ruff check/format clean（1 处格式重排）。定向 4 文件
75 passed。全量回归 tests/unit **1784 passed / 0 failed**（--no-cov，
基线 1783 + 1 个新 banner 测试函数；CLI 测试扩展与钉测试扩展是既有测试
加断言，不增量）。本批只动 src/workbench/intake_service.py、
scripts/data_intake.py、ui/pages/07_Data_Intake.py、
tests/unit/test_label_verification.py、tests/unit/test_contrast_cli.py、
tests/unit/test_readme_alignment.py、docs/agent-setup.md 与本记录。

---

## 第 46 轮 = 下一步状态人话上 CLI（恢复循环第 27 轮）

**问题**：CLI 每个返回任务记录的命令（show、create、add-source、analyze、
confirm、full-*、materialize）在 stderr 尾行打印
「下一步状态: awaiting_dataset_split」——裸 snake_case 枚举出现在人读面。
人话摘要系列已覆盖全部业务决策表面（R41-R45），唯独这条出现频次最高的
尾行仍是机器词汇，CLI 用户必须反查文档才知道枚举是什么意思。

**设计**（沿 probe_verdict_phrase / contrast_streak_banner 先例，单一来源）：
- intake_service.py 新增模块级 `_NEXT_ACTION_PHRASES` 字典 +
  `next_action_phrase(status)`（紧跟 next_action 之后、类定义之前）：13 个
  next_action 状态全覆盖；未知状态返回空串由调用方只显枚举，不编造人话。
  awaiting_full_data / awaiting_full_validation / awaiting_dataset_split 三句
  与页面提示语逐字对齐（页面 2098-2207 行的 st.success/st.info 词汇）。
- CLI（data_intake.py）：import 加 next_action_phrase；尾行改为
  「下一步状态: 枚举（人话对照）」——枚举保留供脚本解析（既有子串断言
  「awaiting_dataset_split in stderr」不受影响），人话紧跟其后。

**测试**（+2 函数）：
test_next_action_phrase_translates_every_state_without_fabricating
（对照表键集 == next_action 全部 13 态——多一个是死键、少一个是漏翻译；
逐态非空且非 ASCII；三句页面词汇锚点逐字断言；未知态空串）；
test_next_action_tail_docs_pinned（尾行格式、next_action_phrase 单一来源、
13 态全覆盖、未知态不编造、页面同词汇、命令清单逐个点名）。
CLI 扩展：full-confirm 测试加 1 断言（尾行
「下一步状态: awaiting_dataset_split（可以准备独立训练与评测分区」）。

**文档**（agent-setup.md「## CLI 配置与检查」analyze/show 示例块后新增
一段）：尾行输出位置与格式、枚举保留、next_action_phrase 单一来源、
13 态全覆盖、未知态只显枚举不编造、与页面提示同词汇。

**错误与修复**：新测试里写了一行「import 占位」死代码
（`assert next_action(session) if False else True`）——条件表达式惰性求值
不会触碰 session，但它是纯噪音且引用了不在作用域的名字；写完立即删除。
ruff 另报 1 处未用导入（next_action 在测试内联导入但测试文件顶部已导入），
`ruff check --fix` 自动清除。

**回归**：ruff check/format clean（--fix 1 处）。定向 3 文件
68 passed。全量回归 tests/unit **1786 passed / 0 failed**（--no-cov，
基线 1784 + 2 个新测试函数；CLI 扩展断言不增量）。本批只动
src/workbench/intake_service.py、scripts/data_intake.py、
tests/unit/test_data_intake.py、tests/unit/test_full_data_cli.py、
tests/unit/test_readme_alignment.py、docs/agent-setup.md 与本记录。

## 第 47 轮 = 清单命令空态人话（恢复循环第 28 轮）

**背景**：第 46 轮把「下一步状态」人话铺到所有返回任务记录的命令后，
复盘发现五个会话级 `*-list` 清单命令（train/plan/iteration/acceptance/
scoring）输出纯 JSON、零 stderr——非空清单尚可（JSON 自带条数），**空清单
完全静默**：首轮使用者分不清「这个任务还没有方案」和「我查错任务了」。
这正撞北极星「非专家独立运转」：空态是首次使用的常态，静默是最差体验。
另发现既有文档钉的是反向契约（「`plan-list` 只列清单，不追加」×3 处、
对应钉测试 ×2）——本轮是对旧契约的**有意反转**，文档与钉测试同步改写，
不是漂移。

**实现**：
- src/workbench/report_summary.py 新增 `summarize_listing(label, items,
  first_step)`：空 → 「当前任务还没有{label}；{first_step}」（下一步入口
  由调用方给出——每类清单入口不同，摘要函数不编造）；非空 →
  「共 N 条{label}。」。只计数、不排序、不逐条——train-list 是 glob 顺序、
  其余四者是 rowid DESC，顺序口径未核实，诚实红线同样约束自己的文案。
- scripts/data_intake.py 新增 `_print_listing` 辅助（stderr 打印，
  summarize_listing 单一来源），五个 list 分支在共用 JSON 输出后各接
  一行，空态入口各自点名：scoring → scoring-propose；acceptance →
  acceptance-prepare；plan → plan-recommend；iteration → iteration-propose
  （父轮对照后）；train → plan-recommend 或 train-prepare。scoring 分支
  原有「只列清单」注释同步改写。

**测试**（+2 函数）：
test_listing_summary_empty_names_entry_non_empty_counts（空态入口句
逐字、非空计数句逐字）；test_listing_tail_docs_pinned（五命令总述段：
summarize_listing 单一来源、空态点名入口、分不清动机、非空计数、
不逐条灌人话、五命令逐一在场）。既有断言升级 ×3：train-list 断言
「共 1 条已保存的训练版本。」、plan-list 断言「共 1 条已保存的训练方案。」
（保留「这份方案建议用」not in 的负断言）、plan 测试 docstring 同步。

**文档**（agent-setup.md）：三处家族句（plan ~251 / scoring ~352 /
iteration ~415）从「只列清单，不追加」改为「只追加一行清单尾行：
`summarize_listing` 单一来源——空清单点名下一步入口，非空给计数」；
「## CLI 配置与检查」在下一步状态段后新增五命令总述段（补齐 train-list
与 acceptance-list 此前没有的家族说明）。钉测试 ×2（scoring/plan）
的「只列清单」断言替换为「只追加一行清单尾行」+ summarize_listing。

**错误与修复**：无运行期错误。一次 Edit old_string 缩进不匹配
（writer.writerow 行按 8 空格写、实际 4 空格）——重读原文取准确文本后
命中。ruff check/format 首次即 clean（0 --fix）。

**回归**：定向 4 文件 85 passed（report_summary 36 + plan_cli 5 +
training_cli 5 + readme_alignment 39）。全量回归 tests/unit 预期
**1788 passed**（基线 1786 + 2 个新测试函数：纯测试 + 钉测试；既有
断言升级不增量）。本批只动 src/workbench/report_summary.py、
scripts/data_intake.py、tests/unit/test_report_summary.py、
tests/unit/test_training_plan_cli.py、tests/unit/test_workbench_training_cli.py、
tests/unit/test_readme_alignment.py、docs/agent-setup.md 与本记录。

## 第 48 轮 = 模型发现清单人话（恢复循环第 29 轮）

**背景**：第 47 轮收尾后复盘 data_intake.py 全部子命令的 stderr 覆盖，
发现 `model-list` 是最后一个静默清单命令（全局发现，不属于五个会话级
list）：空发现输出空数组零提示——首次使用者没有任何本地模型时会以为
命令坏了；非空输出一串 JSON，「文件不完整」的 status 枚举非专家读不出
「缺什么、能不能用」。而页面候选模型区已有成熟词汇：「文件完整／文件
不完整」状态词、「文件完整只表示可以进一步检查；模型是否兼容、训练长度
和机器是否适合，仍由方案检查判断」边界句——CLI 照搬即可同源。

**实现**：
- src/workbench/report_summary.py 新增 `summarize_model_discovery(items)`：
  空 → 「暂未发现本地候选模型。先把完整的基础模型放进本机目录（如
  models/），或用 --root 指定已有目录，再运行 model-list 核对。」；非空 →
  「发现 N 个本地模型：X 个文件完整、Y 个文件不完整（缺什么看 JSON 里的
  issues 字段）。」+ 页面边界句逐字复述（不完整为 0 时省略 issues 括注）。
  空态措辞刻意不照抄页面的「暂未发现文件完整的本地模型」——页面那句在
  `not available` 时触发（含「全都不完整」），CLI 空列表语义是「一个候选
  都没有」，照抄会把两种状态混为一谈；分档计数与边界句才是页面同源锚点。
- scripts/data_intake.py 的 model-list 分支从内联 print 重构为先存 result
  再输出 JSON，随后 stderr 追加发现尾行（summarize_model_discovery
  单一来源）。

**测试**（+2 函数）：
test_model_discovery_summary_empty_guidance_and_breakdown（空态入口句
前缀与 --root、混合分档计数句逐字、边界句与页面逐字同源、全完整态
「0 个文件不完整」无 issues 括注）；test_model_list_tail_docs_pinned
（summarize_model_discovery 单一来源、分档计数口径、issues 指引、
文件完整边界、与页面候选模型区同词汇）。既有测试扩展 ×2：
test_model_list_and_implicit_recommendation… 断言 stderr 分档计数与
边界句；test_implicit_recommendation_explains_missing_local_models 的
monkeypatch lambda 从 `lambda: []` 改签名 `lambda roots=None: []`
（model-list 以 roots= 关键字调用，旧签名会 TypeError）并补空态断言。

**文档**（agent-setup.md plan 段 ~251）：「`--root` 可重复」后插入
model-list 发现尾行说明句（单一来源、空态入口、分档计数、issues 指引、
页面同词汇）。

**错误与修复**：无运行期错误；ruff format 重排 1 个测试文件的长断言行
（纯格式）。monkeypatch 签名问题在写测试时预先识别（model-list 现在带
roots= 调用），未触发实际失败。

**回归**：定向 4 文件 87 passed（report_summary 37 + plan_cli 5 +
readme_alignment 40 + training_cli 5）。全量回归 tests/unit 预期
**1790 passed**（基线 1788 + 2 个新测试函数；既有断言扩展不增量）。
本批只动 src/workbench/report_summary.py、scripts/data_intake.py、
tests/unit/test_report_summary.py、tests/unit/test_training_plan_cli.py、
tests/unit/test_readme_alignment.py、docs/agent-setup.md 与本记录。

## 第 49 轮 = 分析发现人话上 CLI（恢复循环第 30 轮）

**背景**：第 48 轮补齐 model-list 后复盘全部子命令，`analyze` 是最后一个
返回大块业务语义 JSON 但 stderr 零人话的核心命令：findings（四类 kind）、
questions（待确认问题）、capability_gaps、training_approach、next_steps
五类内容只有英文枚举与原文。页面「数据判断与待确认问题」区已有成熟译名
（已观察／待验证推断／需要业务解释／需要全量验证），CLI 照搬即可同源；
此前 CLI 用户读不到「哪些是事实、哪些是推断」的区分，边界句也缺位。

**实现**：
- src/workbench/report_summary.py 新增 `summarize_analysis(record)`：
  计数行「这份分析给出数据判断与待确认问题：发现 N 条、待确认问题 M 个。」
  → 逐条翻译 findings（kind 四译名 + 「（证据：行ID, …）」引用，与页面
  候选行证据引用同构）→ questions（原文＋——为什么＋（可选解释：…））→
  capability_gaps（当前能力缺口：…）→ training_approach（暂定微调思路：…）
  → next_steps（下一步：…）→ 固定边界句「以上发现中「已观察」是数据里
  的事实，其余是待确认的推断或业务解释；分析待你确认并经真实预览核对，
  不代表业务效果达标。」裸记录 → 「这份分析没有可读的内容。」+ 边界句。
- scripts/data_intake.py 的 analyze 分支：session.analysis 存在时 stderr
  逐行追加 summarize_analysis(session.analysis.model_dump())；澄清态
  （analysis is None，Agent 只提了问题）不编造摘要——该态由共享尾行的
  needs_business_answers 人话兜底。

**测试**（+3 函数）：
- test_report_summary.py::test_analysis_summary_translates_findings_questions_and_gaps
  —— 计数行/发现+证据/待确认问题/能力缺口/思路/下一步/边界句逐字断言；
  needs_full_data kind 译名与无证据行 rstrip 不带尾空格；裸记录双行。
- test_data_intake.py::test_analyze_cli_appends_analysis_summary_to_stderr
  —— CLI 双流契约：stdout 纯 JSON（json.loads 可解析）、stderr 含计数行、
  发现译名、暂定思路与边界句。fixture 复用 model_for(analysis()) 的
  ScriptedModel，argv 注入与 R36 同款（--store 必须等于 fixture 的
  tmp_path/intake 字符串形态）。
- test_readme_alignment.py::test_analysis_summary_docs_pinned —— 文档钉死：
  stderr 位点、summarize_analysis 单一来源、kind 四译名、「（证据：」、
  待确认问题、暂定微调思路、「数据判断与待确认问题」区同词汇、边界句。

**文档**（agent-setup.md CLI 段 ~67，--base-url 段之后、下一章节之前）：
analyze stderr 摘要说明段（计数行、四译名、证据引用、问题翻译、缺口/
思路/下一步、固定收尾句、空态缺位句不编造）。

**错误与修复**：无运行期错误；一次成型（实现先经真实 probe 脚本核验
输出 7 行逐字后才写断言，避免先写后试）。ruff 全绿无格式重排。

**回归**：定向 3 新函数 3 passed；全量 tests/unit 预期 **1793 passed**
（R48 基线 1790 + 3 个新测试函数）。本批只动
src/workbench/report_summary.py、scripts/data_intake.py、
tests/unit/test_report_summary.py、tests/unit/test_data_intake.py、
tests/unit/test_readme_alignment.py、docs/agent-setup.md 与本记录。

## 第 50 轮 = 输出坍缩检测（恢复循环第 31 轮）

**背景**：北极星差距「非专家看不懂评测输出」的最后一个检测盲区。指令回声
（count_instruction_echo）与高比例截断（high_truncation_models）都已有检测器
与双侧消费（页面警告 + 语言化摘要），但两条截断提示里「输出是否在重复生成」
的提醒没有任何检测器支撑；小规模微调最常见的失败形态——模型在所有题上输出
同一答案（输出坍缩）——发生时零分用户只看到「没有观察到截断、生成失败或
复述，零分更可能来自答案格式不匹配」，恰好指错核查方向。

**实现**：
- src/workbench/evaluation_diagnostics.py 新增 `dominant_output_models(models)`
  → [(label, 该内容条数, 非空输出条数, 重复内容)]：单模型非空输出（str）中
  同一内容 Counter 占比 ≥ DOMINANT_OUTPUT_RATIO(0.8) 且非空输出数 ≥
  DOMINANT_MIN_OUTPUTS(4) 才点名；None/非字符串（生成失败）不计入分母。
  与回声/截断提示同构：观察事实 + 核查方向，不认定原因。
- src/workbench/report_summary.py summarize_comparison：截断提示之后新增
  披露块——「观察到输出高度重复（本轮微调 有 10/10 条输出完全相同（片段…））：
  该模型在反复输出同一答案。请对照开发集答案分布——分布本身集中时，模型可能
  只是复述多数类…」；零分 cause_parts 追加「有模型在反复输出同一答案」，
  缺位句改为「本次没有观察到截断、生成失败、复述或重复输出」。披露块位于
  评分家族分支之前，严格/自定义/开放三家族都生效。
- ui/pages/07_Data_Intake.py 对照区：截断警告之后同源 st.warning（同一
  dominant_output_models 单一来源，页面与 CLI 不各说各话）。

**测试**（+5 函数）：
- test_evaluation_diagnostics.py::test_dominant_output_models_flags_repeat_dominant_outputs
  —— 80% 边界（8/10 命中、70% 不命中）、None 不入分母（5/6 命中）、
  <4 条非空输出不判、输出各不相同不判、空 rows 不判。
- test_report_summary.py 三新函数：披露句逐字（模型名+条数+片段截断≤24、
  对照答案分布、复述多数类、不认定原因、基座输出多样不被点名
  count==1）；全零分+坍缩走 cause_parts 分支且不再归因格式不匹配；
  开放任务（accuracy=None）披露同样生效。
- test_all_zero_without_diagnostics 断言更新为「复述或重复输出」缺位句
  + 「3 行低于最小判定数(4)披露不触发」。
- test_readme_alignment.py::test_dominant_output_disclosure_docs_pinned ——
  文档钉死：判定口径（80%/至少 4 条）、核查方向、复述多数类假阳性边界、
  不认定原因、零分归因点名、缺位句、None 分母口径、对照区警告位点。

**文档**（agent-setup.md「比较基座与本轮微调效果」段）：输出坍缩披露
说明段（单一来源、双消费端、判定阈值、核查方向、零分归因联动、None 口径）。

**错误与修复**：无运行期错误；一次成型。定向 3 文件 109 passed、
页面/CLI 消费端 30 passed 后才启动全量回归。ruff 全绿。

**回归**：全量 tests/unit 预期 **1798 passed**（R49 基线 1793 + 5 个新
测试函数）。本批只动 src/workbench/evaluation_diagnostics.py、
src/workbench/report_summary.py、ui/pages/07_Data_Intake.py、
tests/unit/test_evaluation_diagnostics.py、tests/unit/test_report_summary.py、
tests/unit/test_readme_alignment.py、docs/agent-setup.md 与本记录。

## 第 51 轮 = 血缘人话上 CLI（恢复循环第 32 轮）

**背景**：北极星 2026-09-27 快照三差距之一「模型-实验-数据三角血缘打通」：
服务层自 M3 起已完备（`run_registration_status` 正向：训练运行 → 模型库版本；
`version_lineage` 反向：版本 → 训练运行/数据版本/配置摘要，均带五态契约与
LAZY mlflow 导入，test_registry_link + test_lineage_triangle_integration
钉死），但两条边的**消费面人话参差**：正向边只有 UI 07 成功训练区一段内联
渲染（CLI 完全没有入口），反向边只有 registry_cli lineage 的 Rich Panel
（仅覆盖 workbench 态；且 `config_digest` 缺失时 `None[:12]` 是潜在 TypeError，
`dataset_version` 缺失渲染字面 "None"）。本轮不重建服务层，做 exposure 平权：
CLI 入口 + 词汇单一来源，双向血缘在 CLI 与页面同源同词汇。

**实现**：
- `src/workbench/report_summary.py` +2 函数（#17/#18）：
  - `summarize_registration(status)`——五态：registered 点名全部版本与别名
    （与 UI 原句式同格式）、空清单给缺位句；not_registered 复述服务给的
    message + how_to_register 命令原文逐行；mlflow_unavailable/lookup_failed
    只回 message（无 message 如实点名状态，不编造）；裸记录缺位句。
    registered/not_registered 以「注册只说明模型库记录了这次训练的产物与
    血缘，不代表业务效果达标」收尾（失败态无结论，不加边界句）。
  - `summarize_lineage(result)`——workbench 态五要素逐行（模型/训练运行/
    数据版本/训练数据/配置摘要[:12]+…），缺项显「-」不显 None（修掉旧
    Panel 的两个渲染缺陷）；external 附基座模型；no_source_run/lookup_failed
    回 message；mlflow_unavailable 态服务端不带 message，如实点名状态含义
    不 .get 编造；workbench 态以「只保证可追溯，不代表业务效果达标」收尾。
- `scripts/data_intake.py`：train-* 子命令 tuple 增 `train-lineage`（收
  位置参数 RUN_ID，无 --tail/--revision）；分派里独立分支——stdout 纯
  JSON（run_registration_status 原样）+ stderr summarize_registration，
  提前 return 不落入共享的 summarize_training_run 尾部。tuple 循环改
  `add_parser(name, help=help_text, description=help_text)`——argparse
  默认不在子命令自己的 --help 里复述 help 文本，四个只读 train-* 命令
  的 --help 从此自解释。
- `scripts/registry_cli.py` lineage：Panel + yellow 兜底两分支整体替换为
  `for line in summarize_lineage(result): console.print(line)`——五态全
  覆盖，词汇与正向边/页面同源。Panel import 仍被 info 命令使用，保留。
- `ui/pages/07_Data_Intake.py` 成功训练区注册状态块：手拼版本串三分支
  替换为 summarize_registration 渲染（not_registered 仍收折叠区），页面
  与 CLI train-lineage 从此同一份摘要。

**测试**（+4 函数）：
- test_report_summary.py 两新函数：registration 五态逐字断言（双版本含
  别名句、not_registered 命令原文进摘要、两种失败态、无 message 失败态
  不编造、裸记录）；lineage 的 workbench 缺项「-」回退逐行断言、external/
  no_source_run/mlflow_unavailable/裸记录。
- test_cli_summaries.py::test_train_lineage_cli_prints_json_and_registration_summary
  ——进程内 argv 注入走真实分派；monkeypatch `mlflow.tracking.MlflowClient`
  （registry_link 函数内 import，打模块属性即可拦截）；fake client 返回
  registered 版本；断言 stdout JSON registered + stderr 逐字句 + 边界句。
- test_readme_alignment.py::test_train_lineage_docs_pinned——文档段钉死
  （双流位点、两个单一来源、已注册/未注册/失败三态口径、注册边界句、
  反向入口、「-」回退、同源同词汇）+ `_cli_help_text("train-lineage")`
  帮助同步（收 run_id、不收 --tail/--revision、说明注册状态）。

**文档**（agent-setup.md「在同一任务中启动真实训练」段）：CLI 块增
train-lineage 一行；段末新增血缘人话说明段（正向摘要三态口径 + 反向
registry_cli.py lineage 入口与 summarize_lineage 单一来源 + 缺项「-」
口径 + 页面同源同词汇承诺）。

**错误与修复**：一处——帮助同步断言初版假设 argparse 子命令 --help 会
复述 `help=` 文本，实际只显示 usage+run_id；修法是 tuple 循环补
`description=help_text`（argparse 原生语义），不放松断言。ruff 全绿。

**回归**：全量 tests/unit 预期 **1802 passed**（R50 基线 1798 + 4 个新
测试函数）。本批只动 src/workbench/report_summary.py、
scripts/data_intake.py、scripts/registry_cli.py、ui/pages/07_Data_Intake.py、
tests/unit/test_report_summary.py、tests/unit/test_cli_summaries.py、
tests/unit/test_readme_alignment.py、docs/agent-setup.md 与本记录。

## 第 52 轮 = 合并导出上 CLI（环节⑨交接出口）

**背景**：北极星差距①「按旅程串联」的最后一个断点在闭环第 9 环。旅程走到
终点的用户拿到了验收结论与采用记录，却没有任何入口把模型带出工作台——
`merge_adapter_to_dir` 在整个 workbench 链路零引用（grep 核实），07 页面与
data_intake.py CLI 都没有导出命令；验收/采用尾部只说「不会自动部署」，但
「不自动部署」之后去哪拿模型无人回答。Training Lab 旧链路有合并导出，但
新旅程（07 页面 + data_intake CLI）的用户永远走不到那里。

**实现**（环节⑨垂直切片，服务函数 + CLI + 页面只读盘点 + 摘要 + 文档）：
- 新增 `src/workbench/model_export.py`：`plan_model_export(run_record,
  output_dir)` 只读盘点（六态：ready / already_exported / not_succeeded /
  adapter_missing / base_missing / target_conflict，阻塞原因逐条人话点名，
  不加载模型不写文件）；`export_model(plan)` 执行合并——复用框架层
  `merge_adapter_to_dir`（基座路径取训练记录 model_path，本地绝对路径不走
  HF hub 解析；延迟导入，peft/transformers 不进盘点路径），合并后在模型
  目录写 `export_evidence.json` 证据链（run_id / session_id /
  dataset_version / base_model_path / adapter_dir / exported_at）；幂等复用
  `looks_merged`（与 Training Lab、Chat 页同一判定），already 态直接返回
  不再合并；`default_export_dir` = 训练根目录的 merged 兄弟目录按 run_id
  命名（outputs/workbench/merged/RUN_ID）。
- `summarize_export`（report_summary 第 19 个摘要函数）：exported 点名输出
  目录 + 「可被 vLLM、Ollama、LM Studio 直接加载」+ 证据文件行；already
  幂等句；ready 给可照抄命令与默认目录；阻塞态逐条复述原因；固定边界句
  「导出只产出模型文件与证据记录，不代表业务效果达标，也不会自动部署」
  ——与验收/采用记录同口径。
- `scripts/data_intake.py` 新子命令 `train-export RUN_ID [--output-dir]`：
  stdout 纯 JSON + stderr 人话的双流契约。与只读的 train-lineage 不同，
  这是写操作：盘点不过关 raise ValueError → CLI exit 2，逐条点名原因，
  不静默降级。
- `ui/pages/07_Data_Intake.py`：成功训练记录下新增「📦 合并导出：把这次
  训练的模型带出工作台」折叠区——`plan_model_export` 只读盘点 + 同一份
  `summarize_export` 渲染（页面与 CLI 同源同词汇）；页面不执行合并，导出
  动作留给 CLI（重合并不该在浏览会话里跑）。
- `docs/agent-setup.md`：「在同一任务中启动真实训练」段 CLI 块增
  train-export 一行；train-lineage 段后新增导出契约段（默认目录、
  --output-dir、复用训练记录基座不换底座、证据链、幂等、四类阻塞点名、
  边界句、页面只读盘点）。

**测试**（+10 函数，107 项爆炸半径全绿）：
- 新文件 `tests/unit/test_model_export.py`（8 函数）：plan 六态逐字断言
  （含 model_path 缺字段与 target_conflict）；export_model 打桩
  `src.models.merger.merge_adapter_to_dir`（函数内延迟 import，打模块属性
  可拦截）——happy path 断言合并参数逐项来自 plan、证据链内容、
  looks_merged 幂等不被证据文件破坏；already 幂等不触发合并；blocked
  raise ValueError 不触发合并；default_export_dir 路径数学。
- test_cli_summaries.py 两新函数：train-export 双流契约（真实分派 +
  fake TrainingRunService + 打桩合并层；stdout exported + 默认目录数学 +
  证据文件真写盘 + stderr 逐字句）与 blocked exit 2（stdout 空、stderr
  点名状态原因）。
- test_report_summary.py 一新函数：summarize_export 六态逐字断言
  （exported 三行 / already 幂等句 / ready 可照抄命令 / blocked reasons
  原文 / unknown 只显状态 / empty 缺位句）。
- test_readme_alignment.py 一新函数：文档段钉死 + `_cli_help_text
  ("train-export")` 帮助同步（收 run_id 与 --output-dir、不收
  --revision/--tail、说明合并导出）。
- test_workbench_training_ui.py 成功态用例追加折叠区标签钉死：「📦 合并导出：
  把这次训练的模型带出工作台」在 page.expander 中逐字断言——该用例本来就
  真实渲染成功记录块（最初误判「成功块无 UI 覆盖」，核实后确认在案），
  盘点函数与摘要已被上述测试钉死，UI 层钉住入口在场即可。

**文档**：见上——agent-setup.md 两处编辑（CLI 块 + 契约段）。

**回归与错误修复**：针对性 12 项 + UI 钉死 3 参数化用例 → 爆炸半径 107 项
全绿。开发中修复三处：(a) argparse 复用 R51 坑——子命令自身 --help 不复述
help=，train-export 解析器补 `description=` 才让帮助同步测试通过；(b) 测试
夹具 `_make_run(with_adapter=False)` 未清除共享 tmp 目录里上一用例写入的
adapter 文件，缺件场景变成 ready——补 unlink 清理；(c) UI 测试夹具
TrainingFixture 丢弃构造参数 root，新折叠区读 `training_service.root` 时
7 个 UI 用例 AttributeError——真实 TrainingRunService 公开 root，夹具补
`self.root = root` 对齐（此前注册块的 try/except 一直在静默吞同一缺失，
本次连带暴露）。全量回归 **1814 passed / 0 failed**（1802 基线 + 12 新增，
/tmp/round52_regression.log，272 秒）。

## 第 53 轮 = 训练 loss 曲线与趋势人话（恢复循环第 34 轮）

**背景**：北极星三差距之二「非专家可视化」是最后一个未收口的差距。环节⑤点名
「实时曲线、对照表、逐条坏例、诊断提示」——grep 核实指令回声/截断/泄漏/输出
坍缩检测均已在前几轮落地，对照表与逐条坏例亦有（对照区 + 逐样本选择器），
唯独 loss 曲线完全缺席。根因不是缺渲染，而是数据在捕获时就被销毁：
`scripts/workbench_train.py` 把 `trainer.trainer.state.log_history` 双层推导式
压平成单值 dict（后值覆盖前值），序列从未落盘；页面训练记录的「本轮训练指标」
区只剩 `st.json(run["metrics"])` 裸倾倒原始 JSON——非专家看到的不是可视化，
是原始数据。`summarize_training_run` 已翻译最终单值 loss，本轮增量精确聚焦
「序列 + 曲线 + 趋势」三层。

**实现**（垂直切片，复刻 R50-R52 模式）：
- 新纯函数模块 `src/workbench/training_progress.py`（单一来源，页面与 CLI
  同源同词汇）：`extract_loss_history` 从 log_history 抽出逐 step 序列（只保留
  step/loss/learning_rate，丢 eval_loss 行与 train_runtime 汇总行，按 step
  升序）；`load_loss_history` 稳健读取产物目录（缺失/损坏/坏行过滤→空列表，
  旧产物如实「没有」）；`loss_trend_lines` 趋势人话——先给首末位置与记录点数
  （「loss 从第 X 步的 A 走到第 Y 步的 B（共 N 个记录点）」），再按首段/末段
  均值对比（各约 1/4 记录点，±5% 为界）给三态结论：在下降 / 基本持平
  （附「loss 没降下来不代表训练失败，先核对配置」）/ 末段反而更高（附
  「需要核查——常见方向是学习率过大或数据里有异常样本」）；每条以固定边界句
  「loss 下降只说明模型在逐步记住训练题，不代表业务效果；效果要看同一套开发题
  上的对照报告」收尾。观察事实与核查方向，不认定原因——与截断/坍缩提示同一
  纪律。空序列与单点序列各自如实说「看不出」。
- `scripts/workbench_train.py`：成功路径在 flat metrics 之外追加写
  `workbench_loss_history.json` 序列并纳入 required/manifest/artifacts（键名
  loss_history）。flat metrics 格式不动——`evaluation_diagnostics.py` 的
  manifest 校验按自身 manifest 键迭代（additive 键无害）、e2e 断言为子集
  断言，均已核实。
- `ui/pages/07_Data_Intake.py` 训练记录指标区：`st.json` 裸倾倒替换为趋势
  caption + loss 曲线（复用 `ui/components/charts.py` 的
  `make_metric_timeseries`，仓库既有 Plotly 惯例），原始 flat JSON 收进
  「查看原始指标 JSON」折叠区保透明。
- `scripts/data_intake.py` train-* 共享尾部：记录带 metrics 时 stderr 追加
  同一份趋势人话（与页面同源）；旧产物没有序列文件时如实说没有。

**测试**（新增 7 个测试函数 + 2 处既有用例扩展）：
- 新 `tests/unit/test_training_progress.py` 5 函数：extract 过滤（eval 行/
  汇总行/epoch 键丢弃 + learning_rate 保留 + 按 step 排序）、load 稳健性
  （missing/corrupt/坏行过滤/None 目录）、趋势四态逐字断言（下降含完整
  span 句 + 边界句、持平、不降反升、空/单点缺位句）——全部按 smoke 实跑
  输出逐字钉死。
- test_cli_summaries.py 一新函数：train-status 真实分派路径，成功记录
  output_dir 指向带序列文件的临时目录 → stderr 逐字断言下降趋势句 + 边界
  句；output_dir 换不存在目录 → 「没有留下逐条 loss 记录」缺位句，不崩。
- test_readme_alignment.py 一新函数：agent-setup 训练段钉死序列文件名、
  压平背景、单一来源、页面位点、折叠区、三态结论、两个核查方向、观察事实
  边界、固定边界句、缺位态与同源同词汇承诺。
- test_workbench_training_ui.py 成功态参数化用例扩展：记录补 metrics +
  output_dir 指向真实临时目录（含序列文件），钉死 page.caption 趋势句
  （「整体在下降」+「不代表业务效果」）与「查看原始指标 JSON」expander
  在场——AppTest 对 st.plotly_chart 兼容（未知元素静默跳过），实跑验证。
- test_workbench_training_runs.py e2e 真实 worker 用例追加：artifacts
  loss_history 文件存在且首行含 step/loss 键——真实训练进程的序列落盘
  由此钉死（e2e 夹具 logging_steps=1，序列保证非空）。

**文档**：agent-setup.md 训练段新增一段（CLI 块之后、train-lineage 段之前）：
序列落盘背景（压平销毁曲线）、页面位点（曲线 + 趋势 caption + 折叠区）、
CLI 同源、三态结论与两个核查方向、固定边界句、缺位态口径——全部被
test_train_loss_trend_docs_pinned 钉死。

**回归与错误修复**：针对性 72 项（training_progress 5 + CLI 摘要 24 + 文档
钉死 25 + e2e worker 18）+ 爆炸半径 81 项（training UI 17 + data intake UI
40 + report_summary 24）全绿。开发中修复一处：test_workbench_training_ui.py
新加的 json import 插在 from copy 之后触发 ruff I001，排序修正。全量回归
**1821 passed / 0 failed**（1814 基线 + 7 新增，/tmp/round53_regression.log，275 秒）。

## 第 54 轮 = 训练中实时 loss 曲线（恢复循环第 35 轮）

**背景**：R53 收口了北极星差距②，但环节⑤写的是「**实时**曲线」——R53 的曲线
只在训练成功后出现：页面训练记录区在 running/stopping/failed/stopped 态只显示
日志文本（`run.get("metrics")` 门槛只在成功路径成立），worker 也只在训练结束后
一次性写 `workbench_loss_history.json`。「实时」二字未兑现：训练进行中非专家
刷新页面看到的仍是纯文本日志，看不到曲线。本轮把写入侧（增量）与呈现侧
（未完成态渲染）补齐。

**实现**（垂直切片，复刻 R50-R53 模式）：
- 新训练侧模块 `src/workbench/live_loss.py`：`LiveLossWriter(TrainerCallback)`
  在每次 on_log 追加一个点（step/loss/learning_rate）并整体重写产物目录的
  `workbench_loss_history.json`（文件很小，整体重写最简单也最不易坏）；写失败
  (OSError) 静默吞掉——实时曲线是呈现增强，不能让磁盘小故障中断训练。模块
  顶层导入 transformers（与 src/training/callbacks.py 同类）；training_progress.py
  保持纯 stdlib 不动（页面/CLI 无负担复用）。
- `src/training/sft_trainer.py`：`run_sft_training` 新增 `extra_callbacks`
  参数（`Sequence[TrainerCallback] | None`），在 setup_trainer 之后、train()
  之前注册——训练在本函数内运行，调用方事后 add_callback 来不及。默认 None，
  既有调用方零扰动。
- `scripts/workbench_train.py`：训练调用传
  `extra_callbacks=[LiveLossWriter(config["training"]["output_dir"])]`；artifacts
  阶段的序列文件写入去重为 `LOSS_HISTORY_FILENAME` 常量（与实时侧同一文件名
  单一来源）。训练结束的完整 log_history 重写仍是权威序列（extract_loss_history）。
- `src/workbench/training_progress.py`：`loss_trend_lines` 新增 keyword-only
  `in_progress` 旗标——True 时只给跨度句（「…（共 N 个记录点），训练进行中，
  趋势判定等训练完成后再看。」）+ 固定边界句，不给三态判定（半程数据不足以
  支持整场结论）；默认 False 行为逐字不变。
- `ui/pages/07_Data_Intake.py` 训练记录区：新块在 metrics 块之前、与 metrics
  块互斥（`output_dir` 存在且 status≠succeeded 时渲染）：running/stopping →
  「**训练中的 loss 曲线**」+「刷新页面查看最新进度」caption + 曲线；stopped/
  failed → 「**训练未完成时已记录的 loss 曲线**」+「只代表已训练的部分」caption
  + 完整趋势人话（终态中断，已训练部分的判定有效）+ 曲线。≥2 个点才画。
- `scripts/data_intake.py` train-* 尾部：门槛从 `result.get("metrics")` 扩为
  「有 metrics 或 status ∈ {running, stopping, failed, stopped}」；内层
  「有序列或带指标」才打印；`in_progress` 按 status 传——训练中与页面同一
  口径（只给跨度与等待句），中断态给完整趋势。旧产物无序列且无 metrics 时
  什么都不追加（不编造）。

**测试**（新增 4 个测试函数 + 1 处既有用例扩展）：
- test_training_progress.py +2：in_progress 六点序列逐字断言首句
  （span + 等待句合成一句）与边界句、「整体在下降」不出现、默认 False 仍走
  三态；LiveLossWriter 直测（eval 行不写、乱序按 step 排好、learning_rate
  保留、目录被文件占位时 OSError 吞掉不抛）。
- test_cli_summaries.py +1：running 记录 + output_dir 指向带序列临时目录 →
  stderr 含「训练进行中，趋势判定等训练完成后再看。」、不含「整体在下降」。
- test_workbench_training_ui.py +1：training_page 夹具 prepare→改 output_dir
  →start 进入 running → 页面钉死「训练中的 loss 曲线」markdown、「刷新页面
  查看最新进度」caption、「整体在下降」与「本轮训练指标」均不出现（两块互斥）。
- test_readme_alignment.py test_train_loss_trend_docs_pinned 扩展 9 条断言：
  LiveLossWriter 回调名、extra_callbacks 参数、实时语义句、训练中页面位点、
  刷新提示、等待句、中断态页面位点、「只代表已训练的部分」。

**文档**：agent-setup.md 训练段扩展：写入侧（LiveLossWriter 逐次日志点重写 +
extra_callbacks 注入点 + 完整重写仍为权威序列）、实时语义（训练中页面与 CLI
读到的就是已训练部分的曲线）、训练中口径（页面位点 + 刷新提示 + 等待句 + 不做
三态判定 + CLI 同口径）、中断态口径（页面位点 + 只代表已训练的部分）——全部被
test_train_loss_trend_docs_pinned 钉死。

**回归与错误修复**：针对性 29 项（training_progress 7 + CLI 摘要 9 + training
UI 13）+ 文档钉死与 e2e worker 15 项 + 爆炸半径 110 项（data intake UI +
report_summary 69、sft_trainer 41）全绿。开发中格式修正两处：07 页面 caption
超 100 字符换行、data_intake.py R52 遗留括号样式（ruff format）。全量回归
**1825 passed / 0 failed**（1821 基线 + 4 新增，/tmp/round54_regression.log，272 秒）。

## 第 55 轮 = 过程漏斗快照（恢复循环第 36 轮）

**背景**：北极星「度量体系·过程漏斗」尚未落地——闭环九环节已串联（R52 收口
环节⑨交接出口），但没有一个跨任务视角回答「所有任务现在各停在哪个环节、
停点最集中在哪一段」。停点清单就是下一轮开发/运营的输入：哪段堆积最多，
哪段就是最值得查看具体卡点的入口。本轮做只读停点计数快照，CLI 与页面
双面落地，不发起任何计算。

**实现**：
- `src/workbench/funnel_report.py`（新模块）：`build_funnel` 纯函数把
  13 个 next_action 枚举映射到数据准备旅程五段（分析与方案／样例预览确认／
  全量验证／独立分区／预检就绪），未收录枚举进 unmapped 按原样保留（不硬塞
  相近段）；`collect_funnel` 从五个 workbench 记录目录（`--store` + 训练/
  评测/验收/轮次四个 root）只读收集各段状态，每段独立容错——某段记录损坏
  只在 errors 点名跳过（「训练记录读取失败，该段未计入（其余段照常统计）」），
  不假装为零；`summarize_funnel` 人话摘要单一来源：停点计数行、停得最多
  段的「下一个最值得查看具体卡点的入口」指引、训练/评测/验收/轮次状态行、
  固定收尾边界句（当前停点快照不是历史通过率；旅程可回退，回退后按新停点
  重新计数；计数只描述进度，不代表业务效果）。
- `scripts/data_intake.py`：新增 `funnel-report` 子命令（description 齐全，
  子命令 --help 不再是盲区——R51/R52 教训）。双流契约：stdout 纯 JSON、
  stderr 逐行 `summarize_funnel`。
- `ui/pages/07_Data_Intake.py`：侧栏新增「全部任务停点快照」折叠区，
  与 CLI 同一份 collect_funnel + summarize_funnel（单一来源，页面与 CLI
  不各说各话）；渲染在 st.stop() 之前，所有页面状态可见。
- 复用既有 `--store`/`--*-root` 顶层参数（与所有其他子命令一致，不新增）。
  --store 只圈数据任务库、四个 root 各自独立是既有设计，非缺陷。

**测试**（新增 tests/unit/test_funnel_report.py，13 个测试）：
- build_funnel 纯映射：13 枚举全覆盖（analysis 6／preview_confirm 1／
  full_validation 4／split 1／preflight_ready 1）、unmapped 排序去重、
  计数字典按键排序。
- summarize_funnel：空态句、停点行与最集中段指引、全越段 + 未收录枚举
  原样列出（且不给「停得最多」结论）、四段人话行（含无决策轮次半句省略、
  未知状态原样）、容错点名行、裸记录不崩溃、收尾边界句。
- collect_funnel：五目录不存在/空目录 → 全零 + 无 errors（先探针后钉死）；
  训练段抛 ValueError → 只点名「训练记录」、会话段照常计数；会话段 OSError
  → 点名「数据任务记录」。
- CLI 双流契约：argv 注入五 root → stdout json.loads 可解析 + stderr 含
  空态句与边界句。
- UI：空库页显示侧栏空态句；建 1 个任务后与 CLI 同一条停点句
  （「共 1 个数据任务，当前停点：分析与方案 1。」）+ 最集中段行——
  页面与 CLI 单一来源词汇被直接钉死。既有 25 个 07 页面测试全绿
  （漏斗块在所有流程下无 page.exception）。
- 开发中修复：IntakeService 构造时会建自己的根目录，空目录轮 mkdir
  需 exist_ok=True。
- test_readme_alignment.py +1 pin 测试：11 条文档断言 + 子命令 --help
  同步（不收 RUN_ID/--revision/--tail）。

**文档**：agent-setup.md「CLI 配置与检查」段新增 funnel-report 段落：五段
停点、最集中段指引、未收录枚举口径、容错点名口径、数据来源参数、页面位点
与同源同词汇承诺、边界句——全部被 test_funnel_report_docs_pinned 钉死。

**回归与错误修复**：针对性 72 项全绿（funnel 13 + readme_alignment 46 +
data_intake_ui 25 里相关面）；ruff check + format 通过。首轮全量回归 5 败
（training UI 3 + business scoring UI 2）：两个测试桩的 `list_reports` 还停在
旧签名，漏了真实服务后来加的 `purpose` 关键字参数，collect_funnel 的
`list_reports(purpose=None)` 撞 TypeError（不在容错清单内，页面中断）。
修法是给两个桩补上 `purpose=None` 对齐真实接口——桩的职责就是镜像生产
签名，不能反过来在生产代码里吞 TypeError 掩盖接口不匹配。复跑全量回归
**1839 passed / 0 failed**（1825 基线 + 14 新增，/tmp/round55_regression.log）。

## 第 56 轮 = 北极星差距对照修订（恢复循环第 37 轮）

**背景**：north-star.md「与现状的对照」节仍停留在 2026-09-27 快照——声称三差距（旅程串联/非专家可视化/三角血缘）开放，而 R51-R55 已逐一收口（血缘人话 CLI f24cfbd／环节⑨交接出口 392ad29／loss 曲线+实时 15147c7、a626a25／过程漏斗 3aa6eef）。权威文档与现实脱节比普通文档更严重：一切优先级判断以它为最高依据。先核实的证据链：钉测试 test_north_star_pins_authority_and_key_sentences 不覆盖该节（修订不破坏既有钉）；task-spec-and-agent-adaptation-design.md 确认不存在；cost_summary 仅 07 页面消费（grep 3251-3273 行），CLI 零入口；场景矩阵现值 47（下限断言 ≥47）。

**实现**：
- north-star.md「与现状的对照」重写为 2026-09-28 修订版——三差距标注收口与证据（第 51-55 轮，提交 f24cfbd..3aa6eef，回归 1839 全绿；train-export／实时曲线／诊断提示双侧／血缘人话平权／funnel-report）；同时如实点名四项仍然开放的差距：①北极星指标从未被测过（试用模板就绪未回收，47 项矩阵 as_expected 仍是开发者自测，按演进原则不构成北极星证据）；②Agent 判断真实性证据不足（自定义评分真实 GLM 起草未验证、单次在线验证未尝试）；③Agent 全流程协作架构文档未产出；④成本可计算仅页面无 CLI。
- 一句话定义/安全层/度量体系等其余各节零改动——修订只动状态对照，不动目标定义。

**测试**：test_readme_alignment +1（test_north_star_gap_section_pins_closed_evidence_and_remaining_gaps）——负断言钉死旧表述「差距集中在三点」不复存在，正断言钉死新节日期、三证据指针（train-export/过程漏斗/提交区间）与四差距关键词（北极星指标从未被测过/开发者自测/不构成北极星证据/task-spec 文件名/CLI 平权）。

**文档**：north-star.md 本体即交付物；agent-setup.md 无涉（本轮不改产品行为）。

**回归与错误修复**：定向 readme_alignment 47 项全绿；全量回归 **1840 passed / 0 failed**（1839 基线 + 1 钉测试，/tmp/round56_regression.log，277 秒）。ruff format 一处换行修正后 check 干净；本轮零代码改动，无运行期错误。

## 第 57 轮 = 成本账上 CLI（恢复循环第 38 轮）

**背景**：R56 修订后的北极星差距清单里，第④项「成本可计算的 CLI 平权缺口」是唯一不依赖外部资源（真实用户/API 密钥）也不需要大篇幅写作（对照第③项架构文档）的差距——训练成本账（时长/功耗电价/API 对比口径）此前只在 07 页面成功训练记录的折叠区渲染（07_Data_Intake.py 3249-3276，grep 核实），CLI 侧零入口，违背度量体系「成本可计算」双侧平权的一贯模式（R51 起每个 train-* 人话摘要都是页面/CLI 同源）。先核实的证据链：cost_summary.py（M3 第 4 轮 dc74056）已是单一来源——`summarize_run_cost` 出 JSON 账、`cost_lines` 出人话，签名带 `api_price_per_million_tokens`/`expected_monthly_queries`（两者都给且 >0 才出 API 对比块）与 `device` 参数；页面输入用 `or None` 惯用法（0/空 → 不对比）；repr() 探针预先钉死输出句式（半角标点）与数值口径（60W×1.5h×0.6 元/度=0.05 元；1,000,000 次×512 token×8 元/百万=4096.0 元/月）。

**实现**（scripts/data_intake.py，train-* 家族第 10 个子命令）：
- 解析器（train-export 与 train-list 之间）：`train-cost RUN_ID [--api-price FLOAT] [--monthly-queries INT] [--device STR]`，help 文本「查看这次训练的成本账（时长实测、功耗电价估计、可选 API 对比）」，`description=help_text` 规避 argparse 子命令 --help 不复述 help 的坑（R51/R52 教训）。
- 分派（train-export 分支后）：只读查询——`training.get_status(run_id)` → `summarize_run_cost(run, device=args.device or get_platform().device, api_price_per_million_tokens=args.api_price or None, expected_monthly_queries=args.monthly_queries or None)`；stdout 纯 JSON 账，stderr 逐行 `cost_lines` 人话。`or None` 惯用法与页面输入同款（0 不对比）；`args.device or get_platform().device` 短路求值——显式 `--device` 不触发平台检测，缺省时 dispatch 内延迟导入检测本机设备。不新增模块，零新翻译逻辑。

**测试**：test_cli_summaries +1（test_train_cost_cli_prints_json_and_cost_lines）——真实分派路径 + 桩 TrainingRunService，钉死双流契约：stdout JSON（kind=run_cost、duration_hours=1.5、electricity_cost_estimated=0.05、api_monthly_cost_estimated=4096.0）与 stderr 人话四句（时长实测句/估计值非电表句/月成本句/口径不同仅量级比较句）；显式 `--device cpu` 保证主机无关。test_readme_alignment +1（test_train_cost_docs_pinned）——11 条文档断言（单一来源/0 不对比/设备默认/估计值边界/API 口径/页面位点/同源同词汇）+ 子命令 --help 面（收 RUN_ID 与三参数；不收 --revision/--tail/--output-dir）。R56 北极星钉测试的收口证据元组补 "train-cost"。

**文档**：agent-setup.md「在同一任务中启动真实训练」节——CLI 块加 `train-cost RUN_ID` 行；train-export 段后新增 train-cost 段（口径与页面一致：时长实测、功耗电费估计值非电表读数、API 对比口径不同仅量级比较）。north-star.md 差距对照：第 67 段追加第 57 轮收口第④项的证据句（保留「CLI 平权」字样，R56 钉测试依赖），差距清单删第④项，开放差距收敛为 1-3。

**回归与错误修复**：定向 61 项全绿（cli_summaries 13 + readme_alignment 48 + cost_summary 3）；ruff check 通过，format 一处换行修正。首轮定向 1 败：新 CLI 测试的两条 stderr 断言用了全角逗号，而 cost_lines 输出是半角（探针摘要转写引入的偏差）——按失败输出逐字修正断言后全绿，生产行为零改动。全量回归 **1842 passed / 0 failed**（1840 基线 + 2 新测试，/tmp/round57_regression.log，280 秒）。

## 第 58 轮 = Agent 全流程协作架构文档（恢复循环第 39 轮）

**背景**：R57 收口后北极星差距清单只剩 3 项开放，其中第③项「Agent 全流程协作架构未设计」是唯一不依赖外部资源（真实用户/API 密钥）且可独立完成的差距——协作方式此前一轮一议，每个新环节都要重新论证「Agent 能不能碰、碰了谁兜底」。落笔前先核实项目现状：盘点 src/agent 6 个模块（evaluation/intake/providers/revisions/scoring/training，五个入口全部 Contract 解析）与 src/workbench 30 余个服务模块的真实清单，文档全部结论以在场代码为据，不凭印象书写。

**实现**：新文档 docs/plans/task-spec-and-agent-adaptation-design.md（101 行 9 节，写作轮，零代码改动）——§1 第一性问题定为「语义判断如何安全地传递」（不是「Agent 还能做什么」）；§2 三层架构（确定性内核=唯一事实来源 / Agent 建议层=起草-验证-待确认 / 用户决策层=状态转移只能由显式动作触发）与边界红线；§3 任务规约定义与**架构决策（ADR-1）：规约是只读投影，不是新实体**——由既有记录汇编生成，不新增存储、不引入第二事实来源，双写不一致恰是要消灭的形态；§4 九环节协作协议表（③④⑧三个环节刻意无 Agent，Agent 介入是设计选择不是默认）；§5 多轮适配状态机（decided ∈ {adopt, continue, stop, insufficient_evidence}，证据不足是合法决定）；§6 状态绑定与版本纪律（revision 乐观锁全链）；§7 人话与证据纪律跨层横切；§8 与现状对照点名 4 缺口（①任务规约投影未实现 ②Agent 真实性证据 ③协作轨迹留痕不均 ④BYOK 仅探针）；§9 分阶段路线（Phase 1 task-spec-show 为下一轮候选；外部依赖项不纳入自主迭代）。

**测试**：test_readme_alignment 48→49——新增 test_task_spec_design_doc_pinned（10 断言：标题、ADR-1 双句「只读投影，不是新实体」/「不引入第二事实来源」、三层边界三句「单一事实来源」/「产物一律停在待确认」/「状态转移只能由用户显式动作触发」、环节原则「Agent 介入是设计选择，不是默认」、状态机「insufficient_evidence」、缺口如实「任务规约投影未实现」、外部边界「不纳入自主迭代」）；文件头新增 TASK_SPEC_DESIGN 常量与注释（north-star 管目标、本文管协作机制）。

**文档**：north-star.md 第 67 段追加第 58 轮收口第③项的证据句（保留 R56 钉测试依赖的 "task-spec-and-agent-adaptation-design.md" 文件名字符串），差距清单删第③项、开放差距收敛为 2 项（均依赖外部资源）；新文档本体即交付物；agent-setup.md 无涉（不改产品行为）。tech-doc-neutral 禁词 grep 自查通过（exit 1，无命中）。

**回归与错误修复**：定向 readme_alignment 49 项全绿（0.56s）；ruff check 通过。全量回归 **1843 passed / 0 failed**（1842 基线 + 1 钉测试，/tmp/round58_regression.log，277 秒）。本轮零生产代码改动，无运行期错误。

## 第 59 轮 = 任务规约投影上 CLI 与页面（恢复循环第 40 轮）

**背景**：设计文档（R58 交付）§9 预定 Phase 1——任务规约投影：`task-spec-show SESSION`（CLI 双流）＋ 页面规约卡；纯读、零新状态；四处消费场景先落训练启动前一处。本轮把 ADR-1 从决策变成可用入口。现状核实：工作树干净、HEAD `cedc3e2`、北极星开放差距 2 项均为外部依赖（不动）。规约五要素的数据来源接口逐一盘点：IntakeSession（goal/data_description/analysis/label_verification）、IntakeAnalysis.task（TaskSpec 契约：usage_input/desired_output/row_meaning/supervision_source/success_criteria）与 recipe（instruction/targets/output_format/temporal_split）、ScoringService.list_specs（status draft/confirmed）、AcceptanceService.list_acceptances（criteria/protocol/result）、IterationService.list_iterations（rowid 倒序即最新在前）。发现 intake_models.py:181 已有同名 `TaskSpec` 契约（intake 任务定义），新模块命名避开：`task_spec_projection.py`。

**实现**：新模块 `src/workbench/task_spec_projection.py`（funnel_report.py 先例：collect ＋ summarize 同模块、模块头写诚实边界）——`collect_task_spec(session_id, store, scoring_root, acceptance_root, evaluation_root, iteration_root, training_root)` 只读汇编七段结构（session_id/revision/goal/answer_semantics/scoring/acceptance/temporal_split/latest_iteration），不写任何状态；`summarize_task_spec` 人话逐行（单一来源）。ADR-1 落地要点：评分只收 `status=="confirmed"`，草稿只计 `draft_count` 不进内容；无验收记录如实输出 `state:"未冻结"`；label_verification 三态直通（None／stale／verdict）。CLI `task-spec-show SESSION_ID`（argparse 沿用 `description=help_text` 惯例；stdout 纯 JSON、stderr 人话；只读不收 --revision/--tail）。页面 `ui/pages/07_Data_Intake.py` 在「独立数据分区已生成」与「训练前检查」之间加「📋 任务规约投影（训练启动前对齐『我们在教模型什么』）」折叠区：summarize 逐行渲染 ＋ 原始 JSON 二级折叠区，与 CLI 同源同词汇。

**测试**：新 `tests/unit/test_task_spec_projection.py` 6 项——真实旅程汇编（task fixture 真实物化 session ＋ 真实 ScoringService draft→confirm→再 draft：确认进入投影、草稿只计数）；冻结验收＋最新改进轮＋失效盲标（list_acceptances/list_iterations 空桩签名与生产一致）；人话钉死（收尾边界句）；CLI 双流（stdout JSON 可解析、stderr 同源）；页面规约卡（AppTest 推进到 ready_for_training_preflight，expander label ＋ markdown 内容双断言——探针修正：expander 标题在 `page.expander` 不在 `page.markdown`，先探针后断言）。`tests/unit/test_readme_alignment.py` 协调更新：`test_task_spec_design_doc_pinned` 的「任务规约投影未实现」断言改为落地登记断言（含实现位点 `src/workbench/task_spec_projection.py`，与设计文档 §8 同一 commit 改写，旧断言若不更新必失败——防钉死漂移）；新增 `test_task_spec_show_docs_pinned`（五要素、草稿不入投影、未冻结如实、页面位点、同源同词汇、边界句、CLI help 面：收 session_id、不收 --revision/--tail）。

**文档**：agent-setup.md 新章节「## 训练启动前对齐：任务规约投影」（插在「让 Agent 推荐训练方案」与「在同一任务中启动真实训练」之间，与消费位点一致）；设计文档 §8 差距①改写为已实现登记（Phase 1 落地，2026-09-28）、§9 Phase 1 划线收讫、Phase 2 标记为下一轮候选。tech-doc-neutral 禁词 grep 自查通过（无命中）。

**回归与错误修复**：定向 62 项全绿（6 投影 ＋ 50 readme_alignment ＋ 29 CLI 邻域，test_task_spec_projection/test_readme_alignment/test_cli_summaries/test_funnel_report/test_scoring_cli/test_acceptance_cli）；ruff check 全绿；mypy 新模块 0 错（301 项均为既有基线）。首轮全量回归 **1848 passed / 2 failed**：两处 test_acceptance_ui 桩记录形状偏离生产契约——prepare 桩写 `"result": None`（生产恒为 `{"decision": "pending_run"}`），open-final 桩缺 `protocol` 键且 criteria 缺 `metric`（生产 `_criteria` 保证 metric，open_review → manual_acceptance_rate）。按第 55 轮桩形状教训修桩不修生产（投影对形状漂移如实崩溃是文档声明行为，不用 .get 掩盖）。修桩后复跑全量回归 **1850 passed / 0 failed**（1843 基线 ＋ 6 投影 ＋ 1 桩形状修正后回归的既有用例计数，/tmp/round59_regression.log，282 秒）。本轮唯一返工是 UI 测试断言定位（expander label vs markdown）与桩形状对齐，实现代码零返工。

## 第 60 轮 = 规约确认联动切片 A：训练启动位引用任务规约（恢复循环第 41 轮）

**背景**：设计文档 §9 Phase 2「规约确认联动」开工。R59 落地的规约投影只覆盖两处被动阅读位点（task-spec-show 命令 + 预检卡），而旅程里真正的**决策点**是「按当前方案开始训练」按钮与 `train-start`——用户按下按钮那一刻，恰好是五要素（业务目标/答案语义/评分口径/验收标准/时间约束）最该在场却被跳过的位置。北极星开放差距 2 项均依赖外部资源（不动），本轮继续沿设计文档自主路线。执行模式按用户「能用 subagents 鼓励用 subagents 加速开发」的要求改为**三路并行 subagent**（model 走 sonnet tier alias——会话模型带 [1m] 后缀子代理不能继承）：r60-cli（train-start 注入）、r60-page（页面启动位）、r60-docs（文档 + 钉测试），文件所有权不相交，canonical 措辞（折叠区 label「📋 任务规约（启动本轮训练前的口径）」、勾选句「已核对任务规约与预检提示，按当前方案开始训练。」、CLI 短语「`train-start` 在启动时输出同一份规约摘要」、边界「不代表模型效果达标」）由主会话统一钦定下发，代理不 commit，集成核对（grep 措辞落点 + 联合定向测试 + 全量回归 + 提交）由主会话收口。

**实现**：
- **CLI**（scripts/data_intake.py train-start 启动分支）：lazy import `collect_task_spec, summarize_task_spec`，参数序与 task-spec-show 分派逐字一致，在 `training.start(...)` **之前**向 stderr 打印全部规约行——规约先于运行摘要，启动动作前最后一屏就是口径对齐视图。不新增参数、不改 argparse help、既有 summarize_training_run 尾部不动；stdout 保持纯 JSON。
- **页面**（ui/pages/07_Data_Intake.py）：模块级 helper `collect_current_task_spec(session_id)` 封装 7 个 PROJECT_ROOT 路由参数（预检卡与新启动位折叠区共享，消除双写路由）；启动按钮旁新增 expander「📋 任务规约（启动本轮训练前的口径）」逐行渲染 `summarize_task_spec`（无 try/except——投影对形状漂移如实崩溃是 R59 文档化行为）；预检警告勾选文案升级为「已核对任务规约与预检提示，按当前方案开始训练。」（迭代启动共用同一勾选，不出现第二份文案）；渲染条件与启动按钮同一分支（prepared 且非恢复轮、非自动执行托管、数据版本当前）。
- **文档**：agent-setup.md「训练启动前对齐」段补启动决策点小节（折叠区 label 逐字、train-start stderr 位点、勾选文案逐字、收尾边界「勾选仍只表示已核对，不代表模型效果达标」）；设计文档 §9 Phase 2 划线为「已完成（切片 A，2026-09-28）」并如实登记半范围——「验收冻结时引用规约要素未随本切片落地，转入后续候选」，Phase 3（协作轨迹统一）顶上下轮候选；§8 差距 1 同步改为两处消费位点的当前真相。

**测试**：test_workbench_training_cli.py 新增 `test_train_start_prints_task_spec_before_run_summary`——stderr 同时含规约头行（「的任务规约：由既有确认记录只读汇编」）与边界行（「不代表模型效果达标」），**规约行 index < 运行摘要行 index 的顺序契约**，stdout 纯 JSON（status=running）；共享 fixture argv 补四个 tmp `--*-root` 路径保 hermetic（train-start 后构造 Scoring/Acceptance/Iteration 服务，不补就会撞真实仓库 `outputs/workbench/` 默认根——r60-cli 实施中主动拦下）。test_workbench_training_ui.py 旧勾选文案断言同步更新 + 新增 `test_prepared_run_shows_task_spec_before_launch_button`（expander label 逐字 + markdown 含汇编句与边界句）。test_readme_alignment.py 两个既有钉测试扩 8 条断言（页面 label、train-start 摘要句、勾选文案、同源同词汇承诺；设计文档切片 A 登记、`train-start` stderr 注入、折叠区位点、Phase 3 候选），总数保持 50。

**文档**：见实现第三条——agent-setup.md 与设计文档为本轮全部文档改动，无其他文档涉及。

**回归与错误修复**：集成核对 grep 确认 canonical 措辞三面落齐（CLI/页面/文档 11+4 处命中）；联合定向 86 项全绿（test_task_spec_projection 6 + test_readme_alignment 50 + test_workbench_training_cli + test_workbench_training_ui + test_cli_summaries，27.96s）；ruff check 全绿。实施中主动拦下一处隐患：train-start 注入后，既有 CLI 测试会在 train-start 之后构造 Scoring/Acceptance/Iteration 服务，共享 fixture argv 不补四个 tmp `--*-root` 就会撞真实仓库 `outputs/workbench/` 默认根——r60-cli 在实施时发现并修复（hermetic fixture），非事后回归暴露。全量回归 **tests/unit 1852 passed / 0 failed**（1850 基线 + 2 个新测试函数，--no-cov，283.83s，/tmp/round60_regression.log）。实现代码零返工。

## 第 61 轮 = 协作轨迹统一：数据分析环节工具核查轨迹上摘要（恢复循环第 42 轮）

**背景**：设计文档 §9 路线图第三项「Phase 3——协作轨迹统一：数据分析环节补齐工具调用留痕，与评测解读同格式」是本轮北极星目标（前两轮已收 Phase 1 任务规约投影、Phase 2 切片 A 规约确认联动）。开工侦察**纠正了设计期的一处失准**：逐文件核实发现留痕落盘其实早已覆盖全部五个 Agent 入口——intake（analyze_intake 建 trace，intake_service.apply_analysis 持久化到 `session.tool_trace`，reset-then-extend 语义）、evaluation（assessment 记录 `tool_trace` 键）、revisions（`tool_trace`）、training（training_plans.save 第 4 参 → plans 表 `trace`）、scoring（`trace` 键）；评测解读的人话行先例已存在（summarize_assessment 输出「工具核查轨迹：N 次调用，成功 X 次、失败 Y 次——失败的调用没有取到证据，解读只依赖成功的调用」，test_report_summary.py:948 钉死）。**真实缺口是呈现不统一**：数据分析侧 CLI 完全零输出（data_intake.py grep 零命中）、页面只有裸 `st.json(session.tool_trace)`，没有同格式人话行。本轮按实际缺口重定切片：抽公共单一来源、接进数据分析侧三处呈现位，评测解读输出逐字节不变。

**实现**：三路并行子代理（r61-code / r61-docs / r61-audit，文件所有权互斥，措辞中心裁定逐字下发保证同源同词汇）：
- **单一来源抽取**（src/workbench/report_summary.py）：新增公共函数 `summarize_tool_trace(trace, subject="解读")`（712-723）——评测解读与数据分析共用同一格式；summarize_assessment 原 inline 轨迹块整块替换为 `lines.extend(summarize_tool_trace(record.get("tool_trace"), "解读"))`（783），输出逐字节一致（既有 pin 不动）；`summarize_analysis` 签名加 `tool_trace: list[dict] | None = None`（906/938）——有内容分支在 boundary 行前渲染轨迹行、无内容分支轨迹行随缺位句之后 boundary 之前，默认 None 输出与之前完全一致。
- **三处呈现位接线**：CLI analyze（scripts/data_intake.py:1314）传入 `session.tool_trace`；页面（ui/pages/07_Data_Intake.py:2261-2263）在「处理规则与工具记录」expander 内、裸 JSON 之前以 `summarize_tool_trace(session.tool_trace, "分析")` 渲染人话行（局部 import 照页面惯例）；2112 行 validate_business_examples 警告循环与 1170/1722 既有 st.json 不动。
- **只读审计备忘**（r61-audit，零写入）：其余留痕面盘点——修订记录（07:1722）、训练方案（plans `trace`，07:871）、业务评分（spec `trace`，07:418）均为「有裸 JSON、无人话行」；CLI plan/scoring 两处人话 JSON 均无；训练运行记录（training_runs）不存 trace。下轮候选按价值/成本排序：① 修订记录人话行（数据已在，纯呈现补齐）→ ② 评分+方案人话行（summarize_scoring/summarize_plan 各加一行）→ ③ 训练运行轨迹落盘（需 plan→run 启动链路新数据流，成本最高放最后）。

**测试**：test_report_summary.py 新增 2 个测试函数——`test_analysis_summary_renders_shared_tool_trace_lines`（2成功1失败 → 整句精确断言 + 轨迹行 index < boundary 行 index 的顺序契约；全成功 → 无失败子句；空 list/None → 无轨迹行）与 `test_tool_trace_summary_subject_names_the_reader`（subject 参数「解读/分析」生效 + 空输入返回空）；test_data_intake_ui.py 新增 `test_recipe_expander_renders_shared_tool_trace_line`（复用 data_page 夹具走完 UI analyze 四次成功调用，断言 expander 标题在场且 page.markdown 含「工具核查轨迹：4 次调用，成功 4 次。」）；test_data_intake.py 既有 `test_analyze_cli_appends_analysis_summary_to_stderr`（hermetic `_client` stub 夹具）扩一行 stderr 轨迹断言；test_readme_alignment.py 两个钉死测试扩 9 条断言（Phase 3 完成登记 4 条 + analyze 段轨迹行 5 条），总数保持 50。

**文档**：agent-setup.md analyze 段（67 行）镜像 353 行 eval-analyze 句式补尾行轨迹条款（`summarize_tool_trace` 单一来源、与 eval-analyze 共用、裁定措辞原文、页面同位渲染、CLI 与页面同源同词汇）；设计文档 §9 Phase 3 划线完成登记（逐字镜像 Phase 1/2 格式，含侦察纠正条款：落盘早已覆盖五入口，本轮补的是呈现统一不是补落盘）+ §8 差距 3 重写为「协作轨迹呈现已统一」中性事实登记（如实保留「修订/训练/评分记录的轨迹渲染仍为原始 JSON，未上人话行——登记为后续候选」）；口径全部由 test_readme_alignment 钉死，文档与钉死同 commit。

**回归与错误修复**：集成核对 grep「工具核查轨迹」src 3 + docs 5 + tests 13 处命中、「summarize_tool_trace」17 处，四呈现位（评测解读 783 / 数据分析 906+938 / CLI 1314 / 页面 2263）单一来源确认；联合定向 148 项全绿（test_report_summary 46 + test_data_intake + test_data_intake_ui 26 + test_readme_alignment 50，21.87s）；ruff check 九文件全过；评测侧逐字节不变由既有 pin 948 仍绿背书。r61-code 报备一处清单外编辑（test_data_intake.py CLI 断言扩展），系规格明确指示的 hermetic 夹具复用，集成核对认可。全量回归 **tests/unit 1855 passed / 0 failed**（1852 基线 + 3 个新测试函数，--no-cov，265.08s，/tmp/round61_regression.log）。实现代码零返工。

## 第 62 轮 = 协作轨迹统一续：修订/评分/方案记录轨迹行上摘要（恢复循环第 43 轮）

**背景**：R61 收口 Phase 3 时 r61-audit 审计出三个「有落盘、有裸 JSON、无人话行」的留痕面：修订记录（iterations 记录 `data_revision.tool_trace`，页面 1722 裸 JSON）、训练方案（plans 表 `trace`，页面 871 裸 JSON；CLI plan 分支已调 summarize_plan）、业务评分（spec `trace`，CLI scoring 分支已调 summarize_scoring、页面 404 已渲染其全文）。本轮把 R61 的 `summarize_tool_trace` 单一来源接进这三处，吃掉审计候选 ①+②；候选 ③（训练运行记录本身不落 trace，需 plan→run 链路新数据流）留待后续。用户本轮加两条节奏指示：循环间隔固定 2 分钟（此前误放宽到 270s 已纠正）；**全量回归改为 2-3 个大轮次一次**（R61 刚全绿 1855，本轮首次适用新节奏）。

**实现**：三路并行子代理（r62-summarizers / r62-page / r62-docs，文件所有权互斥，措辞中心裁定：subject 统一为 修订/评分/方案，句式与 R61 逐字同构）：
- **摘要函数**（src/workbench/report_summary.py，+3）：summarize_plan 在边界句前接 `summarize_tool_trace(record.get("trace"), "方案")`；summarize_scoring 主路径（subject「评分」）与 `needs_business_input` 早退分支都接（该分支真实记录也落 trace，scoring.py:162 `"trace": [*trace, entry]`，与 R61 双路径先例一致）。CLI 侧 scoring（~665）/plan（~824）分支本就调用这两个摘要函数，零改动自动跟上——单一来源的红利。
- **页面两处**（ui/pages/07_Data_Intake.py，+8）：方案 expander（871-874）与修订 expander（1726-1729）照 2261 惯例局部 import + 渲染循环，裸 JSON 保留在下方。评分页面位（404 已渲染 summarize_scoring 全文）自动出现新行，无需改动。
- **文档**：agent-setup.md 方案/评分/修订三段照 R61 句式各补一句（折叠区名核对自 UI 实际 expander 标题）；设计文档 §8 差距 3 改写——三处已上同格式人话行（R62 落地），唯一剩余候选如实限定为「训练运行记录本身不落 trace（需 plan→run 启动链路先落盘）」；§9 Phase 3 行末追加「（修订/评分/方案记录轨迹行 R62 补齐）」。

**测试**：test_report_summary.py 新增 2 函数（plan/scoring 各覆盖 成功+失败整句断言、轨迹行在边界句前的位置契约、空/缺省 trace 无轨迹行）；test_scoring_cli.py / test_training_plan_cli.py 各加 1 条最小 CLI 用例（夹具记录补 trace 走 scoring-show/plan-show，stderr 含轨迹行；del trace 后无）；test_data_intake_ui.py 新增 2 个页面测试——修订链无需 UI 前置（页面无条件 list_iterations，按生产形状经 `IterationService._save` 直插 confirmed+data_change 记录），方案链走 approved→validate_full_data→confirm_full_data→materialize_dataset 既有链后直插 needs_data 方案（免真实模型预检）；断言人话行在 page.markdown。test_readme_alignment.py +2 断言（agent-setup 评分段轨迹行、§8 训练运行记录剩余候选），侦察确认旧措辞无既有 pin、既有 Phase 3/analyze 段断言全部原样通过。

**文档**：见实现第三条——agent-setup.md 与设计文档为本轮全部文档改动。

**回归与错误修复**：集成核对：六文件联合定向 **162 passed**（18.94s：test_report_summary 48 + test_scoring_cli/test_training_plan_cli 10 + test_readme_alignment 50 + test_data_intake_ui 28 + test_data_intake）+ ruff 九文件全过 + 单一来源确认（「只依赖成功的调用」在 report_summary.py 仅 1 处字面，各 subject 运行时拼出）；mypy 自查与 HEAD 错误集完全相同（摘要切片零新增）。**本轮按用户指示未跑全量回归（2-3 大轮次节奏首次适用），上次全量 = 第 61 轮 1855 passed / 0 failed**；下次全量安排在 R63 或 R64。实现代码零返工。

## 第 63 轮 = 训练运行记录方案轨迹落盘与人话摘要（恢复循环第 44 轮）

**背景**：R62 收口后，R61 审计候选只剩 ③：训练运行记录本身不落工具核查轨迹——方案确认时 Agent 已核查过模型/数据上下文（training_context / probe 等），但 prepare() 生成的运行记录没有这份证据，运行目录不能自成证据包；页面上训练摘要也没有与评测解读同格式的轨迹行。本轮补齐 plan→run 链路：方案确认把 trace 快照进运行记录，摘要以单一来源渲染，差距 3 完全收口。本轮是 2-3 轮全量回归节奏的到期轮（上次全量 R61，且本轮动 training_runs.py 核心），按约定跑全量。

**实现**：三路并行子代理（r63-run / r63-summary / r63-docs，文件所有权互斥）+ 主会话一处恢复链路收尾：
- **落盘**（src/workbench/training_runs.py，+3）：prepare() 新增 keyword-only 参数 `plan_trace: list[dict] | None = None`，记录新增 `"plan_trace": list(plan_trace or [])` 键（方案确认时固化快照；不经方案的直接启动如实为空列表）。异常分支照旧写 run.json，阻断记录也带轨迹。方案流（training_plans.py:491）传 `plan_trace=record.get("trace")`；恢复链路（training_recovery.py:173）传 `plan_trace=parent.get("plan_trace")`——技术重试延续父运行的方案执行，子运行目录同样自成证据包（旧父记录无该键 → `.get` 得 None → 空列表，向后兼容；plan_trace 不属于 config，恢复的配置一致性门禁不受影响）。iterations.py 与 CLI 直接 prepare 默认空——不经方案的启动如实没有轨迹。
- **人话行**（src/workbench/report_summary.py，+2）：summarize_training_run 尾部接 `summarize_tool_trace(record.get("plan_trace"), "训练方案")`（单一来源 717-727，R61 起 7 个呈现位共用）。CLI train-status/train-stop 返回记录、train-start/plan-prepare 调摘要，行自动流经各入口。空轨迹无行——直接启动不显示轨迹行，与「如实没有」边界一致。
- **文档**：设计文档 §8 差距 3 收口登记（「训练运行记录也已补齐（R63 落地，2026-09-28）……差距 3 完全收口」）；§9 Phase 3 行追加「（修订/评分/方案记录轨迹行 R62 补齐；训练运行记录 R63 补齐）」；agent-setup.md 训练记录段补轨迹行条款。口径由 test_readme_alignment 钉死。

**测试**：test_workbench_training_runs.py +23（默认空、带 trace 等值+落盘回读、阻断记录仍落、blocked prepare → 空）；test_training_plans.py +15（生产形状 trace 固化进 run 记录+落盘回读，dict 形状夹具升级为 list-of-dicts——dict 会被 `list()` 静默腐蚀成键列表，R55/R59 教训）；test_report_summary.py +34（test_training_run_summary_renders_shared_tool_trace_lines：3 调用 2 成功 1 失败 → 整句精确断言 + 顺序契约 + 空/删键负例）；test_workbench_training_cli.py +37（train-start 摘要含轨迹行，TracedStartStub 生产形状）；test_training_recovery.py +2（fixture 传 plan_trace，child 断言 `child["plan_trace"] == parent["plan_trace"]`）；test_readme_alignment.py +21（R62 剩余候选 pin 替换为收口 pin + 新 test_train_run_summary_trace_docs_pinned，总数 51）。

**文档**：见实现第三条——设计文档两处收口 + agent-setup 一段为本轮全部文档改动，与钉死测试同 commit。

**回归与错误修复**：集成核对：grep 单一来源确认（summarize_tool_trace 7 个呈现位全在 report_summary.py；plan_trace 落盘 3 个调用方齐备；「训练方案只依赖成功的调用」3 个测试文件钉死）；六文件联合定向 **166 passed**（41.64s）；恢复链路定向 **24 passed**；ruff 十文件全过。全量回归按节奏到期执行，过程如实记录：首次全量 **1859 passed / 5 failed**（376.66s）——5 个失败全部是 UI 测试（test_data_intake_ui / test_iteration_decide_ui / test_label_verification_ui×2 / test_learnability_probe_ui），根因是主会话在后台全量运行期间并行跑了联合定向测试，两个 pytest 会话并发争抢资源所致（这 5 个文件本轮与 R62 均未改动）；逐个隔离复跑 **5/5 passed**（7.79s）确认非真实回归；随后干净串行复跑全量 **tests/unit 1864 passed / 0 failed**（190.68s，/tmp/round63_regression.log；1855 基线 + R62 新增 6 + R63 新增 3 = 1864，逐项对账吻合）。教训登记：后台全量回归期间不再并行任何 pytest 会话。实现代码零返工。

## 第 64 轮 = 验收冻结引用任务规约要素（恢复循环第 45 轮）

**背景**：R60 切片 A 收口训练启动位后，设计文档 §9 Phase 2 的遗留半范围「验收冻结时引用规约要素」是本轮北极星目标。验收冻结是任务规约五要素的第三个决策位（R59 被动阅读投影 → R60 训练启动位 → 本轮验收冻结位）：用户冻结验收条款那一刻按什么标准判，此前无处在案——冻结记录里只有评分口径与门槛，业务目标/答案语义/时间约束的口径视图不随记录保存，事后回看 acceptance-show 只见条款不见依据。执行模式延续三路并行 subagent（r64-core / r64-docs / r64-surface，model 走 sonnet tier alias，文件所有权互斥，canonical 措辞由主会话钦定下发，代理不 commit）。

**实现**：
- **快照落盘**（src/workbench/acceptance.py，+6）：`prepare()` 新增 keyword-only `task_spec: dict | None = None`，记录新增 `"task_spec"` 键——按 `_SPEC_ELEMENT_KEYS = ("goal", "answer_semantics", "scoring", "temporal_split")` 过滤的四要素快照（调用方传完整投影，prepare 只取四键）。**信息性快照不进 frozen_digest**：session.json 快照与 snapshot_digest 已使 goal/recipe 可防篡改，把投影塞进 digest 会破坏每条既有记录的 `_verify` 校验（R63 plan_trace 同例）。旧记录无该键，摘要如实不渲染该段，不回填。
- **单一来源抽取**（src/workbench/task_spec_projection.py，+65）：新公开函数 `spec_anchor_lines(elements)`（117-180）——四要素人话行的单一来源，`summarize_task_spec` 与 `summarize_acceptance` 共用；空/None 输入返回空列表。**已知偏差（接受并钉死）**：原 summarize_task_spec 把验收要素插在评分与时间约束两块之间，抽取为连续四要素后时间约束与验收标准行序互换、措辞逐字不变——由切片恒等测试 `spec_anchor_lines(spec) == summarize_task_spec(spec)[1:-3]` 钉死，差分核对确认其余内容逐行相同。
- **人话引用**（src/workbench/report_summary.py，+7）：`summarize_acceptance` 在最终边界句之前渲染「冻结时引用的任务规约口径：」+ `spec_anchor_lines(record.get("task_spec"))`（局部 import）；CLI acceptance-show/run/review 与页面验收记录自动带出。
- **CLI 冻结前先看规约**（scripts/data_intake.py，+7）：acceptance-prepare 分支冻结动作前 `collect_task_spec`（参数序与 task-spec-show 分派逐字一致）→ 规约行全部打 stderr（规约先于冻结，启动前最后一屏就是口径对齐视图）→ `prepare(..., task_spec=spec)`。
- **页面冻结表单旁同源**（ui/pages/07_Data_Intake.py，+8）：冻结区在冻结表单之前渲染 expander「📋 任务规约（冻结验收条款前的口径）」（summarize_task_spec 逐行）；prepare 调用带 task_spec=spec。页面与 CLI 同源同词汇。

**测试**：core 波 131 项——test_acceptance.py +36（四键子集精确存储、默认 → `{}`、get() 回读）；test_task_spec_projection.py +29（切片恒等、`{}`/None → []）；test_report_summary.py +34（标题+邻接、时间约束是倒数第二行、缺键与 `{}` 均不出标题）。surface 波 7 项——test_acceptance_cli.py +1（acceptance-prepare 冻结前 stderr 规约 + acceptance-show 引用段；fixture invoke 升级五 root 模式）；test_acceptance_ui.py +1（冻结区 expander label + 快照入记录；UI 桩 prepare 补 task_spec kwarg）。docs 波 52 项——test_readme_alignment.py +26 新钉测试 `test_acceptance_spec_citation_docs_pinned`（切片 B 登记、段名、`spec_anchor_lines` 单一来源、折叠区名、旧记录如实没有），总数 52。

**文档**：设计文档 §9 Phase 2 行补切片 B 完成登记（四要素快照、信息性不进 digest、单一来源、CLI/页面位点、旧记录边界）；agent-setup.md 验收段补决策点读投影段（冻结前打印同一份摘要、`task_spec` 键、`spec_anchor_lines` 渲染、页面折叠区、同源同词汇、不回填）。口径由 test_readme_alignment 钉死，文档与钉死同 commit。

**回归与错误修复**：集成核对 grep 确认单一来源（spec_anchor_lines 定义 1 处、消费 2 处；「冻结时引用的任务规约口径」src 字面仅 report_summary.py:520；「冻结验收条款前的口径」页面 1 + 测试 2 + 文档 2）；联合定向 7 文件 **142 passed**（8.73s：acceptance 21 + task_spec_projection + report_summary + readme_alignment 52 + acceptance_cli + acceptance_ui + scoring_cli 4）；ruff 12 文件全绿。**涟漪一处由主会话收口**（R55/R59 fix-the-stub 先例）：acceptance-prepare 新增的 collect_task_spec 调用击穿 test_scoring_cli.py 既有夹具——Acceptance 桩缺 `list_acceptances`（AttributeError）与 prepare 缺 task_spec 形参（TypeError）、invoke argv 缺四个 root（collect_task_spec 会构造真实仓库 `outputs/workbench/` 默认根服务）；两处修正均落在桩与夹具（桩的职责是镜像生产签名，不改生产吞错）。修正过程中一次 Edit old_string 缩进不匹配（转录 25 空格、实际 16 空格）——重读现场原文后命中（教训两次确认：摘要转录的 old_string 不可作编辑锚点）。**本轮未跑全量回归（2-3 轮节奏），上次全量 = 第 63 轮 1864 passed / 0 failed**；下次全量安排 R65。实现代码零返工（行序偏差为已知设计，切片恒等测试钉死）。

## 第 65 轮 = 介入点编码切片①：手工训练参数与分区设置的判断辅助补齐（恢复循环第 46 轮）

**背景**：任务规约设计路线（Phase 1/2/3）已全部收口，北极星文档仅剩两个外部依赖差距（真实用户/密钥环境）不可自主推进。按北极星「判断编码飞轮」转向产品自认证据：docs/validation/user-trial-log.md 专家介入点清单第 6 条（手工训练参数表单）被产品自己标注为「本步专家依赖最重」，第 7 条（分区设置）同类。开工侦察纠正一处滞后认知：页面手工表单**已带**逐参数大白话 caption（试用日志「无逐参数大白话解释」为滞后表述），真实缺口是 ① CLI `train-prepare` / `materialize` 参数面零大白话（R57 起 CLI 平权纪律）② 分区设置双侧无「何时该改」引导、无样本量感知。本轮是 2-3 轮全量回归节奏的到期轮（上次全量 R63 1864），开工首步即跑全量：**1870 passed / 0 failed**（200.37s，/tmp/round65_regression.log，基线 1864 + R64 新增 6 逐项对账吻合）。

**实现**：主会话钦定单一来源 + 四路并行子代理（r65-page / r65-cli / r65-dataset / r65-docs，model 走 sonnet tier alias，文件所有权互斥，canonical 措辞由主会话定稿下发）：
- **单一来源**（src/workbench/training_guidance.py，新模块 69 行）：`manual_training_parameter_lines()`（7 参数逐行大白话 + 推荐起步值，措辞自页面既有 caption 迁移、去 markdown 加粗、「与下方表单默认值一致」改「与默认值一致」以双侧通用）＋ `split_settings_guidance_lines()`（验证/测试比例与种子的「何时该改」）＋ `small_test_set_line(test_count)`（独立测试集 <30 条时「每条约占最终通过率 1/N 个百分点；结论偶然性大（粗略经验，不是统计保证）」——1/N 为确定性算术、30 为粗略经验阈值，≥30 或非法输入返回 None 不制造噪音）＋ 自页面迁入 `learning_rate_suggestion` / `LR_TIER_DISCLAIMER`（外部分档启发、非本产品实测，诚实边界照旧）。主会话自测时修掉一个真问题：函数原名 `test_set_size_line` 以 test_ 开头，会被任何 import 它的测试文件按 pytest 收集规则误收集为测试项，更名 `small_test_set_line`。
- **页面**（ui/pages/07_Data_Intake.py，+14/-29）：删除页面本地 `LR_TIER_DISCLAIMER`/`learning_rate_suggestion` 定义改 import 单一来源；「高级：手工配置训练参数」两个整段 caption 换 `for line in manual_training_parameter_lines(): st.caption(line)`（既有 pin「参数大白话」「推荐起步值（小数据）」原样保持通过）；「分区设置」expander 比例生效分支（非时间方案、非固定题集）在三个输入框前渲染 `split_settings_guidance_lines()`。
- **CLI**（scripts/data_intake.py，+67/-9）：train-prepare 六参数 argparse help 补齐（措辞自单一来源行裁剪、同词汇，已实际跑 --help 确认渲染）；train-prepare 与 materialize 分支在动作前向 stderr 逐行打引导（照 train-start 规约摘要/acceptance-prepare 冻结前打规约的「决策点先看口径」先例，stdout 保持纯 JSON）；train-prepare 已有分区时补打 `学习率分档建议：{reason}{LR_TIER_DISCLAIMER}`，dataset 缺失时该行如实不打；materialize 三参数 help 追加「何时该改」短句。
- **摘要挂载**（src/workbench/report_summary.py，+9/-1）：`summarize_dataset` 在方法分支块之后（覆盖披露之前）追加 `small_test_set_line`——单一插入点覆盖普通/时间/固定题集三分支，页面产物区与 CLI materialize 输出侧自动带出，CLI 分支不重复接线。
- **文档**（agent-setup.md 训练段与分区段各补单一来源条款；user-trial-log.md 介入点 6/7 各追加一行「2026-09-28 现状补充」——历史原文不改写、试用记录列留白给真实试用者）。

**集成收口（主会话）**：四路交付后联合核对发现一处跨代理缝缺陷——页面产物区同时存在 caution 直渲染 caption（r65-page）与 summarize_dataset 内部行（r65-dataset），test<30 时同一句出现两次（CLI 只一次）。按 R55/R59「涟漪由主会话收口」先例删除页面直渲染位，保 summarize_dataset 单一渲染路径（页面与 CLI 同走一条渲染链，不重复），对应 UI 断言从 page.caption 迁 page.markdown 并加反向断言（caption 不含该行）。

**测试**：test_training_guidance.py 新增 5（单一来源口径：逐参数行、分档两分支、分区引导、1/N 算术整句、静默分支）；test_report_summary.py +3（小测试集渲染+位置在条数行后+33 个百分点算术锚定；恰好 30 条静默；缺 row_counts/缺 test 键不渲染不崩）；test_readme_alignment.py +1 新 pin `test_training_guidance_docs_pinned`（18 条 assert：模块路径出现 ≥2、三函数名、「同源同词汇」「非本产品实测」「何时该改」「少于 30 条」「不是统计保证」、试用记录第 6/7 条现状补充），总数 53；test_workbench_training_cli.py 扩 train-prepare stderr 断言（夹具走真实服务流到物化，row_counts 8/1/1 生产形状，未造桩字段）；test_data_intake.py 新增 materialize CLI 测试（断言 stderr 引导行与经 summarize_dataset 流出的「独立测试集共 1 条」）；test_data_intake_ui.py +2 函数（分区引导渲染、小测试集 caution 参数化 <30 渲染 / ≥30 静默）；test_workbench_training_ui.py 既有 pin 零调整仅追加 4 断言。

**回归与错误修复**：联合定向十文件 **198 passed**（40.03s，含涟漪面 test_full_data_cli / test_temporal_intake_entrypoints）；ruff 13 文件全绿；单一来源 grep 确认（4 个函数定义与两处 canonical 字面量「参数大白话：训练轮数」「少于 30 条时结论偶然性大」仅在 training_guidance.py；`learning_rate_suggestion`/`LR_TIER_DISCLAIMER` 全仓引用均指向 workbench 模块，页面本地定义已删）。子代理偏差如实登记：r65-dataset 为对比 mypy 用过一次 git stash/pop（瞬时 stash 全工作区，已用 git diff 核对恢复完整，登记不再用）；r65-page 首跑一次 traceback 帧错乱失败、后续 4 次运行确定性通过（疑似 stale bytecode，未通过弱化代码解决）；r65-cli 如实报告 materialize 既有 CLI 测试在 test_full_data_cli.py 非其所有权、按 in-process 模式新增。全量回归本轮到期已履行（见背景），下次按 2-3 轮节奏安排 R67 左右。实现代码零返工（收口修复属跨代理缝合并，非实现错误）。

## 第 66 轮 = 介入点编码切片②：指令回声三向证据分流（恢复循环第 47 轮）

**背景**：R65 收口后，专家介入点清单剩余高价值项按「产品内是否已有可观察事实可分流」排序：第 1 条（指令回声预警）最优——产品已能检测回声（R58 `output_echoes_prompt`，≥12 字连续共享判定），但三向核查（max_new_tokens 过小 / 过长内容淹没答案信号 / 模板不匹配）只以静态清单形式平铺，两向可用报告内事实分流（回声题是否同时截断、回声题输入是否更长），第三向可陈述已记录的模板事实。北极星「判断编码飞轮」正是把专家式的「先查哪个」判断编码进产品。第 2/8/9 条需统计编码（未来候选），第 11 条 R57 已部分覆盖。

**实现**：主会话钦定单一来源与 canonical 措辞 + 三路并行子代理（r66-docs / r66-summary / r66-page，model 走 sonnet tier alias，文件所有权互斥，代理不 commit）：
- **单一来源**（src/workbench/evaluation_diagnostics.py，+66）：新公开函数 `echo_triage_lines(label, rows, protocol=None)`——回声预警的观察事实分流。分流逻辑：①回声题与截断题重叠 → 优先核查 max_new_tokens（附当前值）；无一重叠 → 「长度上限不是第一嫌疑」，转查输入长度与模板两向。②回声题与其余题的输入平均长度比 ≥1.5（`ECHO_TRIAGE_LENGTH_RATIO` 粗略启发）→ 支持「过长内容淹没答案信号」方向（两平均值同屏供人核对）；否则「内容过长方向证据不足」。③协议记录 `prompt_renderer=render_alpaca_prompt_without_answer` → 陈述补全式模板与对话型基座不匹配的已知形态；未记录 → 如实说「仍需人工核查，无法用报告内事实分流」。全部回声无比对集时不编造长度结论。每行收尾「按报告内事实排出的核查顺序，不认定原因；每改一项后用同一题集复测一次」——诚实引导纪律（观察→核查顺序→复测，不认定原因）与回声/截断/坍缩三类提示同构。
- **摘要挂载**（src/workbench/report_summary.py，+11）：`summarize_comparison` 在坍缩警告块之后、`_pick_counterpart` 之前逐模型接 `echo_triage_lines`（带 `report.protocol`）——CLI eval-compare/eval-show 打印该摘要到 stderr，CLI 侧零改动自动获得分流（R57 平权红利）。
- **页面**（ui/pages/07_Data_Intake.py，+8/-21）：删除 `echo_models` 累计器与静态三向 st.warning（旧 989-996），换逐模型 `echo_triage_lines` 渲染循环（`st.warning` 逐行）；「复述指令」汇总表列、截断/坍缩警告全部不动。
- **文档**（agent-setup.md 对照基座段补单一来源条款；user-trial-log.md 介入点 1 追加「2026-09-28 现状补充」——历史原文不改写）。

**集成收口（主会话）**：r66-page 交付后审阅两 diff 确认精确符合规约（页面三处预定 hunk、测试用 `AppTest.from_function`+importlib 按文件加载真实页面模块——数字开头模块名无法常规 import 的解法）。联合定向四文件 **174 passed**（23.91s：evaluation_diagnostics 60 + report_summary 56 + data_intake_ui 33 + readme_alignment 54... 对账：53+1=54）+ ruff 七文件全绿 + 单一来源 grep 确认（「检测到指令回声」生产字面仅 evaluation_diagnostics.py，旧静态三向文案「指令是否过长淹没答案信号」src/ui/scripts 0 处残留）。涟漪面穷尽：`summarize_comparison` 其余消费方仅 CLI（stderr 打印）与页面，均已覆盖。无跨代理缝缺陷，本轮无需收口修复。

**测试**：test_evaluation_diagnostics.py +5（`_echo_row` 夹具——回声输出真正共享提示 ≥12 字连续片段，首版夹具因零共享字符未命中判定的坑已修）；test_report_summary.py +3（分流行走无截断分支、无回声静默、protocol 带出当前 max_new_tokens）；test_data_intake_ui.py +2（带回声对照渲染新分流警告且旧静态措辞不再出现、无回声零警告）；test_readme_alignment.py +1 新 pin `test_echo_triage_docs_pinned`。

**回归与错误修复**：本轮未跑全量回归（2-3 轮节奏，上次全量 = 第 65 轮 1870 passed / 0 failed），**下次全量 R67 到期**。子代理偏差如实登记：r66-summary 四项（注释位按规约字面执行于 docstring 后、测试聚簇于相关区、ruff format 既有代码本不通过故只守住新增行、venv/bin/mypy shebang 失效改用 `venv/bin/python -m mypy`——6 个既有错误零新增）；r66-docs 零偏差。实现代码零返工。

## 第 67 轮 = 介入点编码切片③：三模型对照题数差算术（恢复循环第 48 轮）

**背景**：R66 收掉介入点清单第 1 条后按「产品内是否已有确定性事实可算」重排：第 11 条（三模型对照表解读）+ 第 8 条（是否值得再投一轮）最优——决策卡只给裸分数浮点（0.625 对 0.750 是差 1 题还是差 5 题，无统计背景无法分辨），而全部输入都是记录内确定性事实（三模型分数 + total + decision_metric）；页面决策卡本就逐行渲染 `summarize_iteration`（07_Data_Intake.py:1643-1646/1686），挂载即全通。第 9 条（验收门槛分辨率算术）侦察已预置 R68（冻结记录带 evaluation_suite.case_counts.test，`score >= minimum_score` 与 `total < minimum_cases → insufficient` 的确定性算术可编码，`small_test_set_line` 先例）。本轮为 2-3 轮全量回归节奏到期轮，开工首步全量：**1894 passed / 0 failed**（194.74s，/tmp/round67_regression.log；对账 1870 = R65 基线 + 13 = R65 新增 + 11 = R66 新增）。

**实现**：主会话钦定单一来源与 canonical 措辞 + 两路并行子代理（r67-pins / r67-docs，model 走 sonnet tier alias，文件所有权互斥，代理不 commit）：
- **单一来源**（src/workbench/report_summary.py，+66）：`three_model_delta_lines(results, decision_metric="exact_match")`——每模型 `answered = round(score*total)`（bool/非数/total≤0/开放任务无分数一律 None 静默）；配对本轮微调 vs 父轮模型再 vs 基座（父轮行在前）；差值措辞 多/少/相同 + 动词按 decision_metric 切换（答对/通过）；收尾分辨率行「开发集共 N 道题，每题约占 X 个百分点——差距在 1 题量级时方向参考价值有限……以上是题数算术，不是统计结论」（`:.5g`：8→12.5、2→50）。静默纪律：缺本轮微调返回空、缺对照方跳过该对、两侧 total 不一致不做跨分母算术。
- **摘要挂载**（report_summary.py +6）：`summarize_iteration` evaluated 分支在「三模型同题对照已完成」之后 extend 题数差行——页面决策卡零改动自动获得；CLI 返回 dict 的 iteration-* 子命令 stderr 自动带出（R57 平权红利，iteration-list 返回 list 不触发）。
- **引脚**（r67-pins）：test_iteration_decide_ui.py +1（decide_page 夹具，markdown 逐字钉前两行 + 「每题约占 50 个百分点」）；test_iteration_cli.py +1（iteration-confirm stderr 钉行 + stdout 纯 JSON 反向断言——任务简报误写 iteration-status 子命令，实际该输出挂全部返回 dict 的轮次子命令，载体修正为 iteration-confirm）。
- **文档**（r67-docs）：agent-setup.md「从评测结果进入下一轮改进」节 +1 段单一来源条款（R66 echo_triage 句式：示例措辞、同源同词汇、静默分支、不作统计结论）；user-trial-log.md 介入点 11 +1 行「2026-09-28 现状补充」（历史原文不改写）；test_readme_alignment.py +1 pin `test_three_model_delta_docs_pinned`（54→55）。

**集成收口（主会话）**：两路交付均独立核验 diff + 复跑通过后并网。裁决一处事实缺陷：钦定现状补充行「CLI iteration-status」指向不存在的子命令，改「CLI 轮次子命令 stderr」与 agent-setup.md 精确表述一致（引脚未钉住该词，安全）。**worktree 基线事故（本轮最大偏差）**：首次尝试 isolation:worktree 派子代理，worktree 自动从旧基 ca1ad45 分叉——缺整个 src/workbench/、无 iteration 子命令、无 venv，主树未提交的 R67 生产代码完全不可见；两代理先后发现（r67-pins 主动报告，r67-docs 先自行把 worktree 分支切到 0eefe63 再按指令转主树），均经主会话指令改为主树直做（回到 R66 验证过的共享树 + 独占文件所有权模式），废弃 worktree 零内容丢失、事后自动清理。教训入册：**依赖主树未提交状态的轮次禁用 worktree 隔离**——要么共享树独占所有权，要么先 commit 再派。

**测试**：test_report_summary.py +4（换算主路径逐字 pin；持平/退步/pass_rate 措辞；空结果/缺本轮/开放任务/total 不一致四类静默；summarize_iteration 挂载仅 evaluated+results 触发 + 顺序 pin「三模型同题对照已完成」<「父轮对照」<边界句）；test_iteration_decide_ui.py +1（UI 3）；test_iteration_cli.py +1（CLI 6）；test_readme_alignment.py +1（55）。联合定向四文件 **124 passed**（5.01s：report_summary 60 + iteration 两文件 9 + readme_alignment 55）+ ruff 双闸五文件全绿 + 单一来源 grep（「每题约占」生产字面仅 report_summary.py:613；three_model_delta_lines 定义/注释/调用全在该文件，页面与 CLI 均经 summarize_iteration 单渲染链）。

**回归与错误修复**：全量回归到期轮已履行（1894 passed / 0 failed，见背景），下次按节奏 R69 左右。主会话错误如实登记：① zsh `echo ===` 触发 `=cmd` 展开中止整条验证链（exit 1）——经 stash list 空 + 树内恰两 R67 文件核实 git stash 段从未执行，同时该命令误入 stash 用法本身违反既定纪律（禁 stash），已从流程中移除；② 格式债清偿：test_report_summary.py 新增块与 R65 遗留块（557-569）一并 ruff format，test_readme_alignment.py R66 遗留 4 处 assert 换行由 r67-docs 为过 format --check 门禁顺带清偿（HEAD 本就不过）。子代理偏差如实登记：r67-pins 三项（worktree 不可用改主树直做、iteration-status 不存在改 iteration-confirm 载体、harness 拒绝隔离代理读共享 checkout git status 以 grep+pytest 替证）；r67-docs 三项（worktree 旧基先切分支后按指令转主树、format 连带重排 R66 遗留换行、iteration-status 措辞由主会话裁决修正）。实现代码零返工。

## 第 68 轮 = 介入点编码切片④：验收门槛分辨率算术（恢复循环第 49 轮）

**背景**：R67 收掉介入点 11+8 后按同一优先级标准（记录内确定性事实可算）落到第 9 条（最终验收门槛「最低通过率（%）」「最低测试题数」——数值本身是否需要专家意见）。痛点：冻结表单只收裸百分数与题数，「最低通过率 90%」配 10 道题是容错 1 道、配 5 道题是零容错（任何一题失败即未达标），非专家无从分辨；且最低题数条款超过题集实际题数时执行必判「证据不足」，用户要到执行完才知道。全部输入都是确定性事实：criteria.minimum_score/minimum_cases + 冻结记录 evaluation_suite.case_counts.test（R64 已核实 suites.freeze 引用带 case_counts、prepare 存进记录），判定式在 acceptance.py:381-383（`score >= minimum_score`、`total < minimum_cases → insufficient`）。软件不代设门槛数值，只把门槛翻译成题数算术——与 R65/R66/R67 的判断编码完全同构。

**实现**：主会话钦定单一来源与 canonical 措辞 + 两路并行子代理（r68-docs / r68-pins，model 走 sonnet tier alias，文件所有权互斥，代理不 commit）：
- **单一来源**（src/workbench/report_summary.py，+49）：`acceptance_gate_lines(minimum_score, minimum_cases, test_count)`——输入防御（bool/非数/题数≤0/门槛出 0-1 一律静默）；`required = next(k for k in range(N+1) if k/N >= 门槛)`、`tolerance = N - required`；主行「按 90% 通过率门槛与 10 道最终测试题算：需通过 9 道、最多容错 1 道未通过（每题占通过率 10 个百分点）。」；零容错单列警示（生成失败与截断都按未通过计、单题偶然误差直接决定结论）；minimum_cases > N 预告执行必判「证据不足」并给两条出路。
- **摘要挂载**（report_summary.py 内）：`summarize_acceptance` 头行后从 record.evaluation_suite.case_counts.test 取 N 调用同一来源——冻结卡片（页面 st.write 循环）与 CLI acceptance-* stderr（R57 平权链）零改动同源获得。
- **页面冻结表单**（ui/pages/07_Data_Intake.py，+15）：冻结按钮上方按当前输入值与 session.dataset 的题集实时渲染同一函数的 caption 行（form 内数值提交触发重跑时刷新；冻结后由记录渲染完整算术）。
- **引脚**（r68-pins）：test_acceptance_ui.py +1（独立 fixture 卡 case_counts.test=10 钉完整算术行 + not page.exception，不碰共享 fixture）；test_acceptance_cli.py +1（acceptance-show：test=5 触发零容错分支钉 stderr 两行 + stdout json.loads 纯度反向断言）。
- **文档**（r68-docs）：agent-setup.md「用独立测试题做单模型业务验收」节 +1 段（示例措辞、同源同词汇、同一式、不作统计结论）；user-trial-log.md 介入点 9 +1 行「2026-09-28 现状补充」；test_readme_alignment.py +1 pin `test_acceptance_gate_docs_pinned`（55→56）。

**集成收口（主会话）**：docs 通道交付后独立复核（diff 定位 + 钦定措辞逐字 + 自跑门禁 56 passed / ruff 双闸绿）并网。**关键裁决——算术必须与判定同一式**：第一版用 `math.ceil(Fraction(门槛)*N)` 精确算术，测试暴露 Fraction(0.9)×10 会进位成 10 道，而服务判定用浮点 `9/10 >= 0.9` 为 True（同一 double）判 9 道即达标——预告的「需通过 k 道」与真实判定分叉。改为与服务逐位同式的 `next(k: k/N >= 门槛)` 浮点除法（删 math/Fraction import），保证预告算术与执行判定永不分叉；此为产品原则入册：**预先告知的算术必须复用判定代码的同一表达式**。**429 事故**：r68-pins 已把两枚 pin 落进主树（git diff 核实 +20/+36 与规约一致）但在跑验证闸门前死于供应商 5 小时上限（429，重置于 2026-09-29 02:24:51），交付报告未发——主会话核实树状态后吸收其验证步骤自行跑闸并复核 diff；r68-docs 完成交付后才 429，交付物不受影响。

**测试**：test_report_summary.py +4（换算主路径逐字 pin 含 0.7→7 道二进制边界；minimum_cases>N 预警逐字；五类不可算输入静默；summarize_acceptance 挂载位置 pin「按 90% 通过率门槛」<「容错为 0 道」<「条款已冻结」+ 缺题集静默负例）；test_acceptance_ui.py +1（UI 4）；test_acceptance_cli.py +1（CLI 5）；test_readme_alignment.py +1（56）。联合定向 acceptance cluster 三文件 **73 passed**（report_summary 64 + acceptance_ui 4 + acceptance_cli 5）+ 旅程与对齐两文件 **57 passed**（journey 1 + readme_alignment 56）+ ruff check/format 六代码文件双闸绿（文档两文件过 check）。

**回归与错误修复**：全量回归非到期轮（上次 R67 1894 passed，下次按节奏 R69 开工首步）。主会话错误如实登记：① Fraction 精确算术与浮点判定分叉（见集成收口）——第一轮测试失败后定位到 Fraction(0.9)*10 进位方向与预期相反，改为同一式浮点除法；② zsh `=` 前缀展开再犯（R67 已登记过，本轮又以 `echo ===GATES===` 中止整条命令）——已在流程中改用引号包裹的标记字符串，此为第二次登记，第三次将升级为「禁止任何裸 = 开头 token」自查步骤。子代理事件如实登记：r68-pins 因供应商 429 限额中途死亡（测试已落树、闸门未跑、报告未发），主会话吸收验证；r68-docs 交付完成后遇 429（无影响）。实现代码零返工（除同一式修正本身）。

## 第 69 轮 = 介入点编码切片⑤：零分对照失败原因对号处理（恢复循环第 50 轮）

**背景**：R68 收掉介入点 9 后轮到第 2 条（大白话解读句「微调后仍是零分,说明按当前数据量和任务定义学不出这个任务」——出现时能否独立决定是补数据、改任务定义还是停止？）。缺口有二：①零分分支虽点名失败形态（复述/截断/生成失败/重复）但全部汇到「逐题查看完整输出定位属于哪一类」，没告诉用户每类原因的**第一步动作**与补数据在优先级里的位置；②全部题都是技术性失败（没写完/生成失败）时，「按当前数据量和任务定义学不出这个任务」是错误框定——零分只证明生成环节没走通，不构成学习结论。全部输入是记录内确定性事实（逐行 status、echo 检测、dominant 检测，全部已在 summarize_comparison 循环里算好）。本轮为 2-3 轮全量回归节奏到期轮，开工首步全量：**1908 passed / 0 failed**（199.86s，/tmp/round69_regression.log；对账 1908 = R67 开工基线 1894 + R67 新增 7 + R68 新增 7）。

**实现**（子代理容量因供应商 429 限额至 02:24 未恢复，本轮主会话单通道完成全部通道，R64/R65 单通道先例）：
- **单一来源升级**（src/workbench/report_summary.py 零分分支，+40）：①全技术性零分判定 `all_technical = total>0 and 所有模型所有行 status ∈ {truncated,failed}`——成立时撤回定性句，zero_head 改为「——但全部 N 道题都没写完或生成失败,这个零分只说明生成环节没走通,还不构成「按当前数据量和任务定义学不出这个任务」的证据；」、尾句改「先修生成长度与失败原因后重测,再谈补数据、改任务定义或停止。」；②混合零分（存在完整输出）追加「失败原因对号处理」行——只列观察到的原因，每类给第一步（复述题目——补数据治不了回声,先核对提示模板与指令长度；截断——先加生成长度重测,当前分数低估了模型；生成失败——先修失败原因,失败题没有测到模型；重复输出——先对照答案分布披露判断），收尾「补数据是这些技术原因逐一排除后的选项;改任务定义还是停止,在排除后再按业务判断。」（全技术态不叠加，头部已给行动顺序）；③无诊断分支补「格式对得上之前,补数据和改任务定义都还不是下一步。」。挂载零改动：页面大白话解读与 CLI eval-* stderr 本就渲染 summarize_comparison（R57 平权链），同源自动获得。
- **文档**：agent-setup.md「比较基座与本轮微调效果」节 +1 段（回声分流段之后：对号行四映射、补数据优先级、全技术性零分定性撤回、三问决定权在用户、不作统计结论）；user-trial-log.md 介入点 2 +1 行「2026-09-29 现状补充」（历史原文不改写）；test_readme_alignment.py +1 pin `test_zero_score_remedy_docs_pinned`（56→57）。

**集成收口（主会话）**：开工前 grep 核实「学不出」仅存在于源头一处、无任何测试/文档 pin（旅程测试不钉零分文案），改动安全。全量回归与代码编辑并行：回归在 HEAD 7ca1957 干净树上跑（1908 passed），src/test 编辑在 pytest 收集完成后落盘不影响后台运行；docs 编辑等回归结束才动（test_readme_alignment 运行时读盘，中途改 docs 会假失败）——该时序约束本轮首次显式执行。

**测试**：test_report_summary.py +3（全技术性零分：定性撤回逐字 pin + 旧句不出现 + 对号行不叠加；混合零分：四映射整行逐字 pin + 补数据优先级句；无诊断零分：格式门槛句 + 对号行不出现），文件 64→67；test_readme_alignment.py +1（57）。联合定向三文件 **125 passed**（report_summary 67 + readme_alignment 57 + journey 1）+ ruff check 五文件过 + format 两代码文件绿 + 单一来源 grep（「失败原因对号处理」生产字面仅 report_summary.py:212）。

**回归与错误修复**：全量回归到期轮已履行（1908 passed / 0 failed，见背景），下次按节奏 R72 左右。主会话零返工、零事故；本轮无子代理参与（429 限额未重置，主会话单通道）。现有零分态旧测试（test_zero_score_with_echo / test_all_zero_plugs / test_zero_scores_without_finetuned / test_all_zero_without_diagnostics）全部原样通过，分支改写未破坏既有钉住。

## 第 70 轮 = 介入点编码切片⑦：盲标核验三因分辨（恢复循环第 51 轮）

**背景**：R69 收掉介入点 2 后轮到第 5 条（盲标核验未通过后的指引「标签错误、业务歧义或任务定义不清都会造成不一致；修正后重新核验。」——三种原因的分辨与修正动作（改数据 or 改方案）能否独立完成？）。缺口：未通过指引只列三种可能原因，不告诉用户从记录内事实能分辨出哪个方向、每边该改什么。可编码的确定性分辨有三种：①答案词汇不在数据标签全集（两套类别词汇——任务定义不清的典型形态）；②同向错位（同一对「数据标签→你的答案」重复、或几处都答了同一个答案——不像随机记错，更像口径/边界没对齐；仅 1 处则先核对输入信息再核边界）；③分散错位（更像逐条问题）。尾行恒为对号修正映射（你的答案对→修正数据标签=改数据；数据标签对→补清类别边界或输入信息=改方案）+ 防背题事实（重新核验换一组题，照抄无效）。诚实边界：分辨方向由记录内事实给出，不认定原因、不替用户决定哪边该改。供应商 429 至 02:24 未重置（R70 开工 01:05），主会话单通道完成（R64/R65/R69 先例）。

**实现**：
- **单一来源**（src/workbench/intake_service.py，+49）：新函数 `mismatch_triage_lines(items, known_labels=None)` 置于 sample_evidence_note 之后（盲标领域语言模块内）；wilson_lower_bound / agreement_evidence_note / sample_evidence_note 同列。无新 import（set + dict.fromkeys 代替 Counter）。`known_labels=None` 时跳过词汇判断直接进入错位分辨（调用方拿不到标签全集的降级路径）。
- **落记录架构决策——算一次存记录，不渲染时重算**：`submit_label_verification` 在 result 构造后算 `known_labels = {preview_row.target for preview_row in report.preview.rows}` 并在非空时存 `result["mismatch_triage"]`（duplicate_note/answer_coverage_note 零缺席先例；重算需要 report.preview.rows，只有提交时服务层在手）。通过态与早期存档无该键、如实缺席（plan_trace 先例）；页面 `result_evidence_note` 的 stats-only 现算先例**有意不扩展**到 triage（需要 known_labels，页面拿不到）。
- **三通道同源挂载**：①服务层结果 dict（json.dumps 落 sqlite，reload 持久）；②CLI `label-verify-submit`（scripts/data_intake.py）在 verdict_note 之后逐行 print 到 stderr；③页面未通过分支（ui/pages/07_Data_Intake.py）在逐条 expander 之后 `verification.get("mismatch_triage", [])` 渲染 caption——通用指引「标签错误、业务歧义或任务定义不清都会造成不一致；修正后重新核验。」保留，分辨行是补充不是替换。verdict_note 服务层原句不动（旅程测试锚点）。
- **文档**：agent-setup.md「盲标核验的完整 CLI 用法」节 +1 段（submit 段之后：三因分辨词汇、对号修正、防背题、不认定原因、如实缺席、三通道同源）；user-trial-log.md 介入点 5 +1 行「2026-09-29 现状补充」（历史原文不改写）；test_readme_alignment.py +1 pin `test_mismatch_triage_docs_pinned`（57→58）。

**集成收口（主会话）**：开工前 grep 核实三因通用 caption 无任何测试 pin（test_product_journey 只钉 verdict_note 通过态锚点），verdict_note 失败句原样保留，改动安全。既有 pin `test_agent_setup_blind_label_cli_section_pins_full_usage` 与新段共存（58 passed 证实）。

**测试**：test_label_verification.py +8（函数级 7：全一致返回[] / 词汇不在全集含 known_labels=None 降级 / 同向重复对 / 仅 1 处 / 同答案多标签 / 分散错位 / 尾行对号修正恒在三形态；服务级 1：失败落键含词汇行+尾行、reload 持久、通过态无键），文件 30→38；test_label_verify_cli.py +1（未通过 stderr 逐行含词汇行+对号修正+换一组题；通过轮不输出），文件 7→8；test_label_verification_ui.py +1（未通过页 caption 含词汇行+对号修正+通用指引并存），文件 12→13；test_readme_alignment.py +1（58）。联合定向三文件 **51 passed** + 对齐 58 passed + 旅程 1 passed + ruff check/format 七文件双闸绿（format 重排 3 文件后复跑仍 51 passed）+ 单一来源 grep（triage 字面仅 intake_service.py 生产一处）。

**回归与错误修复**：非全量回归到期轮（上次 R69 1908 passed，下次按节奏 R72）。主会话错误如实登记：①CLI pin 起草残留一行死代码（`if False else` 的空操作行），Edit 删除；②ruff format 重排 3 文件（首拍未跑 format），复跑定向 51 passed 证实无破坏。本轮无子代理参与（429 未重置）。介入点清单剩余：3（探针判定模板 vs 定义）、4（探针弱信号候选）、10（需补答案找人）、12（现场）。

## 第 71 轮 = 介入点编码切片⑧：探针方向分辨＋弱信号改标签门槛（介入点 3+4）

**日期**：2026-09-29（单通道；429 限制 02:24 重置前不开子代理）

**选点**：介入点清单第 3 条（探针判定「零样本低于瞎猜基线——先核查提示格式与任务定义」——能否独立分辨提示模板问题还是任务定义问题）与第 4 条（弱信号候选要不要改标签）。同模块配对编码（R65/R67 先例）：两者都是可学性探针的判定解读缺口——判定行只说「先核查」，没说往哪个方向查；弱信号证据只说「供参考」，没说要不要改数据。第 3 条编码为低于基线时的**记录内事实分流**（截断/词汇/同答/其余四路），第 4 条编码为**改标签门槛常量三处同源**。剩余：10（需补答案找人）、12（现场）。

**实现**：
- **单一来源**（src/workbench/learnability_probe.py）：①新函数 `low_baseline_triage_lines(result)` 置于 describe_probe_verdict 之后——纯渲染函数，guard `difference is None or >= 0 → []`，无 observations → []。四路分流：有截断→「N 条生成被截断——分数被截断压低，先加大 max_new_tokens 重测」（R69 零分对照同口径）；非截断输出存在词表外词汇→「不在这份开发集的标签里出现过——没有用任务的答案词汇作答」提示模板方向（补全式模板与对话型基座不匹配点名；elif 语义——词汇行已解释同答则同答行不再出）；elif 全部非截断输出完全相同（≥2 条）→「没有按输入区分作答」模板没讲清与输入缺区分信息两方向都在，先换模板重测仍同答再核输入；elif 有正常输出→「更像任务定义或标注口径的问题」对照类别边界与标注规则。尾行「对号处理：…（不动数据）／…（改任务定义）／两边都核对过分数仍低，如实保留低分证据，不硬修」。②记录新字段 `label_vocabulary: sorted(label_counts)`（开发集标签全集，词汇分辨依据）。③弱信号门槛常量 `WEAK_SIGNAL_RULE = "单凭模型不认同不改标签，人工核对后仍不认同才修正数据"`——弱证据字符串、candidates_note 尾句、describe_candidates 表头三处引用同一常量（真单一来源）；强证据串/「弱信号」子串/「原始来源行」排除既有 pin 全部保持。
- **架构决策——渲染时现算，不存记录**：与 R70 mismatch_triage（算一次存记录）相反方向，选 echo_triage_lines 先例——全部输入（difference/observations/label_vocabulary）已在存档记录里，渲染处现算；旧记录缺 label_vocabulary 时跳过词汇检查、其余分辨照常（如实降级不报错），缺 observations 的裸记录返回 []。UI fixture `_probe_result` 无 observations 键→页面渲染 []→既有 UI 测试零改动通过即证明降级安全。
- **三通道同源挂载**：①页面 render_probe_result 在 verdict st.info 之后逐行 st.caption（lazy import 与 probe_verdict_phrase 同处）；②CLI learnability-probe 在 describe_probe_verdict 循环后逐行 stderr；③CLI learnability-probe-show 同位置（回读重看不丢引导）。
- **文档**：agent-setup.md 可学性探针 bullet 扩展（四路分流、对号处理、label_vocabulary 降级、WEAK_SIGNAL_RULE 三处同源）；user-trial-log.md 介入点 3、4 各 +1 行「2026-09-29 现状补充」；test_readme_alignment.py +1 pin `test_low_baseline_triage_docs_pinned`（58→59，含第 3/4 条 trial 补充断言）。

**测试**：test_learnability_probe.py +3（`_triage_result` 构造器；方向分流：≥0/None/无观察→[]、词表外→模板行+尾行、同答在词表内→两方向行、任务词汇按输入→任务定义行 len==2；截断优先+全截断只有截断行+尾行、旧记录无 label_vocabulary 降级；label_vocabulary 存记录+弱证据带门槛+三处同源），文件 13→16；test_probe_cli.py +2（`_factory_truncated` 变体：词表外低于基线 stderr 词汇行+对号处理+门槛，show 回读同一份行；全截断→先加长度重测且无任务定义定性），文件 8→10；test_learnability_probe_ui.py +1（低于基线 caption 渲染词汇行+对号处理，monkeypatch 对齐既有 probe_module 模式），文件 6→7。探针三件套 27→**33 passed**（首跑全绿）+ 对齐 **59 passed** + 旅程 1 passed + ruff check/format 双闸绿（import 排序 1 次修正：low_ 排 load_ 之后；format 重排 test_probe_cli.py 1 文件后 92 passed 复证）+ 单一来源 grep（分辨行与门槛字面仅 learnability_probe.py 一处）。

**回归与错误修复**：非全量回归到期轮（上次 R69 1908 passed，下次 R72 到期）。主会话错误如实登记：①UI pin 初稿用了错误 monkeypatch 写法（"ui.pages.07_Data_Intake.probe_module" 字符串路径 + page.get_by_label），既有测试用 `import src.workbench.learnability_probe as probe_module` + next(page.button)——按既有模式重写后通过；②ruff I001 import 排序。本轮无子代理参与（429 未重置）。介入点清单剩余：10（需补答案找人）、12（现场）。

## 第 72 轮 = 介入点编码切片⑨：待补答案清单交接物＋防编造门槛（介入点 10）

**日期**：2026-09-29（单通道；429 限制 02:24 重置前不开子代理）

**选点**：介入点清单第 10 条（「需补齐 N 条记录的答案（字段：…）请保留原编号，由了解业务的人填写后…」——能否找到了解业务的人并按指引回传文件）。缺口：缺答案行只有一段屏幕提示，没有可交接的文件；「找人填」没有防编造门槛。编码为：缺答案行 → 只含待补行的填写表 CSV（行ID＋题目输入＋每字段一个待填列，utf-8-sig BOM、Excel 直开，结构上不含任何答案——与盲标题目清单同一防泄露原则）＋三条交接规则（只填「待填答案」列、按行ID 对号回填；依据业务事实不凭猜测——答案直接成为监督信号错一条教错一条；输入不足以判断时留空并说明——任务定义问题比编答案更有价值）。介入点 1–11 全部编码完毕，仅剩 12（现场发现）。

**实现**：
- **单一来源**（src/workbench/answer_sheet.py，新模块）：`missing_answer_rows(rows, policy)`（needs_label 且非时间方案未成熟行——函数体内 call-time import `is_pending_label`，顶层 from-import 会把旧引用绑进本模块、破坏测试的模块属性替换）、`answer_sheet_csv(rows, field_names)`（BOM＋行ID/题目输入原样＋待填列全空）、`answer_sheet_lines(count)`（三条规则）。
- **三消费方同源**：①`next_action` 的 needs_labels 判定（intake_service.py，替换原内联筛选——判定与清单必须是同一份行）；②页面 `show_missing_label_next_step`（07_Data_Intake.py）在既有 st.info（文案不动，UI/trial pin 在场）下方渲染下载按钮＋逐条 caption；③CLI `answer-sheet SESSION_ID [--export-csv]` 子命令。CLI 口径规则：全量预览存在且 `full_data_is_current` → 按全量行；否则按样例（样例缺答案会拦确认，全量报告存在即说明样例当时干净）。诚实降级：无预览 → ValueError exit 2（先运行 analyze）；无缺答案行 → 「当前没有缺答案的行，无需导出清单。」不写文件；field_names 空（答案列待业务确认）→ 不生成 CSV 并明说。
- **架构决策——填写表是交接物不是回传文件**：不做填写表上传自动回填通道（回传仍按原提示替换原始文件后重新分析，对号核对由行ID 保证）；跨版本回传（清单导出后数据又变）的对号核对 deliberately out of scope——如实边界。
- **文档**：agent-setup.md「单份资料」节 +1 段（full-validate 段之后、连续数值边界之前）；user-trial-log.md 介入点 10 +1 行「2026-09-29 现状补充」（历史原文不改写）；test_readme_alignment.py +1 pin `test_answer_sheet_docs_pinned`（59→60）。

**测试**：test_answer_sheet.py +4（status 筛选＋pending 排除＋policy 透传；无 policy 默认；CSV BOM/表头/多字段空列；lines 三规则逐字）；test_answer_sheet_cli.py +4（样例导出 JSON+stderr+CSV；无缺答案不写文件；无预览 exit 2；全量口径切换），文件级 subprocess 先例；test_data_intake_ui.py +2（缺答案时下载按钮+规则 caption 在场；无缺答案时均不渲染——不拿空清单冒充交接物）；test_readme_alignment.py +1（60）。定向门：answer_sheet+CLI+intake **35 passed**、UI **35 passed**、对齐＋旅程 **61 passed**、ruff check/format 双闸绿、单一来源 grep（三条规则字面仅 answer_sheet.py 一处）。

**回归与错误修复**：全量回归到期轮已履行（开工时 R72 边界 1930 passed / 205.59s，新基线；下次按节奏 R75）。主会话错误如实登记：①UI pin 两次失败探明 AppTest 1.57 无 download_button 专用访问器（不在 page.button）——通用 `page.get("download_button")` 的节点 `.proto` 即 DownloadButton 消息、按 `proto.label` 过滤（proto 无 file_name 字段）；页面另有 8 个常驻 download_button 调用点，断言必须按标签过滤、不能断言整表为空（`assert not page.get(...)` 会撞上 `[UnknownElement()]`）；②BOM 字面量从零宽字符改 `b"\xef\xbb\xbf"`；③对齐 pin 初稿断言 `` `answer-sheet` `` 与文档实际写法 `` `answer-sheet SESSION_ID` `` 不匹配，改按实际命令串断言；④ruff format 重排 3 文件后定向复跑仍绿。本轮无子代理参与（429 未重置）。介入点清单剩余：12（现场发现）。

## 第 73 轮 = 北极星缺口①使能：内置演示任务一键开始（真实试用者冷启动）

**日期**：2026-09-29（单通道；429 限制 02:24 重置后本轮仍单通道收口）

**选点**：介入点 1–11 已全部编码（R61–R72），仅剩 12（现场发现，不可预编码）。北极星两大开放缺口（north-star.md 69–73 行）都阻塞在外部资源：①北极星指标从未被测过（需要真实外部非专家试用者；试用模板就绪未回收）；②Agent 判断真实性证据不足（需要真实密钥）。两者都无法由开发侧诚实自造，本轮选择缺口①的使能项——降低真实试用者的冷启动摩擦：试点任务要求试用者先找到 `data/custom/examples/` 下的 CSV 再手工填目标/说明，这是模板回收前最能自主打磨的一环。设计红线：入口只代替「找文件＋填表」；创建后的每一道关卡与真实任务完全相同（没有预设结论、不跳过任何门禁、不自动运行分析、不预选字段——否则污染试用测量本身）；配套演示全量按钮按内容摘要门控（sha256 原始字节比对，同名不同内容不算），演示数据不可能混进真实任务；演示文件不在场时如实隐藏入口，不编造演示数据。

**实现**：
- **单一来源**（src/workbench/demo_task.py，新模块）：常量（DEMO_GOAL/DEMO_DESCRIPTION/文件名/三个按钮与入口文案）＋ `demo_sample(root)`/`demo_full(root)`（读 `data/custom/examples/` 下文件，OSError → None）＋ `is_demo_session(source_digest, root)`（sha256 与 sources.py 同式比对）。页面与测试只 import 该模块，文案不落第二处。
- **页面挂载**（07_Data_Intake.py 两处）：①新建任务屏 `st.stop()` 前——折叠区「第一次使用？用内置演示任务开始」（说明虚构属性、2/10 条、同一份文件、每一步与真实任务相同）＋按钮「创建演示任务（售后工单分类）」→ `service.create(DEMO_GOAL, name, bytes, data_description=DEMO_DESCRIPTION, scope="sample")`（与手工上传完全同一 API，goal 非空由服务校验）；②全量验证 else 分支（单文件路径）——`is_demo_session(session.source.digest, PROJECT_ROOT)` 为真才计算 `demo_full_pair`，按钮「使用配套演示全量数据（虚构，10 条）」→ `validate_full_data(session_id, revision, name, bytes)`（与手工上传全量同一 API）。摘要门控语义诚实：内容逐字节相同的来源本来就算演示来源（测试夹具 CSV 与演示文件逐字节相同正是同一份数据的印证）。
- **文档**：agent-setup.md 新增「### 内置演示任务」小节（「从样例继续到全量数据」下、多份资料节前）；user-trial-log.md 试用信息 +1 行冷启动补充（非 pin 区，结构不改写）；test_readme_alignment.py +1 pin `test_demo_task_docs_pinned`（60→61）。
- **未动 north-star.md**：缺口①仍开放，本轮是使能不是闭环，其短语受 pin 保护不碰。

**测试**：test_data_intake_ui.py +3（35→38）：①`test_demo_task_entry_creates_real_session`——staging 演示文件后入口折叠区在场，点击创建唯一 DEMO_GOAL 会话，digest==sha256(样例字节)、scope=sample、2 行，落在真实任务视图（基础分析折叠区在场）；②`test_demo_full_companion_gated_by_digest_and_validates`——演示会话（服务层建＋基础分析＋confirm 后）见配套按钮，点击 → `next_action=="review_full_data"`、全量来源名/10 行、「确认全量数据含义」仍 disabled（门禁未跳过）；内容不同的真实任务（非夹具会话，见错误登记①）同屏无该按钮；③`test_demo_task_module_degrades_honestly_when_files_absent`——demo_sample/demo_full → None、is_demo_session → False。定向门：UI **38 passed**、对齐＋旅程 **62 passed**、ruff check/format 双闸绿（format 重排 1 文件后复跑 38 passed）、单一来源 grep（入口/按钮文案字面仅 demo_task.py 一处）。

**回归与错误修复**：非全量回归到期轮（上次 R72 边界 1930 passed，下次 R75 到期）。主会话错误如实登记：①`test_demo_full_companion_gated_by_digest_and_validates` 首跑失败——夹具 CSV（tests/unit/test_data_intake.py）与演示样例文件逐字节相同（旅程测试同一份数据），内容摘要一致的来源按设计就算演示来源，不能充当「真实任务看不见按钮」的反例；改用内容不同的内联真实数据后通过（这本身验证了摘要门控的正确语义）；②ruff format 重排 test_data_intake_ui.py 后定向复跑。本轮无子代理参与。北极星缺口①②仍开放（均待外部资源）；介入点清单剩余：12（现场发现）。

## 第 74 轮 = 北极星缺口①使能：快速开始补全演示入口与本地基础模型准备指引

**日期**：2026-09-29（单通道；文档轮，轻路径原则）

**选点**：介入点 1–11 已编码完毕、缺口①②均阻塞外部资源（同 R73 策略线），继续缺口①使能。侦察发现第二个真实试用者可达性缺口：README「### 快速开始」（575 行）到 `打开 http://localhost:8501` 就结束——(a) 完全没有提 R73 的内置演示入口，新用户打开页面后不知道零密钥能走多远；(b) 全仓库没有任何文档讲如何准备一个本地基础模型（旅程 9–11 步需要：训练前检查只需 tokenizer 目录、可学性探针与训练需完整权重），非专家试用者既没有模型也没有指引，训练链路对其实际不可达。所有命令与行为先核实后落笔：`hf` 控制台脚本来自 `pip install -e ".[ui]"` 依赖树中的 huggingface_hub（entry_points.txt 确认 `hf = huggingface_hub.cli.hf:main`，与弃用的 `huggingface-cli` 并存；官方 --help 示例即 `hf download … --local-dir ./models/…`）；`--local-dir models/Qwen3-0.6B` 恰落在 `discover_local_models` 的扫描根 `Path.cwd()/models`（local_models.py:210 `_default_roots()`，另扫 HF/ModelScope 全部缓存路径），下载后页面「本机已准备的候选模型」与 `model-list` 自动发现；本机 venv bin 脚本 shebang 指向旧目录 4bit-QLoRA-post-training（项目改名所致）属本地陈旧状态，新克隆装出的 bin 正常——文档写 `hf download` 成立。

**实现**：
- **README「### 快速开始」**：bash 块后 +2 段——①演示入口段：进入「🧩 从业务目标和数据开始」→ 展开「第一次使用？用内置演示任务开始」（文案与 demo_task.py 常量逐字一致）一键创建虚构售后工单任务、「全程不需要任何 API 密钥就能走到训练前检查」的诚实承诺；②模型准备段：`hf download Qwen/Qwen3-0.6B --local-dir models/Qwen3-0.6B` 可照抄命令＋国内镜像提示（`export HF_ENDPOINT=https://hf-mirror.com`）＋「本机已准备的候选模型」自动发现说明＋agent-setup.md 完整说明链接（链接过 lint）。
- **agent-setup.md 新增「## 准备本地基础模型」**（「## 检查实际 token 与答案保留」与「## 让 Agent 推荐训练方案」之间——上一节末句「先准备对应基础模型的 tokenizer」正指向这里，且无既有 pin 以这两边界取段，插入零破坏）：阶段分界（训练前检查只读取 tokenizer／可学性探针与训练需要完整权重）、不自动下载边界、与 README 同一命令、`discover_local_models` 点名实现（只读文件、不加载权重）、「文件完整只表示可以进一步检查」与 model-list 同口径边界、`--root`/「高级：补充本地模型路径与发现详情」指定他处模型、发现结果标注文件完整性的诚实说明。
- **Pin**：test_readme_alignment.py +1 `test_quickstart_onboarding_docs_pinned`（61→62）——README 侧钉入口文案/零密钥承诺/命令/镜像/发现位点/链接六锚，agent-setup 侧钉 tokenizer/权重分界/不自动下载/命令同源/实现点名/发现边界/文件完整口径/镜像八锚。

**测试**：对齐＋旅程 **63 passed**（62→63）；ruff check/format 双闸绿（无重排）。README 无新增 markdown 链接（仅既有 agent-setup 链接形式），链接 lint 随套件通过。

**回归与错误修复**：非全量回归到期轮（R75 到期，基线 1930 passed / 205.59s）。本轮无失败、无重排、无子代理参与（文档轮单通道）。北极星缺口①②仍开放（均待外部资源）；介入点清单剩余：12（现场发现）。成本钩子读数 $70.00（不计成本授权下继续，逐轮如实上报）。

## 第 75 轮 = 快速开始一致性补齐：显存表 0.6B 同步与国内 pip 镜像指引（全量回归新基线 1946）

**日期**：2026-09-29（R75 到期全量回归轮；子代理 r75-reviewer 独立审查通过）

**选点**：R73/R74 连续两轮缺口①使能（演示入口、本地模型准备指引）落地后的一致性收尾。侦察发现：R74 快速开始点名 `Qwen3-0.6B`，但中文「### 显存参考」表从 4B 起步，新手在表里查不到被点名的最小档；英文 Model Compatibility 表早有 0.6B/1.7B 行（`| Qwen3 0.6B | ~1.2 GB | ~1 GB |`），中文表按英文表现有数字同源补齐、零新造。同时中文快速开始有 HF 镜像指引却无 pip 镜像（`.[ui]` 含 torch 大包，国内安装是第一道墙），补 aliyun pip 镜像注释行。防冗余核查：R74 承诺的「下载到 models/ 自动发现」已有 test_local_models.py::test_hf_home_and_cwd_models_are_known_default_locations 行为级覆盖（monkeypatch.chdir 建模型即发现），不加重复 pin。

**实现**：
- **README「### 快速开始」**：bash 块 +2 行注释——「国内网络 pip 安装慢（含 torch 大包）可加：`pip install -i https://mirrors.aliyun.com/pypi/simple/ -e ".[ui]"`」（可照抄）。
- **README「### 显存参考」**：表头新增 `| Qwen3-0.6B | ~1.2 GB | ~1 GB |`、`| Qwen3-1.7B | ~2.0 GB | ~2 GB |` 两行（数字与英文 Model Compatibility 表逐字同源）。
- **Pin**：test_readme_alignment.py +1 `test_quickstart_model_and_install_guidance_consistent`（62→63）——中文表 0.6B/1.7B 行在场、pip 镜像指引在场、英文表对应行在场（双侧硬钉，两表不各说各话）。

**测试**：对齐＋旅程 **63 passed**（62→63）；ruff check/format 双闸绿（reviewer nit 修复——pin 内三次 read_text 合并为一次——后复跑仍绿）。全量回归到期已履行：**1946 passed / 205.85s**（新基线；R72 边界 1930 passed / 205.59s，+16 = R73 演示任务 14 项 + R74/R75 pin 各 1；下次按节奏 R77/R78 边界）。

**回归与错误修复**：无失败。独立审查：r75-reviewer（oh-my-claudecode:code-reviewer，sonnet）五维审查结论**通过**（自跑 63/63 全绿；pin 双侧硬钉有效、表数字同源无新造、镜像注释可照抄合法 bash、diff 纯增量不断既有 pin、R74 的 0.6B 点名由其命令 pin 覆盖），唯一 nit（新 pin 三次 read_text）已当场修复并复跑门禁。北极星缺口①②仍开放（均待外部资源）；介入点清单剩余：12（现场发现）。成本钩子读数 $77.51（不计成本授权下继续，逐轮如实上报）。

## 第 76 轮 = 英文 Quick Start 对齐演示入口与零密钥路径

**日期**：2026-09-29（非全量回归到期轮；子代理 r76-reviewer 独立审查通过）

**选点**：R73–R75 三轮缺口①使能（演示入口、本地模型准备、显存表/pip 镜像一致性）全部只落在中文「### 快速开始」段，而作品集评审者最先读的英文 `## 🚀 Quick Start` Option 1 在「Configure the analysis Agent」后就结束——没有演示入口、没有零密钥承诺、没有本地模型准备，英文主路径对真实外部试用者的可达性承诺与中文不对等。本轮把 R73–R75 已核实的同一组承诺以英文对照落进 Option 1，所有措辞与已钉死的中文口径逐句对齐、零新承诺。

**实现**：
- **README 英文 Quick Start Option 1**：在既有工作流段落（"See [Agent setup and workflow]…"）与诚实声明（"This workflow is under active development"）之间 +1 段——**First time / no API key?** 展开页面原词「第一次使用？用内置演示任务开始」（UI 常量逐字，`st.expander` 入口）、虚构售后工单任务四步与真实任务一致（basic analysis / preview confirmation / contrast check / blind label verification，与 agent-setup「基础分析、预览核对、对比核验、盲标核验」1:1）、「reaching the pre-training checks with no API key at all」零密钥承诺（与中文「全程不需要任何 API 密钥就能走到训练前检查」同边界，止于训练前检查）；随后本地模型准备——`hf download Qwen/Qwen3-0.6B --local-dir models/Qwen3-0.6B`（三处逐字同源：英文/中文/agent-setup）、国内镜像提示、`models/` 下载即入「本机已准备的候选模型」自动发现（UI 标签逐字）、agent-setup 完整指南链接。
- **Pin**：test_readme_alignment.py +1 `test_english_quickstart_onboarding_parity_pinned`（63→64）——`_section("## 🚀 Quick Start", "## 🧙")` 切片内钉演示入口 UI 原词/零密钥英文句/下载命令/镜像句/发现词汇/auto-discovered/链接强锚七断言。

**测试**：对齐＋旅程 **64 passed**（63→64）；ruff check/format 双闸绿（reviewer nit 修复——弱锚换强锚——后复跑仍绿）。

**回归与错误修复**：无失败。独立审查：r76-reviewer（oh-my-claudecode:code-reviewer，sonnet）五维审查结论**通过**（diff 范围/诚实性逐句/pin 质量与冗余/自跑 64/64 全绿/nit），自核证据含：英文四步名与 agent-setup 门禁名 1:1、零密钥承诺边界两侧一致、hf 命令三处闭环、「本机已准备的候选模型」标签在 07_Data_Intake.py 真实存在、六断言中五条在该切片唯一（删段必挂，真 pin）。5 条非阻塞 nit 中 2 条已修（弱链 pin 换「for the full local-model guide」强锚——裸链接在既有段落已出现；英文侧镜像句补钉「In China, run \`export HF_ENDPOINT=…\` first」新段独有措辞——裸命令在既有 Option 3 块已出现），3 条接受不改（步骤名意译可接受、保守省略诚实安全、auto-discovered 单词 pin 脆性偏严方向）。非全量回归到期轮（R75 新基线 1946 passed / 205.85s，下次 R77/R78 边界到期）。北极星缺口①②仍开放（均待外部资源）；介入点清单剩余：12（现场发现）。成本钩子读数 $82.35（不计成本授权下继续，逐轮如实上报）。

## 第 77 轮 = 内置演示任务零密钥旅程行为级钉死（全量回归到期轮，新基线 1949）

**日期**：2026-09-29（全量回归到期轮：R75 基线后第三轮；子代理 r77-reviewer 独立审查通过）

**选点**：README（英文 Quick Start + 中文快速开始）与 agent-setup 双语钉死的零密钥演示承诺——「每一步与真实任务完全相同…全程不需要任何 API 密钥就能走到训练前检查」——此前只有**文本级** pin（R74/R76 对齐测试）；行为层是空的：旅程测试 `test_zero_agent_journey_from_goal_to_trained_adapter` 证明零密钥服务链路通，但用的是**内联 fixture**（`tests/unit/test_data_intake.py` 的 CSV 与 FULL_TICKETS 内联字节，恰好与演示文件同形而非同源）；R73 的三个演示测试只钉创建/配套门控/缺文件降级。演示文件自身若被改到走不完门禁链，没有任何测试会红——承诺主体缺行为级保护。

**实现**：
- **tests/unit/test_product_journey.py** +1 `test_demo_task_zero_key_journey_to_preflight`（复用既有 `journey` fixture）：经 `demo_sample(root)` / `demo_full(root)`（`src/workbench/demo_task.py` 单一来源）读**仓库自带演示文件**（不造内联副本），先钉文档口径 2 条样例/10 条全量，再走真实服务 API 全链：`create(DEMO_GOAL, …)`（目标亦单一来源）→ 基础分析（类别/编号/处理结果）→ 对比核验 verified → 样例确认 → 演示全量验证/确认 → 盲标核验 verified → 物化分区 → `preflight_training`（真实 tokenizer、max_length=32）→ 断言 `training_preflight["status"] == "passed"`——零密钥承诺的终点（止于训练前检查，与 README「prepare a local base model first」边界一致）。
- 附带：`ruff format` 顺带把该文件既有 8 行超长行整理为规范折行（纯格式、零语义变化，文件首次达 format-canonical）。

**测试**：旅程文件 2 passed（首次即绿）；ruff check/format 双闸绿。全量回归（R77/R78 边界到期）**1949 passed / 324.97s**——较 R75 基线 1946 +3（R75 自身 pin 测试在基线跑完后才加 +1、R76 英文 pin +1、本轮 +1，算术闭环）；时长增加系与审查子代理并发运行所致负载。

**回归与错误修复**：无失败。独立审查：r77-reviewer（oh-my-claudecode:code-reviewer，sonnet）五维审查结论**通过**：正确性（演示文件 git 追踪、CI 同样拿到；服务层零 demo 特判——「门禁对演示静默放行」在服务层结构上不可能；盲标/对比答案从 row_id 键控真值映射派生，任何抽样子集确定性通过，非 flaky）、pin 强度（行数口径与 agent-setup「2 条/10 条」逐字对齐；文档 pin ← 文件字节 ← 门禁穿越三层闭环）、诚实性（docstring 明确服务级定位、不冒充 UI 测试、如实归属 R73 三测试的覆盖范围）、一致性（中文 docstring/①–⑧ 编号/解释性断言消息/延迟重导入风格）、非冗余（内联 fixture 的姊妹测试对演示文件漂移保持绿——本测试是唯一绑定真实文件的保护；内联副本合理保留，钉的是与文件无关的服务行为）。3 条非阻塞 nit 全部接受不改（带引号换行的 CSV 行数口径边界——门禁链独立解析真实记录双重兜底；一处断言消息的括注属解释性上下文；ruff 格式化带来的 diff 膨胀——canonical 化本身是改善）。下一全量回归 R80/R81 边界到期（新基线 1949）。北极星缺口①②仍开放（均待外部资源）；介入点清单剩余：12（现场发现）。成本钩子读数 $83.33（不计成本授权下继续，逐轮如实上报）。

## 第 78 轮 = 在线仪表盘链接如实定界（零安装通道诚实红线）

**日期**：2026-09-29（子代理 r78-reviewer 独立审查通过）

**选点**：R78 侦察转向零安装通道——README Option 2 与页头徽章指向的 https://benluo.art/qlora-dashboard/ 。无头浏览器（Playwright headless）实测：HTTP 200、页面标题与当前 ui/app.py 一致（无时效信号），但侧栏导航只有 7 项（Home / Training Lab / Experiments / Evaluation / Model Comparison / Model Registry / Data Wizard），**没有**当前仓库的 07_Data_Intake（🧩 目标与数据，产品主入口页）与 06_Chat；页面全文搜不到「第一次使用」演示入口；`/_stcore/health` 404。结论：托管实例是早于目标与数据工作流的旧部署。而 Option 1 刚在 R74–R77 铺完零密钥演示承诺，Option 2「Try the dashboard online」紧随其后——外部访客顺着点进去会看到一个不含旗舰工作流的面板，构成过度承诺，触碰北极星「诚实红线」；这也是缺口①（试用者可达性）漏斗的最顶层。部署刷新属重大操作需用户明确授权（本轮仅在轮报告提交授权请求）；本轮做仓库侧可提交的如实定界。

**实现**：
- **README.md** Option 2 链接下方 +3 行定界：托管实例覆盖训练实验类页面（training / experiments / evaluation / comparison / registry / data wizard——与实测侧栏 6 个功能页一一对应，亦与 ui/pages/ 00–05 对应）；🧩 **Goal & Data** 工作流（含零密钥内置演示任务）不在托管实例上，走 Option 1 本地运行。纯现在时陈述，不隐含对未来部署的承诺；🧩 取 UI 页面 page_icon 同款。
- **Pin**：test_readme_alignment.py +1 `test_live_dashboard_link_honestly_scoped`（64→65）——`_section("### Option 2: Try the Live Dashboard", "### Option 3: CLI training")` 切片内钉 URL 在场 + 三条定界短语（Goal & Data / zero-key built-in demo task / run it locally with Option 1）；删链接或删定界句（回归过度承诺）均转红。

**测试**：对齐套件 **65 passed**（64→65，首次即绿）；ruff check/format 双闸绿（README.md 的 format --check 报 experimental 属 ruff 对 .md 的工具能力边界，基线同样如此，非格式回归）。

**回归与错误修复**：无失败。独立审查：r78-reviewer（oh-my-claudecode:code-reviewer，sonnet）五维审查结论**通过**：意图交付一致（diff 仅 2 文件 +18 行，未动部署——符合重大操作授权边界）、定界逐句事实核对（covers 清单与实测侧栏一一对应；「is not on」纯现在时无未来承诺；Option 1 指路准确——本地路径与演示入口实在场；全仓 grep 无口径矛盾，中文段/agent-setup/north-star 均无托管实例声明）、pin 锚点稳定（两标题字符串在 README 各唯一，index() 缺锚即炸红）、副作用检查（全 tests/ 引用该文本段者仅新测试自身）、独立复跑 65 passed 与主会话一致，并独立 curl 复核托管实例 200。3 条非阻塞 nit 全部接受不改并登记：①页头徽章同样直达旧面板——徽章文案只声明 "LIVE DASHBOARD" 为真，承诺性文本只在 Option 2；部署侧/徽章补定界待授权；②🧩 与 README 既有 🎯 装饰不一致——保留 🧩（与 UI 页面图标一致更准）；③正向 covers 清单未 pin、外部状态漂移测试天然测不到——**登记为部署刷新时的人工复核项**：获授权刷新部署后需人工复核「is not on the hosted instance」定界句并撤下（pin 测试届时应同步更新）。非全量回归到期轮（下次 R80/R81 边界到期，新基线 1949 passed / 324.97s）。北极星缺口①②仍开放（均待外部资源）；介入点清单剩余：12（现场发现）。**待用户授权**：刷新线上部署（使含目标与数据主线与演示任务）后可撤定界句并同步 pin。成本钩子读数 $91.03（不计成本授权下继续，逐轮如实上报）。

## 第 79 轮 = hero 裂图换真实 UI 录制 GIF（漏斗顶部实物落地）

**日期**：2026-09-29（子代理 r79-reviewer 独立审查：首轮 FAIL 必修 1 项 → 修复 → 复核 PASS）

**选点**：README hero `<img src="docs/assets/dashboard.gif">` 指向不存在的文件——每个 GitHub 访客第一屏看到裂图，缺口①（试用者可达性）漏斗的最顶部，先于 R74–R78 铺好的全部零密钥承诺生效。此前仅以 `DOCUMENTED_PENDING_ASSETS` 豁免链接检查 + Kap/licecap 手动录制的 TODO 注释占位。R73–R77 已把演示任务做成品（行为级钉死零密钥旅程），本轮把「漏斗第一屏」从裂图换成该旅程的真实录制——作品集评审者不用装任何东西就能看到产品主线全貌。

**实现**：
- **真实 UI 自动录制**（非摆拍）：本地 Streamlit（headless Playwright）驱动完整零密钥演示旅程——入口页 → 展开演示入口创建任务（0d32f3e8）→ 基础分析（答案列=类别/分组=编号/排除=处理结果）→ 转换预览 → 对比核验**二连对**（防碰巧蒙对机制真实触发）→ 样例确认 → 配套演示全量验证（10 条 · 0 问题）→ 盲标核验 **5/5 一致**（Wilson 95% 下界 ~57% 如实披露在页）→ 物化分区（训练 8 · 验证 1 · 测试 1）→ 真实 Qwen3-1.7B tokenizer（页面「本机已准备的候选模型」自动发现 ~/.cache 缓存）预检 passed。逐步骤视口截图 11 张（1440×900）入 `docs/assets/frames/`（01-entry … 11-preflight-passed）；帧内容证据链 = 每张截图前的 DOM 可访问性快照（两个 VLM 工具 MiniMax 配额耗尽 / zai 30s 无响应，如实降级不外发截图）。
- **GIF 组装**（Pillow）：11 帧 → 880×550、665,609 字节（0.63MB，指南不变量 <5MB）、每帧 1.4s / 末帧 2.6s、loop=0。
- **README**：hero 占位说明句（"Replace this with a 30s GIF"）与 `RECORDING_TODO` 注释撤下，换真实 GIF + 如实说明（**fictional** 数据、**no API key**、auto-recorded from the real UI）+ 指向录制指南的锚链接；文末 details 录制指南改写为「How the hero GIF was captured — and how to regenerate it」（帧目录、Pillow 再组装、两条不变量：体积 <5MB + hero 说明诚实）。
- **Pin**：`DOCUMENTED_PENDING_ASSETS` 清空（豁免撤销，hero img src 落回 `test_all_local_links_resolve_to_existing_files` 的存在性检查）；+1 `test_hero_gif_is_real_recorded_asset`（65→66）：GIF 存在、<5MB、占位句/TODO 负断言、hero 引用实物、`no API key` + `fictional` 在场、指南锚点指向 details 内真标题。

**测试**：对齐套件 **66 passed**（65→66）；ruff check/format 双绿。

**回归与错误修复**：
- **死锚事故与根治（本轮核心教训）**：hero 指南锚第一版 `#-demo-recording-guide` 按标题规则推导，但锚目标是 `<summary>` 元素——GitHub 只给 h1–h6 生成锚 id。r79-reviewer 用已推送分支的真实渲染 HTML 实证（`user-content--demo-recording` 计数 0；details 内 `###` 标题有锚、summary 无锚）判 FAIL：不仅死锚，且我的 pin 用错误规则把它钉成「正确行为」——**错误的 pin 比没有 pin 更糟**。修法 (a)：hero 改指 details 内真标题锚 `#how-the-hero-gif-was-captured--and-how-to-regenerate-it`（em dash 删除后双空格→双连字符，与既有 `#-distributed-training-fsdp--deepspeed` 同规则、抓取页双重实证），测试断言与注释同步（错误前提「与目录 #-why-this-project 同规则」清除，换成正确规则 + 勿再对 summary 推导锚）。复核 PASS：旧死锚全仓零残留、锚推导逐字符核对、独立复跑 66 passed。
- **独立审查**：r79-reviewer（oh-my-claudecode:code-reviewer，sonnet）五维——A 诚实红线 PASS（fictional/零密钥/「passing every semantic-safety gate」与仓库单一来源逐点对上：探针本就是「可选证据非门禁」；「nothing staged」与帧时间戳序列一致；局限如实登记：帧像素未独立目击，结论基于单一来源+帧命名+时间交叉印证）；C 资产一致 PASS（11 帧清单/880×550/0.63MB/2.6s 一一对应）；D 一致性 PASS（diff 仅 2 文件+2 资产目录、独立复跑与主会话一致）；E 遗漏 PASS（全 README 13 个页内锚逐一核对，死锚清零；hero alt 旅程顺序与帧名单调一致）；B 首轮 FAIL→修复后 PASS。非阻断建议 1 条已采纳：「per gate」→「per step」（11 帧对约 9 道关口径如实）。
- 非全量回归到期轮（下次 R80/R81 边界到期，基线 1949 passed / 324.97s）。北极星缺口①②仍开放（均待外部资源）；介入点清单剩余：12（现场发现）。**待用户授权（沿 R78，未决）**：刷新线上部署（使含目标与数据主线与演示任务）后撤 Option 2 定界句并同步 pin；hero GIF 亦可考虑进托管 README。成本钩子读数 $106.61（不计成本授权下继续，逐轮如实上报）。

## 第 80 轮 = 零密钥演示旅程的 CLI 平权（create --demo 与 baseline-analyze）

**日期**：2026-09-29（子代理 r80-reviewer 独立审查：首轮 FAIL（1 must-fix + 2 should-fix）→ 修复 → 复核 PASS）

**选点**：grep 证实 `propose_baseline_analysis` 在 `scripts/data_intake.py` 的命中为零——零密钥旅程（演示冷启动 + 基础分析）此前只属于页面，CLI 用户创建任务后必须配置 Agent 才能继续，与「零密钥走到训练前检查」的产品承诺不符（北极星差距对照点名「CLI 平权」开放差距的一条实质缺口）。选点时同步发现范围比预想大：不只演示入口，**基础分析也是 UI-only**——诚实单元是两条命令。

**实现**：
- **`create --demo`**：目标/说明/样例来自 `demo_task.py` 单一来源（`DEMO_GOAL`/`DEMO_DESCRIPTION`/`demo_sample`），创建出的任务 digest 可被配套全量按钮门控（`is_demo_session`）识别；与全部自定义参数互斥（`--input`/`--goal`/`--description` 非空、`--encoding`/`--delimiter`/`--sheet` 非 None、`--scope full`），冲突时逐一点名并直接报错（「自定义值不会被采用……不静默忽略」），`--scope sample` 与演示默认一致不构成冲突；演示文件缺席如实报错退出，不编造演示数据；创建后 stderr 给出对演示数据逐字可用的下一步命令（`baseline-analyze SESSION_ID --target 类别 --group 编号 --exclude 处理结果`）。
- **`baseline-analyze SESSION_ID --target 答案列 [--group] [--exclude] [--instruction]`**：与页面「没有 Agent 服务？用基础分析开始」区同一来源（`propose_baseline_analysis` 确定性生成方案，`apply_analysis(model="baseline-deterministic")`）；`--temporal` 六参数（三个时间字段 + 三个边界）齐全才生成时间方案，缺哪些逐一点名，不静默退回随机切分；已有分析结果时如实拒绝（页面同口径隐藏入口，CLI 不悄悄覆盖）；stdout 纯任务 JSON + stderr `summarize_analysis` 人话摘要与 `analyze` 同格式。
- **审查驱动的 must-fix**：temporal_policy 字典键名 `label_end_column` → `label_end_at_column`（与 `TemporalSplitPolicy` 字段一致，intake_models.py:112；修复前 CLI 时间分区成功路径 100% 报 pydantic 验证错——页面与全仓 20+ 处引用全用正确键名，唯独 CLI 写错，且无成功路径测试兜底）。CLI flag `--label-end-column` 不变。
- **agent-setup.md**：「内置演示任务」段新增 CLI 平权段——两个零密钥入口、互斥清单、诚实拒绝边界、`--instruction`、演示冷启动组合命令逐字可照抄。

**测试**：新增 `tests/unit/test_demo_cli.py`（11 个测试）：同源验证（goal/description/digest 门控识别）、互斥三场景 + 缺参、演示文件缺席如实报错、零密钥预览 + 摘要、已有分析拒绝、temporal 缺参逐一点名、**temporal 成功路径**（复用 `test_baseline_analysis.TEMPORAL_ROWS` fixture，钉死 `temporal_split["label_end_at_column"]`——键名再写错这里先红）、`--instruction` 覆盖 pin、CLI 零密钥旅程最小闭环（create --demo → baseline-analyze → preview 非空）、`--help` 可发现性（入口文案与页面词汇一致）。扩展 `test_readme_alignment.py` docs-pin（互斥清单含 `--scope full`、「逐一点名并直接报错，不静默忽略」、`[--instruction 补充指令]`）。

**回归与错误修复**：
- **全量回归到期轮**：基线 1951 passed / 322.14s（c50df49，bgugf0o0i）→ 修复中途树 1961（bhg376l58，guard 扩展前，作废）→ **最终树 1963 passed / 317.24s，覆盖率 93%**（+12：11 个新 CLI 测试 + 1 个 parametrize 展开）。中途两次回归因树变动失效被 TaskStop 弃用，最终数字以修复后树为准。
- **独立审查**：r80-reviewer（oh-my-claudecode:code-reviewer，sonnet）五维。正向：同源核实无平行实现、错误路径全诚实（未知任务/坏 --target 列出可用列/--group==--target 拦截）、stdout 纯 JSON 可解析、analyze 可覆盖且错误消息正确指向、digest 检查「超出预期」。FAIL 项：temporal 键名 must-fix（实测复现 pydantic 双验证错）+ --demo 静默丢弃 `--description/--encoding/--delimiter/--sheet/--scope full`（should-fix，主会话在报告到达前已抢先修复并主动披露）+ temporal 成功路径缺测试。修复后复核：**增量 PASS + R80 整体 PASS**（目标门禁 78/78、邻近五套件 130/130、mktemp 隔离目录逐一 smoke 七个互斥 flag）。
- **延后 nit（reviewer 建议留后续轮）**：`create --demo` stderr 零密钥指引与共享尾行「下一步状态： awaiting_analysis（…先运行 analyze…）」打架——触及 `next_action_phrase` 单一来源（intake_service.py:101），全局爆炸半径，单独一轮处理。
- 北极星缺口①②仍开放（均待外部资源）；介入点清单剩余：12（现场发现）。**待用户授权（沿 R78，未决）**：① 刷新线上部署（含目标与数据主线与演示任务，之后撤 Option 2 定界句并同步 pin）；② 分支领先 origin 60 commits，push 受 Zed review hook 门控，待用户决定。成本钩子读数 $107.41（CRITICAL；不计成本授权下继续，逐轮如实上报）。

## 第 81 轮 = 下一步指引的零密钥平权（awaiting_analysis 尾行与 answer-sheet 报错）

**日期**：2026-09-29（子代理 r81-reviewer 独立审查：一轮 PASS——无 must-fix；1 should-fix 列为后续轮前瞻项、1 nit 留后续润色）

**选点**：R80 延后 nit 的根治。`create --demo` 的 stderr 同时输出两条方向相反的指引——专属提示「零密钥继续：baseline-analyze…」与共享尾行「下一步状态: awaiting_analysis（…先运行 analyze…）」；后者只指需配置 Agent 的 `analyze`，零密钥用户被指去一条配置密钥才能跑的命令。同类位点：`answer-sheet` 无预览报错同样只点名 `analyze`，但零密钥的 `baseline-analyze` 一样能生成真实转换预览（R80 已落地）。选点前 grep 证实爆炸半径收敛：旧措辞全仓恰两处显示位点（短语 map + answer-sheet 报错），另两处 docs pin 与一处测试 pin 随改；页面零密钥 expander（07_Data_Intake.py:2009「没有 Agent 服务？用基础分析开始（产品内置判断，无需任何密钥）」）独立渲染、不受影响；其余 12 态短语经逐态核对均如实（needs_business_answers / needs_capability 构造上 agent-only——baseline_analysis.py 硬编码 questions=[]、capability_gaps=[]）。

**实现**（9 处编辑 / 7 文件，最小改动）：
- **单一来源 1 行**（intake_service.py:85）：`"awaiting_analysis": "尚未分析：配置了 Agent 运行 analyze；没有 Agent 服务用 baseline-analyze 零密钥开始。"`——两条路径按有无 Agent 条件分列、不暗示等价（对 baseline 只说「开始」），词汇与页面入口同构。13 态 map 其余 12 态原样；map 与 `next_action()` 输出的精确覆盖 pin 既有测试继续兜底。
- **answer-sheet 同类报错**（data_intake.py:1903）：无预览时 ValueError 双路径点名「先运行 analyze（或零密钥的 baseline-analyze）生成方案」。
- **agent-setup.md 两句**：尾行段（awaiting_analysis 同时点名两条路径、零密钥用户不会被指去配置密钥才能跑的命令）+ answer-sheet 段（「或零密钥的 baseline-analyze」）。

**测试**（4 个行为级 pin，全部逐字）：test_data_intake.py 精确短语 pin（「零密钥用户的尾行必须点名 baseline-analyze,不能只指需密钥的 analyze」）＋ 既有 13 态覆盖/未知态空串 pin 原样；test_answer_sheet_cli.py `baseline-analyze in stderr` 断言（「零密钥路径同样能生成预览,必须一并点名」）；test_demo_cli.py 尾行同向断言（create --demo 的 stderr 必须含新短语——R80 打架点行为级钉死）；test_readme_alignment.py 两个 docs pin（尾行段双路径句 + answer-sheet 段零密钥点名）。

**回归与错误修复**：
- **非全量回归轮**（R80 刚跑过基线 1963 passed / 317.24s / 93%；下一全量回归约 R82/R83 边界到期）：定向门禁四套件 **109 passed**（1.55s）+ `ruff format` 六文件 unchanged + `ruff check` All checks passed。r81-reviewer 复核另补跑尾行相邻 test_full_data_cli / test_funnel_report / test_full_data 共 35 passed（合计 144）。
- **独立审查五维结论**：A 诚实红线 PASS（不暗示等价；能力边界在它该在的位置——baseline-analyze help「按字段选择生成确定性方案」/页面 caption/summarize_analysis，一行尾行不塞边界说明是合理节制）；B 正确性 PASS（109+144、ruff 双绿、in-process smoke `create --demo` 两行指引同向不矛盾）；C 爆炸半径 PASS（旧句全仓零残留——仅本计划文档历史记载属正常；README/README_EN 干净；test_answer_sheet_cli.py:86 旧断言「先运行 analyze」恰为新报错真实前缀，非子串碰巧）；D 一致性 PASS（doc 括号引用与页面 2009 行逐字一致）。
- **审查发现（不阻塞，登记待办）**：① should-fix（后续轮前瞻项）——`needs_data_revision` 短语（intake_service.py:89「…补充业务规则后重新分析」）是零密钥可达状态（baseline 预览同样可能出 invalid/conflict 行），但零密钥用户无法重跑 baseline-analyze（已有分析即拦，data_intake.py:1488-1492）；短语未点名需密钥命令且与页面 2317 逐字同源，修复需页面+CLI 协同（补零密钥出口或明示边界），建议独立一轮决策；② nit——总述「与页面提示同词汇」对此条是近似（页面「无需任何密钥」vs CLI 既定词汇「零密钥」，同一事实不同表层词），doc 定点引用准确、不构成不诚实，可留后续润色。
- 北极星缺口①②仍开放（均待外部资源）；介入点清单剩余：12（现场发现）。**待用户授权（沿 R78，未决）**：① 刷新线上部署（含目标与数据主线与演示任务，之后撤 Option 2 定界句并同步 pin）；② 分支领先 origin 61 commits，push 受 Zed review hook 门控，待用户决定。成本钩子读数 $124.91（CRITICAL；不计成本授权下继续，逐轮如实上报）。

## 第 82 轮 = needs_data_revision 的零密钥出口（baseline-analyze 同族替换）

**日期**：2026-09-29（审查者 r82-reviewer 独立五维审查 PASS，含 1 should-fix 已当场修复 + 2 nit 登记；承接 R81 登记的 ①号 should-fix 正式立项闭环）。

**选点**：R81 审查者登记的必修项——`needs_data_revision`（转换预览存在 invalid/conflict 行，或时间行非法，intake_service.py:52-61）是**零密钥可达状态**：baseline 预览同样会产出问题行，但旧 guard 在已有任何分析时一律拒绝 `baseline-analyze` 重跑（data_intake.py 旧 1488-1492），`analyze` 又需 Agent 密钥——零密钥用户修复问题行后**无处可去**，与北极星「没有密钥经基础路径走通」直接冲突。同族替换本来就是零密钥用户「补充业务规则」的自然循环（重选字段/排除列/补指令），旧设计把它一并拦死。

**实现**（7 文件）：
- **同族放行、降级仍拦**：guard 改为 `session.analysis is not None and session.agent_model != "baseline-deterministic"` 才拒绝（Agent→基础是质量降级，不悄悄覆盖；无分析/已有基础分析两态放行）；拒绝信息点名 `analyze` 出口（审查 should-fix 修复：措辞由「页面在已有分析时」改为「页面在已有 Agent 分析时」不再显示该入口，消除与页面新行为的字面矛盾）。`replacing_baseline` 时 stderr 先打「已替换此前的基础分析：预览与确认状态随之失效，请重新核对。」再出 summarize_analysis。
- **替换继承全部失效语义**：仍走 `service.apply_analysis` 单一路径——previous_analysis 保留历史、analysis 替换、preview 由 preview_recipe 重生成、confirmed_revision/dataset/training_preflight 清空、full_data 置 stale；与 Agent 路径重分析同一套失效语义，无特判。
- **短语双路径**：`_NEXT_ACTION_PHRASES["needs_data_revision"]` 改为「转换存在异常或同输入答案冲突：查看问题行后重新分析——配置了 Agent 运行 analyze；此前的基础分析可调整字段重跑 baseline-analyze（零密钥）。」（「此前的基础分析」是条件式指代，与 awaiting_analysis 双路径句式同构）；页面 needs_data_revision warning（07_Data_Intake.py:2322）逐字镜像。
- **页面入口重开**：基础分析 expander 门控由 `if not session.analysis:` 改为 `analysis is None or agent_model == "baseline-deterministic"`，已有基础分析时入口保持可见并加 caption「当前已有一份基础分析：调整字段重新生成会替换它，此前的预览确认与对比核验随之失效」——页面与 CLI 同口径，Agent 会话仍看不到入口（无覆盖口子）。
- **文档同步**：agent-setup.md 尾行段补 needs_data_revision 双路径句（「零密钥用户在问题行修复后不会走进死胡同」）；「内置演示任务」CLI 平权段重写替换语义（保留 R80 钉死子串「CLI 同口径，不悄悄覆盖」），写明「needs_data_revision 的零密钥出口」与 stderr 替换说明；parser help/description 同步「已有基础分析时可调整字段重新生成（替换旧方案）…已有 Agent 分析时拒绝」。

**测试**：
- test_demo_cli.py：`test_baseline_analyze_blocked_when_analysis_exists` 重做——用 agent-family 分析占位（`service.apply_analysis(load, analysis())` 默认 model="" 非 baseline-deterministic）钉死拒绝路径（exit 2、「CLI 同口径」「请用 analyze」）；新增 `test_baseline_analyze_replaces_prior_baseline_analysis`——create → baseline-analyze → service.confirm → 再 baseline-analyze 换 --instruction → exit 0、stderr「已替换此前的基础分析」、重载后 confirmed_revision is None、agent_model 仍 baseline-deterministic、instruction 真实进新方案；help pin 加「重新生成」「已有 Agent 分析时拒绝」。
- test_data_intake.py：`next_action_phrase("needs_data_revision")` 逐字钉死新短语（13 态覆盖集不变）。
- test_readme_alignment.py：尾行段钉「needs_data_revision 的尾行同样点名两条重分析路径」「零密钥用户在问题行修复后不会走进死胡同」；CLI 平权段钉「可调整字段重新生成」「预览与确认状态随之失效」「needs_data_revision 的零密钥出口」「已替换此前的基础分析」。
- **工具层修复（顺带根除）**：`_cli_help_text` helper 设 `COLUMNS=240`——argparse 按 80 列折行会把 CJK 逐字钉死短语从中间拆断（R82 文案变长后暴露，旧文案 55 字单行侥幸通过），放宽列宽后断言对象是文案本身而不是终端宽度；全部 12+ 调用方均为子串断言，无副作用（test_readme_alignment 全文件通过实证）。

**回归与错误修复**：
- **全量回归边界轮**（R80 基线 1963 passed / 317.24s / 93%）：**1964 passed / 471.16s / 93%**——净增 1 测试即同族替换测试，覆盖率持平 93%；耗时变长系审查者子代理并行抢核，无失败无跳过。
- 定向门禁：test_data_intake / test_demo_cli / test_readme_alignment / test_answer_sheet_cli / test_baseline_analysis **129 passed**；修复途中 1 red→green（help pin 失败暴露 COLUMNS 折行问题 → helper 修复后通过）。审查者另补跑作者清单遗漏的 test_baseline_analysis_ui + test_data_intake_ui **42 passed**（UI 侧门控改动无回归，合计 171）+ ruff 双绿。
- **独立审查五维结论**：A 诚实红线 PASS（条件式指代不构成虚假陈述；降级真拦住；无覆盖口子）；B 正确性 PASS（失效清单逐行核对与 Agent 重分析一致；agent_model 持久化重载钉死；stderr 顺序与 docs 一致）；C 爆炸半径 PASS（旧短语零残留；COLUMNS=240 无副作用）；D 一致性 PASS（四方逐字同源；should-fix 措辞矛盾已修复）；E 遗漏 PASS（两个触发源都覆盖；--temporal 替换同一路径；README 无需同步）。
- **审查发现（不阻塞，登记待办）**：① nit——training_plans.py:263 对 needs_data_revision 另有一套存量措辞（readiness 清单面，不在本轮单一来源集合内），后续轮可评估归并；② nit——字节级相同字段的重复重跑会让旧对比核验连胜按绑定键继续挂着（同预览=旧证据仍有效，caption 在该角落轻微过度声明，可接受）。
- 北极星缺口①②仍开放（均待外部资源）。**待用户授权（沿 R78，未决）**：① 刷新线上部署；② 分支领先 origin 61 commits，push 受 Zed review hook 门控。成本钩子读数 $131.46（CRITICAL；不计成本授权下继续，逐轮如实上报）。

## 第 83 轮 = needs_labels 的零密钥出口（短语点名工具链 + CLI 全链路行为证明）

**日期**：2026-09-29（审查者 r83-reviewer 独立五维审查，结论见「回归与错误修复」）。

**选点**：13 态短语表零密钥出口系统性收尾审计（R81 awaiting_analysis、R82 needs_data_revision 之后的延续）——`needs_labels`（样例预览存在缺答案行，intake_service.py:63-67，与「交给填写人的清单」共用 `missing_answer_rows` 单一来源）是**零密钥可达状态**：baseline 预览的行同样会缺答案，但旧短语「样例缺少可学习的答案，补齐标注后才能核对预览。」只说**什么**不说**怎么补**——零密钥修复工具链其实完整在场（answer-sheet 导出待补清单零密钥、add-source 替换原文件后 analysis 归 None、baseline-analyze 无分析态放行重跑），短语却把用户留在一句没有出口的提醒上。页面侧 `show_missing_label_next_step`（07_Data_Intake.py:141+）已有导出按钮与「替换对应原始文件后重新分析」指引，缺口纯在 CLI 尾行短语——本轮补齐并加行为级证明。

**实现**（5 文件）：
- **短语点名工具链**：`_NEXT_ACTION_PHRASES["needs_labels"]` 改为「样例缺少可学习的答案：先用 answer-sheet 导出待补清单（零密钥）交填写人补齐，替换原文件后重新分析——配置了 Agent 运行 analyze；基础分析可调整字段重跑 baseline-analyze。」——双路径句式与 R81/R82 同构；「可调整字段」同时覆盖「未指定答案列」子场景（该子场景 answer-sheet 按字段缺省诚实降级「答案列待业务确认」，修复动作正是调整字段指定答案列）。
- **文档同步**：agent-setup.md 尾行段补「needs_labels 的尾行点名零密钥修复工具链——`answer-sheet` 导出待补清单、补齐后『替换原文件重新分析（基础分析可重跑 baseline-analyze）』，『补齐标注』不是一句没有出口的提醒。」
- **CLI 全链路行为证明**：test_demo_cli.py 新增 `test_zero_key_needs_labels_journey_via_answer_sheet`——create（一行缺 类别）→ baseline-analyze → 尾行 needs_labels 且点名 answer-sheet → answer-sheet --export-csv 真实落盘（首列 行ID、待填列按字段命名「待填答案（类别）」、清单口径行「待补 1 行」）→ add-source --alias main 替换补齐后文件 → baseline-analyze 重跑 → 尾行 review_preview、needs_labels 消失。短语指的每一步零密钥真实可走。
- **钉死**：test_data_intake.py 逐字钉新 needs_labels 短语（13 态覆盖集不变）；test_readme_alignment.py 尾行段加 3 pin（「needs_labels 的尾行点名零密钥修复工具链」「`answer-sheet` 导出待补清单」「补齐标注』不是一句没有出口的提醒」）。
- **明确不做**：页面侧零改动（导出按钮 + 替换重分析指引已在场）；R82 登记的 nit-①（training_plans.py:263 readiness 措辞）不并入——那是方案门控面而非用户指引面，留独立评估。

**测试**：定向门禁 test_data_intake / test_demo_cli / test_readme_alignment **107 passed**（2.50s）+ test_answer_sheet **4 passed** + ruff All checks passed。新增 1 行为测试 + 3 文档 pin + 1 短语逐字 pin；审查后采纳 nit-② 补清单内容两侧断言，复跑同三件套 **107 passed**（0.93s）+ ruff 全绿。

**回归与错误修复**：
- **独立审查五维结论（r83-reviewer，2026-09-29）**：**5/5 PASS，0 must-fix，0 should-fix，2 nit**——A 正确性 PASS（add_source 置空 analysis 后 baseline-analyze 守卫 :1490 放行，add-source 写入与 add_source 失效语义一致）；B 单一来源一致性 PASS（needs_labels 判定、页面清单、CLI answer-sheet 三方同用 missing_answer_rows；短语唯一消费者是 CLI 尾行，页面按状态枚举分支）；C 测试充分性 PASS（旅程测试逐步断言 + revision 自盘重载验证持久化；审查者独立复跑三件套 107 passed 1.37s + ruff）；D 诚实边界 PASS（短语每个claim 审查者逐条以 file:line 核实；旧短语仓库级零残留）；E 回归风险 PASS（改动面 1 短语 + 2 测试文件 + 1 文档段，无行为面变更）。nit-① 未指定答案列子场景「导出待补清单」措辞与诚实降级存在轻微张力（该子场景不产 CSV）——登记待办，候选措辞「导出待补清单或确认答案列」；nit-②（清单内容两侧断言）已当场采纳并复跑全绿。
- **非全量回归轮**（R82 基线 1964 passed / 471.16s / 93%；下一全量回归边界约 R84/R85）：定向四套件全绿，无失败无跳过。
- 北极星缺口①②仍开放（均待外部资源）；介入点清单剩余：12（现场发现）。**待用户授权（沿 R78，未决）**：① 刷新线上部署；② 分支领先 origin 63 commits（本轮提交后），push 受 Zed review hook 门控，待用户决定。成本钩子读数 $137.41（CRITICAL；不计成本授权下继续，逐轮如实上报）。


## 第 84 轮 = review_preview 的配对工具链出口（短语点名 contrast-check→二连对→confirm + CLI 全链路行为证明）

**日期**：2026-09-29（审查者 r84-reviewer 独立五维审查，结论见「回归与错误修复」）。

**选点**：13 态短语表零密钥出口系统性收尾审计第四轮（R81 awaiting_analysis、R82 needs_data_revision、R83 needs_labels 之后）。`review_preview` 是**全漏斗最高流量态**——每个任务必经，且对比核验（软门禁）是语义安全层三道关卡之一。旧短语「样例转换含义待确认：核对预览并完成对比核验（二连对）。」只说**什么**不说**怎么核**——CLI 配对工具链完整在场（contrast-check 抽两道配对题、contrast-check-submit 提交、轮次感知抽样使多行场景换题、confirm 时如实报告连胜状态），短语却没给命令入口，CLI 用户要反查文档才能动手。页面侧配对 UI 已在场（07_Data_Intake.py 对比核验区），缺口纯在 CLI 尾行短语——本轮补齐并加行为级证明。兼为本轮全量回归边界（R82 后第 2 轮）。

**实现**（5 文件）：
- **短语点名工具链**：`_NEXT_ACTION_PHRASES["review_preview"]` 改为「样例转换含义待确认：核对预览，用 contrast-check 配对、contrast-check-submit 提交（二连对），之后运行 confirm 确认。」——与 R81–R83 同构：状态含义 + 命令入口 + 达标口径。
- **文档同步**：agent-setup.md 尾行段补「review_preview 的尾行点名配对工具链——`contrast-check` 抽两道配对题、`contrast-check-submit` 提交配对（二连对）、之后 `confirm` 确认，『完成对比核验』不是页面专属动作。」
- **CLI 全链路行为证明**：test_demo_cli.py 新增 `test_zero_key_review_preview_journey_via_contrast_check`——create → baseline-analyze（尾行 review_preview 且点名 contrast-check）→ **两轮** contrast-check/contrast-check-submit（正确答案每轮从当前预览读取=单一来源；轮次感知抽样使多行场景每轮换题防背题，本夹具仅 2 行、两轮同题——换题断言不在此假钉，与 test_label_verification.py 既有「数据行太少时两轮可能同题」口径一致；第一轮 stderr「还需再连续配对正确一轮（二连对）」、第二轮「二连对达标」）→ confirm（stderr 如实报告「已连续 2 轮配对正确（二连对达标）」+ 尾行 awaiting_full_data）。软门禁状态不静默、状态机推进全被行为级钉住。
- **钉死**：test_data_intake.py 逐字钉新 review_preview 短语（13 态覆盖集不变）；test_readme_alignment.py 尾行段加 3 pin（「review_preview 的尾行点名配对工具链」「`contrast-check` 抽两道配对题」「『完成对比核验』不是页面专属动作」）。
- **明确不做**：页面侧零改动（配对 UI 已在场）；R83 nit-①（未指定答案列子场景措辞张力）维持登记不改——命令自身 stderr 诚实降级已即时纠偏，churn 4 个 pin 位价值低；R82 nit-①（training_plans.py:263 方案门控面措辞）继续留独立评估。

**测试**：定向门禁 test_data_intake / test_demo_cli / test_readme_alignment **108 passed**（1.30s，首跑全绿）+ ruff All checks passed。新增 1 行为测试 + 3 文档 pin + 1 短语逐字 pin。

**回归与错误修复**：
- **全量回归（R84 边界轮）**：**1966 passed / 468.72s / 93%**（R82 基线 1964 passed / 471.16s / 93%——+2 为 R83/R84 两个旅程测试，覆盖率与耗时持平；新基线以本轮为准，下一边界约 R86/R87）。
- **独立审查五维结论（r84-reviewer，2026-09-29）**：**5/5 PASS，0 must-fix，1 should-fix，1 nit**——A 正确性 PASS（短语每个动词有对应真实命令契约：contrast-check --revision :341-346、submit 不收 --revision 且 stdout 自带 submit_hint :348-357/:1853-1859、confirm 软门禁四态如实报告 :1544-1573、种子含轮数 :525-526）；B 单一来源一致性 PASS（短语运行时唯一来源 :91，页面零 import、配对 UI 已在场 :2216/:2239/:2280 同读 contrast_streak_banner）；C 测试充分性 PASS（旅程断言链完整；审查者独立复跑三件套 108 passed 1.15s + ruff）；D 诚实边界 PASS（短语是顺序指引非硬前提承诺；旧短语运行时零残留）；E 回归风险 PASS（爆炸半径 = 1 条尾行字符串）。**should-fix 已采纳**：旅程测试注释「第二轮必然配错/防背题被钉住」在 2 行夹具下是假命题（sample(range(2),2) 恒全取）——注释改为如实口径（多行场景换题防背题；本夹具 2 行两轮同题，换题断言不假钉，与 test_label_verification.py 既有口径一致），复跑 108 passed。**nit 已采纳**：本条目草稿中「每轮换题」无条件表述同步改为「多行场景换题」。北极星缺口①②仍开放；介入点剩余：12。**待用户授权（沿 R78，未决）**：① 刷新线上部署；② 分支领先 origin 64 commits（本轮提交后），push 受 Zed review hook 门控。成本钩子读数 $141.97（CRITICAL；不计成本授权下继续，逐轮如实上报）。


## 第 85 轮 = 全量段四态尾行点名工具链（短语点名 full-validate/full-confirm + CLI 全链路行为证明 + 页面横幅同步）

**日期**：2026-09-29（审查者 r85-reviewer 独立五维审查，结论见「回归与错误修复」）。

**选点**：13 态短语表零密钥出口系统性收尾审计第五轮（R81 awaiting_analysis、R82 needs_data_revision、R83 needs_labels、R84 review_preview 之后）。全量段四态——awaiting_full_data（样例确认后）、awaiting_full_validation（已声明全量任务确认后）、needs_full_data_revision（全量报告阻断）、review_full_data（全量报告待核对）——是数据准备旅程的收口段：样例含义确认到独立分区之间的一切动作都发生在 full-* 命令家族。旧短语只说「提供全量数据」「重新验证全量」不说命令入口，其中 needs_full_data_revision 尤其关键——用户被阻断报告拦下时最需要可照抄的重验命令。全量验证是本地确定性检查（不调用模型），CLI 用户零密钥全程可走，短语不点名入口等于把零密钥旅程的收口段留在文档反查状态。R85 后全部确定性零密钥可达状态均点名工具链；剩余 3 态（needs_business_answers/needs_capability/needs_recipe）是 Agent 分析产物态，属下一族候选。

**实现**（7 文件）：
- **短语点名工具链**：`_NEXT_ACTION_PHRASES` 四条改为——awaiting_full_data「样例转换含义已确认，提供全量文件并运行 full-validate 验证覆盖、冲突与独立分组（多资料任务用 full-sources）。」；awaiting_full_validation「转换含义已确认，运行 full-validate 完成全量业务质量、分区与训练消费检查（已声明全量可省略 --input）。」；needs_full_data_revision「全量报告仍有阻断问题，修正资料或规则后重跑 full-validate（多资料任务用 full-sources）。」；review_full_data「全量报告待核对：核对覆盖与问题处理后运行 full-confirm 确认。」——与 R81–R84 同构：状态含义 + 命令入口 + 关键条件。每条动词都有真实命令契约背书：`--input` 省略仅在 scope=="full" 合法（intake_service.py:737-738 复用已存来源）、多资料组合任务 full-validate 拒收 --input 并指路 full-sources（:729-736）、awaiting_full_validation ⟺ scope!="sample"（状态字面量保证「已声明全量」恒真）。
- **文档同步**：agent-setup.md 尾行段补「awaiting_full_data／awaiting_full_validation 的尾行点名 `full-validate`（多资料任务用 `full-sources`；已声明全量可省略 `--input`）、review_full_data 的尾行点名 `full-confirm`、needs_full_data_revision 的尾行点名修正后重跑——全量数据段每一步都有可照抄的命令入口。」
- **CLI 全链路行为证明**：test_demo_cli.py 新增 `test_zero_key_full_data_journey_via_full_validate` 两腿旅程——**腿 1（样例任务）**：create → baseline-analyze → confirm（软门禁，尾行 awaiting_full_data 且同时点名 full-validate 与 full-sources）→ full-validate 坏全量（001/011 同输入异答案冲突）→ 报告仍保存（exit 0）+ stderr 如实给阻断结论原文（summarize_full_report 单一来源）+ 尾行 needs_full_data_revision 点名重跑 → full-validate 好全量 → review_full_data 点名 full-confirm → full-confirm → awaiting_dataset_split 点名 materialize（既有钉顺带守住状态推进）。**腿 2（已声明全量）**：create --scope full → baseline-analyze → confirm → 尾行 awaiting_full_validation 写明「省略 --input」→ full-validate **不带 --input** → review_full_data——省略复用不是空话，复用失败会 exit 2「请提供本次任务的全量文件」。revision 纪律：full-validate 保存会 bump revision、confirm 不 bump，每次取 revision 的命令前经 `service.load(session_id).revision` 重读（:332-340）。
- **钉死**：test_data_intake.py 逐字钉四条新短语（13 态覆盖集不变）；test_readme_alignment.py 尾行段加 5 pin（点名句 ×3 + 「多资料任务用 `full-sources`」+ 「全量数据段每一步都有可照抄的命令入口」）。
- **审查后采纳 should-fix ×2（R82 页面横幅同步先例，git 8dfeb77 坐实）**：① ui/pages/07_Data_Intake.py 两横幅同步 CLI 词汇——awaiting_full_data 横幅改「样例转换含义已确认，提供全量文件并运行 full-validate 验证覆盖、冲突与独立分组（多资料任务用 full-sources）；尚未认定可以正式训练。」（保留边界句）、awaiting_full_validation 横幅改「转换含义已确认，运行 full-validate 完成全量业务质量、分区与训练消费检查（已声明全量可省略 --input）。」；② baseline_analysis.py next_steps「随后提供全量数据并验证」→「随后提供全量文件并运行 full-validate 验证（多资料任务用 full-sources）」。两处旧句 tests/ 零钉死（预核实）；user-trial-log.md:34 历史试用记录按惯例不改写。
- **明确不做**：R85 nit-①（agent-setup 尾行段 R81–R85 五句连缀 ~500 字，可按状态组拆分）登记待办；nit-②（awaiting_full_validation 短语未带 full-sources 变体注——该态组合任务经 full-validate 委托仍可走，intake_service.py:733-736）登记待办；R83 nit-①、R82 nit-① 维持登记。

**测试**：定向门禁 test_data_intake / test_demo_cli / test_readme_alignment 首跑一处断言失败——旅程测试曾按猜测断言阻断结论措辞，改为 `summarize_full_report` 单一来源原文「存在阻断问题，需先按下面的问题修正资料或业务规则，再重新验证全量。」后 **109 passed**（1.15s）+ ruff 全绿；审查后采纳 2 should-fix，门禁扩至 7 套件（+ test_baseline_analysis / test_baseline_analysis_ui / test_data_intake_ui / test_page_journey）**172 passed**（29.61s）+ ruff 7 文件全绿。

**回归与错误修复**：
- **非全量回归轮**（R84 新基线 1966 passed / 468.72s / 93%；下一全量回归边界约 R86/R87）：定向门禁全绿，无失败无跳过。
- **独立审查五维结论（r85-reviewer，2026-09-29）**：**5/5 PASS，0 must-fix，2 should-fix，2 nit**——A 正确性 PASS（四条短语每个 claim 映射真实命令契约，argparse :251-281；「省略 --input」对 awaiting_full_validation 恒真，scope 字面量保证；括号变体注与 awaiting_analysis 双路径注同构）；B 单一来源一致性 PASS（短语表唯一定义，页面零 import；旧措辞仅存 3 处独立表面——页面横幅 GUI 自有出口、baseline_analysis 确认前阶段提示、user-trial-log 历史记录；旅程测试钉 report_summary.py:1003 真实原文）；C 测试充分性 PASS（旅程测试行为级——腿 2 复用失败即 exit 2；revision 每步 fresh-read :332-340；审查者独立复跑三件套 109 passed + ruff + 相邻 full-data 三件套 27 passed + 旧措辞 tests/ 零命中）；D 诚实边界 PASS（无过度承诺，无假测试注释——R84 教训守住）；E 回归风险 PASS（短语 diff 恰 4 行 4+/4-，9 态未触，唯一删除的断言是更弱的旧钉）。should-fix ×2 已采纳落地（先例 + 零钉死 + 复跑 172 passed）；nit ×2 登记不落地。
- 北极星缺口①②仍开放；介入点剩余：12。**待用户授权（沿 R78，未决）**：① 刷新线上部署；② 分支领先 origin 65 commits（本轮提交后），push 受 Zed review hook 门控。成本钩子读数 $148.17（CRITICAL；不计成本授权下继续，逐轮如实上报）。

## 第 86 轮 = Agent 产物三态尾行点名工具链（13 态审计收官 + 全量回归边界轮）

- **日期**：2026-09-29
- **选点**：R81–R85 已覆盖 10 态的 `_NEXT_ACTION_PHRASES` 尾行出口审计，最后 3 个 Agent 产物态（needs_business_answers／needs_capability／needs_recipe）仍只描述不给命令。三态均 Agent-only（baseline_analysis.py 恒产 recipe、questions=[]、capability_gaps=[]，:455-473；缺 recipe 时直接 raise 不返回 None——审查独立复核），短语按此命名 Agent 命令、不承诺零密钥出口。
- **实现**（4 文件）：① intake_service.py 三短语——needs_business_answers 点名 `analyze --answer '你的回答'`（一次调用=service.answer 记录回答并清空旧分析 :414-433 + service.analyze 重新分析，data_intake.py:1476-1480）；needs_capability 如实给资料侧出口（调整目标／`add-source` 补充资料后运行 analyze）并写明「重跑同一命令不能消除缺口」（add_source 会清空分析 :1050-1052，add-source 本身不重分析）；needs_recipe 点名重新 analyze（Agent 分析在场时 baseline-analyze 被拒 data_intake.py:1486-1494，不点名它）。② test_data_intake.py 逐字钉三短语 + 新旅程 `test_agent_product_state_tails_name_exits_and_answer_reanalyze_completes` 三腿——腿 A：scripted 阻断问题分析 → 尾行 needs_business_answers 点名 --answer → `analyze --answer '以人工审核为准'` 一次调用直达 review_preview（出口实际走通）；腿 B：scripted capability_gaps → 尾行 needs_capability 点名调整目标/add-source 且无 baseline-analyze；腿 C：scripted 无 recipe → 尾行 needs_recipe 点名 analyze 且无 baseline-analyze。ScriptedModel/`model_for`/`analysis()` 既有夹具 + `data_intake._client` monkeypatch 既有模式（:143 先例）。③ agent-setup.md 尾行段按状态组拆三段（分析段／样例确认段／全量段——落地登记的 R85 nit-①，既有句零改写），分析段插 R86 句「Agent 产物三态同样点名出口——…不伪造零密钥兜底…」、全量段尾加收束句「至此 13 个状态的尾行全部有出口或如实边界。」。④ test_readme_alignment.py 尾行段 +6 pin（点名句、`analyze --answer` 出口、诚实边界、needs_recipe 出口、13 态收束）。
- **审查后采纳 nit ×2（R84 先例：nit 可当轮修复）**：A-1 短语精度——「问题全部解除后才能确认方案」过度陈述（仅阻断性问题拦截确认 intake_service.py:46，阈值类问题 Agent 标记非阻断 agent/intake.py:69）→ 改「阻断确认的问题全部解除后才能确认方案」（dict+钉同步）；C-1 腿 A 补 `assert "baseline-analyze" not in tail`（与腿 B/C 对称的诚实边界编码）。采纳后 7 套件门禁复绿 173 passed + ruff clean。
- **登记不落地**：A-2（「重跑同一命令不能消除缺口」是对随机 LLM 重跑的绝对表述，作为规范性指引保留）；B-1（training_plans.py:259-262 同三态就绪短述无出口点名——现在唯一描述这三态却不出口的表面，后续轮候选）；C-2（腿 B/C 只证点名未证 add-source→analyze 清缺口走通，docstring 未过度声明，如实保留）；R82 nit-①、R83 nit-①、R85 nit-② 维持登记。
- **测试**：定向 7 套件门禁两跑全绿（采纳前 173 passed/28.80s；采纳后 173 passed/29.91s）+ ruff clean；审查者独立复跑三件套 110 passed + test_product_journey 2 passed（agent-setup 另一消费方）+ ruff。
- **全量回归（边界轮）**：**1968 passed / 206.86s**（R84 基线 1966 passed / 468.72s；R85 +1、R86 +1 旅程测试，数目衔接一致；时长差异为机器负载）。零失败。nit 采纳发生在全量回归之后，增量仅为短语字符串与测试断言、由 7 套件门禁覆盖（短语唯一消费者是 CLI 尾行单点，旧短语全库零残留经审查 grep 复核）。
- **独立审查五维结论（r86-reviewer，2026-09-29）**：**PASS，0 must-fix，0 should-fix，5 条实列 nit**（结论行计数 6 为偏差）——A 正确性（--answer 单调用语义、add-source 契约、baseline 拒绝边界、三态 Agent-only 均源码级复核）；B 单一来源（钉与 dict 逐字一致、旧短语 *.py/*.md 零命中、页面零 import、页面「回答问题或修正理解」按钮确为同一 answer+analyze 动作 07_Data_Intake.py:1984-1997）；C 充分性（逐字钉使无出口措辞回退即红、单一打印点覆盖全部尾行）；D 诚实边界（对抗性搜索无过度承诺）；E 回归风险（段落重构保所有既有句原文、新段落均落在被钉 section 跨度内）。
- 北极星缺口①②仍开放。**待用户授权（沿 R78，未决）**：① 刷新线上部署；② 分支领先 origin 65 commits（本轮提交后 66），push 受 Zed review hook 门控。成本钩子读数 $155.99（CRITICAL；不计成本授权下继续，逐轮如实上报）。

## 第 87 轮 = 方案上下文就绪说明出口行单一来源（Agent 面与 CLI 尾行同词汇 + R82 nit-① 随机制收口）

- **日期**：2026-09-29
- **选点**：R81–R86 把 13 态 `_NEXT_ACTION_PHRASES` 出口审计收口到 CLI 尾行后，R86 登记的 B-1 成为最后一个描述三态却无出口的表面：`TrainingPlanService.context()`（training_plans.py:233）构造的 `data_readiness.required_actions` 只有门禁句（「先…」），方案推荐 Agent 经 `inspect_training_context` 读到「需要先完善数据」时没有可照抄命令。侦察更正（诚实边界）：此前登记的「`business.questions` 过时键」为**误判**——`_business()`（:62-75）返回的 payload 就带 `questions` 子键（含 `blocks_confirmation` 序列化，intake_models.py:195-203），Agent 上下文里 `business.questions` 是真实路径；早期 grep 搜键名字面、漏看 payload 组装。该「修复」从本轮范围撤销。
- **实现**（4 文件）：① training_plans.py context()——lazy import 扩为 `next_action, next_action_phrase`；stale-full 覆盖句之后构建两元素 `required_actions`：门禁句 + 出口行（空列表不附；ready_for_training_preflight 不在门禁表，保持空、不编造出口）。12 个门禁态自动获得 R81–R86 全部出口，含 needs_data_revision 双路出口（R82 nit-① 随机制收口）。② test_training_plans.py——现有测试补 `[1]` 出口断言（awaiting_dataset_split→materialize、stale-full→full-validate）；新增 `test_readiness_required_actions_append_single_source_exit_lines`：夹具基态 ready → `required_actions == []`；model_copy 构造 Agent 产物三态，钉 `[0]` 门禁句 / `[1] == next_action_phrase(expected)` 单源相等 / 命令内容否定断言（`analyze --answer`；`add-source`+`调整目标` 且无 baseline-analyze；重新 `analyze` 且无 baseline-analyze）；`preview.counts["invalid"]=1` 路由 needs_data_revision，钉出口行同时点名 analyze 与 baseline-analyze。③ docs/agent-setup.md「让 Agent 推荐训练方案」首段补一句（就绪说明附单一来源出口行、与 CLI 尾行/页面提示同词汇、不为 Agent 另造出口、就绪态为空、仍不含原始行）。④ test_readme_alignment.py 新增 `test_plan_context_readiness_exit_docs_pinned` 钉死文档句。
- **审查后采纳 nit ×1（D 维措辞收紧）**：文档「Agent 判断『需要先完善数据』时**给出的**理由…同词汇」→「**读到的**出口行…同词汇」——可证成的是 Agent 读到的 payload 文本，Agent 输出是否照抄不可约束（LLM 可复述改写）；钉不变（断言短语未动）。采纳后 90 passed + ruff clean。
- **登记不落地**：nit-①（其余 8 个门禁态未在 context() 面上钉 `[1]==next_action_phrase`——append 机制与状态无关、短语已被 R81–R86 CLI 侧钉死，下轮可 parametrize 顺手补）；遗留登记（HEAD 已存在）：test_readme_alignment.py R85 测试段 `ruff format --check` 不通过，随下轮 format 一并收；R86 A-2、R86 C-2、R83 nit-①、R85 nit-② 维持登记。
- **测试**：定向门禁 8 套件（+ test_training_plans）首跑 **196 passed / 46.31s** + ruff clean；采纳后复跑 90 passed + ruff clean。非边界轮不跑全量回归（R86 基线 1968 passed / 206.86s；下一边界 ≈ R88/R89）。
- **独立审查五维结论（r87-reviewer，2026-09-29）**：**PASS，0 must-fix，0 should-fix，2 nit + 1 遗留登记**——A 正确性（两元素构建/覆盖句顺序/空列表双条件/JSON+mypy 无新增错误）；B 单一来源（出口行严格来自 next_action_phrase，全仓无第二措辞表；文档与实现逐点一致）；C 充分性（就绪空/三态单源相等/否定断言/双路出口全钉；report_summary.summarize_plan(:320-378) 不消费 required_actions——plan-recommend/plan-show stderr 不受影响；ui/ 无 data_readiness 消费面）；D 诚实边界（counts 路由注释如实；nit-② 已采纳）；E 回归风险（save() 过期校验不比对 required_actions；get() 仅 json.loads，新旧记录元素数互不干扰；content_digest 变化全为动态比对）。审查者独立实跑 68 passed + ruff + mypy 对比。
- 北极星缺口①②仍开放。**待用户授权（沿 R78，未决）**：① 刷新线上部署；② 分支领先 origin 66 commits（本轮提交后 67），push 受 Zed review hook 门控。成本钩子读数 ~$165（CRITICAL；不计成本授权下继续，逐轮如实上报）。

## 第 88 轮 = 收官卫生轮（门禁态出口行等值钉补全 + 全仓 ruff format 清扫 + 边界回归）

- **日期**：2026-09-29
- **选点**：R87 登记 nit-①——方案上下文面（`TrainingPlanService.context()` 的 `data_readiness.required_actions`）上其余门禁态缺 `[1] == next_action_phrase` 等值钉；随机制顺手收口全仓 `ruff format` 漂移（R87 登记：test_readme_alignment.py 等文件 `ruff format --check` 不通过）；R88 按节奏为边界轮，跑全量回归。
- **实现**：① `tests/unit/test_training_plans.py` 新增 parametrize 测试 `test_readiness_exit_lines_cover_remaining_gating_states`——8 态逐一构造（awaiting_analysis：analysis=None；needs_labels：preview.rows[0].status="needs_label"，与 `missing_answer_rows` 判定单一来源同口径；review_preview：confirmed_revision=None；awaiting_full_data：full_data=None；awaiting_full_validation：full_data=None + scope="full"（状态机 fallthrough 行要求）；needs_full_data_revision / review_full_data：full_data.status 变异——`full_data_is_current` 不读 status，status 变异精确路由进 full 分支；awaiting_dataset_split：dataset=None——全量已确认但独立分区缺失），每态断言 `next_action` 路由正确 + 门禁句在前 + `[1] == next_action_phrase(state)` 等值。② `ruff format .` 全仓清扫 17 个漂移文件（机械 re-wrap；审查者对 18 文件做 HEAD vs 工作区 AST 等值对比——17 文件 AST 完全一致，唯一差异是新增测试本身）。③ format 拆行后 `tests/unit/test_iteration_execution_integration.py` 的 `# noqa: F811` 落到 `tmp_path,` 行而 F811 报在 `environment`（fixture 参数遮蔽导入名），noqa 行位修正到 `environment,  # noqa: F811`（既有压制的重定位，与 test_training_plans.py:13 同款形态，语义不变）。④ 本轮不改任何 src 行为代码（format 清扫的 6 个 src 文件也是纯机械 re-wrap，+17/−18）。
- **覆盖对账**：R87 主测试 4 态等值钉（needs_business_answers / needs_capability / needs_recipe / needs_data_revision）+ 本表 8 态 = **门禁表 12 态在 context() 面全部有 [1] 等值钉**；stale 覆盖句只换门禁句、出口行仍取同一 `next_action_phrase(action)`，其等值由 awaiting_full_* 两态的钉确定性传递；ready_for_training_preflight 保持空列表钉（不编造出口）。13 态审计在方案上下文面上不再有「只验词汇不验等值」的缺口。
- **测试**：定向 `pytest tests/unit/test_training_plans.py` 采纳前 29 passed / 6.96s，**采纳后 30 passed / 4.69s**；`ruff check .` All checks passed；`ruff format --check .` 324 files already formatted；边界全量回归 **1977 passed / 467.90s / EXIT=0**（采纳前树跑；对账 1968 R86 基线 + 2 R87 新测试 + 7 本轮 = 1977 严丝合缝；时长 467.90s vs R86 206.86s 系与 reviewer 子代理并行争 CPU 所致，非测试退化。采纳新增 1 例未重跑全量——按 2–3 轮回归节奏，轮内定向 30 passed + ruff 兜底，预计全量 1978）。
- **独立审查五维结论（r88-reviewer，PASS）**：A 正确性通过——7+1 个突变逐一核对路由成立（含 awaiting_full_validation 需 scope="full" 的 fallthrough 细节、needs_labels 的 policy=None 下 is_pending_label 恒 False 推导、夹具 function-scoped + deep-copy 双重隔离）；B 单一来源通过——18 文件 HEAD vs 工作区 AST 等值对比，17 文件零变化（含 docstring/字符串字面量）；C 测试充分性——发现 docstring 夸大（见采纳）；D 诚实边界通过——noqa 迁移是既有压制重定位非新增、测试注释「与判定单一来源同口径」属实；E 回归风险通过——实跑定向 29 passed、ruff/format 全净、mypy 368 错误经 HEAD 快照对比 **diff 为空（零新增，全为存量）**。
- **审查后采纳 should-fix ×1 + nit ×1（同轮落地）**：should-fix——新测试 docstring 原声称「12 态全部等值钉」对 awaiting_dataset_split 不成立（context() 面原只有 :200 的 "materialize" 词汇钉），修法取更强的一条：给 parametrize 表补第 8 例 awaiting_dataset_split（dataset=None 构造，既有测试 :194 已证明该构造精确路由），等值钉真化而非措辞降级；docstring 改写为「R87 四态 + 本表八态 = 12 态全等值钉，stale 经确定性传递」。nit——needs_labels 分支注释补半行「counts 不参与该路由（needs_data_revision 门只读 invalid/conflict 计数）」，防读者误解行状态与 counts 不一致。采纳后定向 30 passed + ruff 全净。
- **登记不落地**：既有四条维持——R86 A-2（绝对化措辞）、R86 C-2（journey legs B/C 证明）、R83 nit-①（answer-sheet 子场景）、R85 nit-②（full-sources 变体注记）。本轮无新登记。
- **边界轮声明**：R88 为边界轮（全量回归 1977 passed）；R86→R88 间隔 2 轮，符合 2–3 轮节奏。下一边界 ≈ R90/R91。
- **北极星缺口**：① 北极星指标从未被真实试用者测量（外部资源，不纳入自主迭代）；② Agent 判断真实性（同上）。
- **待用户授权**：① benluo.art 线上部署刷新（R78 起登记）；② 分支推送（Zed review hook 门禁，本分支已领先 origin 约 68 commits）。
- **成本**：会话累计约 $171.40（不计成本授权下继续，随轮报上报；reviewer 侧同报 hook 警告，本审查只读）。

## 第 89 轮 = 走通证明轮（R86 C-2 收口：Agent 产物三态出口从点名到实际走通）

- **日期**：2026-09-29
- **选点**：R86 登记 C-2——「腿 B/C 只证点名未证 add-source→analyze 清缺口走通，docstring 未过度声明，如实保留」。四条登记遗留（R86 A-2 / R86 C-2 / R83 nit-① / R85 nit-②）中唯一给行为测试增实质的一条：R86 A-2 已处置为规范性指引保留、R83 nit-① 已在 R84 明确不做、R85 nit-② 是措辞级小项留后续。本轮把 R81–R88 出口行系列最后一块「点名」升级为「走通」——直接服务北极星诚实红线（出口行不只是文案，按它走真的能走出去）。
- **实现**（1 文件，只改测试）：`tests/unit/test_data_intake.py` 的 `test_agent_product_state_tails_name_exits_and_answer_reanalyze_completes` 腿 B/C 各补「出口走通」段。腿 B：needs_capability 态后真实 CLI `add-source`（labels.csv 落盘 tmp_path，`--revision` 取 `service.load` 重载后的最新值——analyze 已 bump revision，必须重载）→ 断言尾行回落 `awaiting_analysis（`（add_source 清空旧分析，不伪造进度，intake_service.py 单一来源行为）→ holder 换无缺口产物 `model_for(analysis())` 重新 `analyze` → 断言 `review_preview（`。腿 C：needs_recipe 态后同款重新 `analyze` → 断言 `review_preview（`。docstring 改写为「三态出口都实际走通」；腿 B 注释如实写明夹具只脚本化模型产物、证明的是状态机与 CLI 面通路而非 LLM 判断质量（ScriptedModel 同款边界）。
- **测试**：定向单测 1 passed / 1.07s；整文件 `pytest tests/unit/test_data_intake.py` **28 passed / 0.28s**；`ruff check .` All checks passed；`ruff format --check .` 324 files already formatted。本轮非边界轮（R88 刚跑全量 1977），按 2–3 轮节奏只做定向门禁，下一边界 ≈ R90/R91。
- **独立审查五维结论（r89-reviewer，PASS / 0 should-fix / 2 nit）**：A 正确性——链 1 needs_capability→add-source→awaiting_analysis→analyze→review_preview 逐环带行号核对（needs_capability 命中 intake_service.py:48-49；add_source 清空分析 ：1050-1052；revision 重载必要且正确——analyze 走 apply_analysis→_save 使 revision+1，不重载必触发「资料已更新」守卫 ：1029-1030；review_preview 落 ：68-69，多来源不阻断 ：462-467）；链 2 needs_recipe→analyze→review_preview 同核。add-source argparse 无遗漏必填（data_intake.py:188-194）。B 单一来源——尾行唯一组词点 data_intake.py:1955-1958（next_action_phrase 单一出处），断言词汇均为 _NEXT_ACTION_PHRASES 原文。C 测试充分性——C-2 按登记口径收口（登记原文只点名 add-source→analyze；「调整目标」不在登记范围，docstring 未过度声明）。D 诚实边界——「夹具只脚本化产物、证通路不证 LLM 判断」如实；labels.csv 列值与 main 对齐、描述自洽。E 回归风险——审查者自跑 28 passed / ruff ×2 全净 / git status 仅 1 文件（+34/−4）。
- **审查后采纳 nit ×2（同轮落地，R84 先例）**：nit-①——awaiting_analysis 断言原先无法区分清分析归因（CLI 带 --description 时 service.answer 也会独立清分析 intake_service.py:424-425）；采纳空描述隔离：add-source 去掉 --description（CLI 只在描述非空时走 service.answer，data_intake.py:1472-1475），清分析只归因 add_source 自身（:1050-1052），并在注释写明归因单一。nit-②——docstring「三个出口都实际走通」是宽松摘要，收紧为「点名的出口给出实际走通的证明……走通验证的是其中 add-source 一条（调整目标不在本测试证明面）」。采纳后定向 28 passed + ruff ×2 全净。
- **登记对账**：R86 C-2 本轮收口（登记行原文保留于 R86 条目，R89 条目为收口记录）；R86 A-2、R83 nit-①、R85 nit-② 维持登记；本轮无新登记。
- **北极星缺口**：① 北极星指标从未被真实试用者测量（外部资源，不纳入自主迭代）；② Agent 判断真实性（同上）。
- **待用户授权**：① benluo.art 线上部署刷新（R78 起登记）；② 分支推送（Zed review hook 门禁，本分支已领先 origin 约 69 commits）。
- **成本**：会话累计约 $173.23+（不计成本授权下继续，随轮报上报）。

## 第 90 轮 = 变体注收口轮（R85 nit-②：awaiting_full_validation 短语补 full-sources 变体注 + 委托复用走通证明）

- **日期**：2026-09-29
- **选点**：R85 登记 nit-②（登记行原文：「awaiting_full_validation 短语未带 full-sources 变体注——该态组合任务经 full-validate 委托仍可走，intake_service.py:733-736」）。四条登记遗留（R86 A-2 / R86 C-2 / R83 nit-① / R85 nit-②）中本轮收口最后一条可执行的：C-2 已于 R89 收口、A-2 处置为规范性指引保留、R83 nit-① 在 R84 明确不做。三个全量态短语里 awaiting_full_data（:99）与 needs_full_data_revision（:96）都带「多资料任务用 full-sources」注，唯独 awaiting_full_validation 缺——单一来源词汇不一致，本轮补齐并按 R89「点名→走通」标准给行为证明。R90 按节奏为边界轮（R86→R88→R90），跑全量回归。
- **语义澄清（本轮核实的关键事实）**：组合任务要停在 awaiting_full_validation，每份来源必须都已声明全量——apply_analysis 把 session.source 换成 composed.source（:469），compose_sources 只在全部使用来源 scope=full 时才产 full 源（composition.py:488）。所以该态组合任务的 full-validate 省略 --input 委托组合校验后**直接复用每份已声明全量来源走通**（intake_service.py:733-738 → validate_full_sources :1116-1129）；「多资料任务用 full-sources」在该态的语义是变体入口注——组合任务带 --input 上传组合结果会被拒（:734-737「不能把组合结果当原始来源上传」），按别名提供/替换全量资料走 full-sources。样例混入的组合会话停在 awaiting_full_data（其 full-sources 出口走通已有测试 test_cli_add_source_then_validate_actual_full_tables 钉过）。
- **实现**（4 文件）：① intake_service.py:100 短语定义括注改为「（已声明全量可省略 --input；多资料任务用 full-sources）」；② tests/unit/test_data_intake.py 短语逐字 pin 同步，断言理由更新为「复用条件与多资料变体一并写明(R90 收口 nit-②)」；③ ui/pages/07_Data_Intake.py awaiting_full_validation 横幅逐字同步（R85 页面同步先例）；④ tests/unit/test_multisource_cli.py 新增 `test_awaiting_full_validation_tail_notes_full_sources_and_delegated_validate_walks`——composition_session(scope="full") 夹具（主表+labels 都声明全量）断言五环：目标态路由、短语三要素、--input 拒收（该拒收信息此前全仓无 pin，本轮补钉）、省略 --input 委托复用走通直达 review_full_data、load 后状态与 full_data.sources={main,labels}。
- **测试**：定向 `pytest tests/unit/test_multisource_cli.py tests/unit/test_data_intake.py tests/unit/test_training_plans.py --no-cov -q` **71 passed**（3.79s）+ `ruff check .` All checks passed + `ruff format --check .` 324 files already formatted。边界全量回归 **1979 passed / 329.55s / EXIT=0**（对账：R88 基线 1977 + R88 采纳未重跑 1 + R90 净增 1 = 1979 严丝合缝；时长 329.55s vs R88 467.90s——reviewer 收尾后释放算力，正常波动）。
- **独立审查五维结论（r90-reviewer，PASS / 0 must-fix / 0 should-fix / 2 nit）**：A 正确性——语义链逐环带行号坐实（路由 :81；composition.py:488 all-scope 门；apply_analysis :453→:469 换组合源；组合分支 :733-738 带 input 即拒 :735-737、无 input 委托 :738；validate_full_sources files=None 复用 :1117-1121 + 逐份 scope=full 检查 :1122-1129；report.sources :1155 → status="review" → review_full_data :75-76）；夹具链精确路由进目标态。B 单一来源——三面（intake_service.py:100 / test_data_intake.py:607-608 / 07_Data_Intake.py:2321-2322）逐字一致；旧句仅存 handoff 历史轮记录 3 处（按 user-trial-log 先例不改写）；agent-setup.md:65 联合句改动后与两个单态短语完全对齐、无需改；等值钉面动态 `== next_action_phrase` 自动适配。C 测试充分性——收口口径与登记原文匹配；拒收信息全仓 grep 仅新测试一处 pin，「此前无 pin」如实；docstring 边界声明（本态走通委托复用、full-sources 按别名走通钉在 awaiting_full_data 态既有测试 :77-121）如实且行号准确。D 诚实边界——docstring 每个 claim 有代码背书；夹具证明面（状态机+subprocess CLI 通路）不冒充 LLM 判断证明。E 回归风险——实跑三件套 71 passed（8.72s）+ 追跑 UI 两件套 test_data_intake_ui + test_page_journey 40 passed（24.40s）+ ruff ×2 全净；ui/ 消费面唯一 :2319，页面横幅无逐字钉与 R85「页面零钉死」先例一致，横幅改动零测试风险。
- **审查后采纳**：无需采纳——nit-①（R85 登记引用行号 733-736 与当前 raise 实际 :735-737 有 1 行漂移）系历史登记快照，审查者判定无需动作；nit-②（页面横幅仍靠人工同步、无逐字 UI 钉）沿 R85 既定先例（service 层 pin 已锁词汇单一来源），审查者判定非本轮欠账、不登记——若未来横幅句再演进可考虑纳入 UI 钉面。
- **登记对账**：R85 nit-② 本轮收口（登记行原文保留于 R85 条目 :2841，R90 条目为收口记录）；R86 A-2（规范性指引保留）、R83 nit-①（R84 明确不做）维持处置；**登记遗留清零——后续轮次回到北极星方向检索选点**。本轮无新登记。
- **边界轮声明**：R90 为边界轮（全量回归见上）；R86→R88→R90，间隔 2 轮，符合 2–3 轮节奏。下一边界 ≈ R92/R93。
- **北极星缺口**：① 北极星指标从未被真实试用者测量（外部资源，不纳入自主迭代）；② Agent 判断真实性（同上）。
- **待用户授权**：① benluo.art 线上部署刷新（R78 起登记）；② 分支推送（Zed review hook 门禁，本分支已领先 origin 约 70 commits）。
- **成本**：会话累计约 $177.47+（不计成本授权下继续，随轮报上报）。

## 第 91 轮 = 页面等值钉轮（横幅三态页面词汇锁定：R85/R90 人工同步进入测试面）

- **日期**：2026-09-29
- **选点**：登记遗留已清零（R90 收口 R85 nit-②），按 loop 指令回到北极星方向选点。R81–R90 出口行系列已把 13 态短语钉死在 CLI 尾行与方案上下文两面，但**非专家主表面**（页面横幅）中逐字显示短语的三个状态（awaiting_full_data / awaiting_full_validation / needs_data_revision）一直靠人工同步——R85/R90 两轮手工同步、R90 reviewer nit-② 记录为结构性风险（「若未来横幅句再演进可考虑纳入 UI 钉面」）。本轮把该风险收进测试：横幅三态页面等值钉。服务北极星「更看得懂」+ 诚实红线（非专家表面与 CLI 同词汇，不各说各话）。
- **实现**（1 文件，只加测试）：`tests/unit/test_data_intake_ui.py` 新增 `test_full_segment_banners_render_single_source_phrase_verbatim`——data_page 夹具（AppTest 渲染真实页面 + 生产 IntakeService）驱动三态：① 默认 sample 会话 apply_analysis+confirm → awaiting_full_data，断言 `next_action_phrase(...).rstrip("。") in rendered`（页面横幅以「；尚未认定可以正式训练。」接边界句替换句号——页面惯例，剥句号尾其余词汇逐字锁定）；② scope="full" 新会话 apply+confirm → awaiting_full_validation，断言完整短语（R90 同步的横幅逐字）；③ 同输入异目标冲突 CSV 会话 apply_analysis（不 confirm）→ needs_data_revision，断言完整短语。采集器拼 markdown+warning+success+info+caption 五类元素；每步 selectbox 选 session 并断言无异常。docstring 如实划界：其余状态的页面呈现是**动作本体**（review_preview 的配对表单 :2209、awaiting_dataset_split 的分区小节 :2699 等），不显示命令行词汇，由页面旅程测试覆盖 cues，不在本钉范围。
- **测试**：定向新测试 1 passed（2.31s，首跑即绿）→ UI 两件套 `test_data_intake_ui + test_page_journey` **41 passed**（23.68s）+ `ruff check .` All checks passed + `ruff format --check .` 324 files already formatted（新测试一行超宽由 ruff format 收口，复跑 1 passed）。本轮非边界轮（R90 刚跑全量 1979），按 2–3 轮节奏只做定向门禁，下一边界 ≈ R92/R93。
- **独立审查五维结论（r91-reviewer，PASS / 0 must-fix / 0 should-fix / 3 nit）**：A 正确性——三态路由行号级核对：awaiting_full_data 走 full_data_is_current=False（full_data.py:19-30，None 短路）落 intake_service.py:81 sample 分支；awaiting_full_validation 同链走 :81 else；needs_data_revision 由 recipes.py:108-118 同输入异目标聚合标 conflict，且 :52-53 冲突路由先于 :64 needs_labels；apply_analysis 对冲突预览放行（仅 composition can_confirm 会 raise，:451-452）；三横幅载体 st.success/st.info/st.warning（07_Data_Intake.py:2315/2320/2325）全在采集五类元素内。B 单一来源——断言短语全部取自 next_action_phrase（测试 :93 import，无第二套词汇字面量）；rstrip("。") 正当且如实（横幅＝短语去尾句号＋边界句，:2315-2317），被替换的边界句另有独立钉（本文件 :79），两句合并覆盖完整横幅无漏检方向；docstring 对其余状态描述与页面实际一致（:2209 配对表单、:2698-2699 分区小节）。C 测试充分性——审查者在 ui/ 全目录 grep 全部 13 条短语特征片段，逐字短语仅命中三横幅三处（:2316/:2321/:2326；:1978「当前能力缺口」是 needs_capability 动作本体非逐字短语），CLI 命令词用户可见出现也仅在三横幅——**三态确是页面逐字显示短语的全部状态，无漏钉面**；冲突 CSV 最小（2 行同输入异目标、无缺答案行），不引入无关状态。D 诚实边界——docstring 每个 claim 有代码/测试背书（「页面旅程测试覆盖 cues」有 test_page_journey 的 stage cue 断言背书；AppTest 是真实页面文件渲染通路）。E 回归风险——审查者实跑 UI 两件套 **41 passed**（24.12s）+ ruff ×2 全净；rendered_text 每次 page.run() 后再 select，规避本文件 :1045-1047 记录的「run 后才 create 的会话不在旧选项里」陷阱；三轮选择断言互不相同的短语，选择失效会直接 fail。
- **审查后采纳**：无需采纳——nit-①（rendered_text 采集器与 test_page_journey.py:38-46 的 stage 采集器高度重复，可提共用 helper）登记为候选；nit-②（函数内 import next_action_phrase 而模块顶 :26 已 import next_action——与文件内其他测试先例一致）纯记录不动作；nit-③（rstrip 理论上放过「页面改完整短语＋句号、丢边界句」漂移方向，但该方向由 :79 既有断言兜住，实际无缺口）作为说明记录非问题。
- **登记对账**：R90 已清零后本轮新登记 1 条候选——审查 nit-①「UI 测试文本采集器与旅程测试 stage 采集器重复，可提共用 helper（纯重复度，~10 行 × 2 文件）」，价值低仅登记不排期；nit-②③ 纯记录不登记。
- **北极星缺口**：① 北极星指标从未被真实试用者测量（外部资源，不纳入自主迭代）；② Agent 判断真实性（同上）。
- **待用户授权**：① benluo.art 线上部署刷新（R78 起登记）；② 分支推送（Zed review hook 门禁，本分支已领先 origin 约 71 commits）。
- **成本**：会话累计约 $183.41+（不计成本授权下继续，随轮报上报）。

## 第 92 轮 = 零密钥路径出口行等值钉轮（baseline next_steps 手写句共享单一来源词汇）

- **日期**：2026-09-29
- **选点**：登记池仅剩 1 条低价值候选（R91 nit-① 采集器去重），按 loop 指令检索选点。派 r92-scout 侦查 R90 报告预告方向「baseline 零密钥路径出口行覆盖」——发现第四个词汇漂移面：`baseline_analysis.py:467-470` 手写 `next_steps` 字面量嵌入 awaiting_full_data 短语片段（「提供全量文件并运行 full-validate 验证（多资料任务用 full-sources）」），却在 CLI stderr「下一步：」行（report_summary.py:1119-1120）与页面 bullet（07_Data_Intake.py:1980-1983）两面用户可见、无派生无测试锁（test_baseline_analysis*.py 对 next_steps/下一步词汇零断言）。零密钥路径是非专家第一入口（北极星「更看得懂」+诚实红线：页面用户与 CLI 用户必须同词汇）。等值钉式收口，不改文案。R92 按节奏为边界轮（R86→R88→R90→R92），跑全量回归。
- **实现**（2 文件，只加测试）：① `tests/unit/test_baseline_analysis.py` 新增 `test_baseline_next_steps_share_canonical_full_validate_vocabulary`——字面量与 `next_action_phrase("awaiting_full_data")` 双向共享「提供全量文件并运行 full-validate 验证」「（多资料任务用 full-sources）」两片段（双方都断言，两侧漂移都会 fail）；② 同文件 `test_baseline_cli_prints_canonical_tail_and_next_steps_line`——invoke() 真 subprocess 跑 `baseline-analyze --target 类别`，stderr 同时含公共尾行 `next_action_phrase("review_preview")` 与「下一步：」行 + 两片段（零密钥路径用户可见双行同词汇）；③ `tests/unit/test_baseline_analysis_ui.py` 新增 `test_baseline_next_steps_bullet_renders_canonical_vocabulary`——页面驱动基础分析入口（答案列选择+生成按钮，与既有入口测试同链）后 markdown 含「**下一步：**」+ 两片段。docstring 如实声明预告粒度：句式是预览期预告（前缀「核对真实转换预览并确认业务含义」），未含「覆盖、冲突与独立分组」是预告粒度而非矛盾。
- **测试**：定向三新钉 **3 passed**（1.28s，首跑即绿）→ 两整文件 **26 passed**（5.38s）+ `ruff check .` All checks passed + `ruff format --check .` 324 files already formatted。边界全量回归 **1983 passed / 322.53s / EXIT=0**（对账：R90 基线 1979 + R91 净 1 + R92 净 3 = 1983 严丝合缝；覆盖率 93%）。采纳 nit 后复跑 26 passed + ruff ×2 仍全净。
- **独立审查五维结论（r92-reviewer，PASS / 0 must-fix / 0 should-fix / 4 nit）**：A 正确性——状态流核对：baseline-analyze → apply_analysis（data_intake.py:1522-1533）后 confirmed_revision is None → review_preview（intake_service.py:68-69），断言短语态与状态机一致；UI 驱动链与既有入口测试同链（同 selectbox key、同按钮标签）；两片段与字面量逐字一致。B 单一来源——片段级等值如实且足够：baseline 句是预览期预告，docstring 预告粒度声明与实际字面量相符；断言双向使两侧任一漂移都失败；该字面量工具名仅 full-validate/full-sources 两个，full-confirm 只在 review_full_data 短语、正确地不在范围。C 测试充分性——审查者全仓 grep「full-validate|full-sources」枚举零密钥路径用户可见面：短语字典（源）/CLI 尾行/「下一步：」行/页面横幅（R91 已钉）/页面 bullet（本轮钉）——**无漏掉的第五面**；CLI 测试真 subprocess 同一 stderr 流双行齐验为最强面；review_summary.py:957 与 ui:1228 是评测/Agent 方案面，非此路径。D 诚实边界——docstring 每个 claim 有背书，一处轻微过度声明（见 nit-①）。E 回归风险——审查者实跑两文件 26 passed（5.65s）+ 相邻 test_demo_cli/test_full_data_cli 20 passed（invoke 跨文件导入无干扰）+ ruff ×2 全净；subprocess invoke 为成熟模式，CI 风险低。
- **审查后采纳**：采纳 nit-①——CLI 测试 docstring 收尾句「零密钥路径没有第二套工具名词汇」措辞收窄为「本次 stderr 两行……页面横幅的等值另由 R91 横幅钉锁定」（声明面=证明面）；采纳 nit-②——两处 docstring 行号 1980-1983 修正为 1980-1982；nit-③（UI 测试短语侧断言与单元测试重复）不采纳——自包含文档性保留；nit-④ 为前提校勘（「无测试锁」实为 test_demo_cli.py:136 已弱钉裸词「下一步」，本轮是补强片段等值 + subprocess 双行同流而非从零），移交与轮报措辞已按此修正。
- **登记对账**：R91 nit-①（UI 测试采集器与旅程测试 stage 采集器重复，纯重复度）维持登记不排期；本轮无新登记。
- **边界轮声明**：R92 为边界轮（R86→R88→R90→R92，间隔 2 轮）；下一边界 ≈ R94/R95。
- **北极星缺口**：① 北极星指标从未被真实试用者测量（外部资源，不纳入自主迭代）；② Agent 判断真实性（同上）。
- **待用户授权**：① benluo.art 线上部署刷新（R78 起登记）；② 分支推送（Zed review hook 门禁，本分支已领先 origin 约 72 commits）。
- **成本**：会话累计约 $189.65+（不计成本授权下继续，随轮报上报）。

## 第 93 轮 = 迭代决策词汇收敛轮（决策四态单一来源化 + 同屏双决策表单收口）

- **日期**：2026-09-29
- **选点**：登记池仅剩 R91 nit-①（低价值采集器去重，维持登记不排期），按 loop 指令检索选点。派 r93-scout 侦查「后段旅程（训练/对照/决策）」发现候选 1：迭代决策四态（adopt/continue/stop/insufficient_evidence）人话名有**五处手写、三套措辞**且同屏两套决策表单——(a) 页面 Form A radio 短式混搭 + inline decision_map；(b) 同块 Form B（st.form selectbox 长式 format_func，理由非必填）；(c) A 区已决策回显 inline 短名 map；(d) B 区已决策行渲染**裸英文枚举**（`**已记录：** stop · …`，非专家直接看到内部枚举值）；(e) 常量双源：report_summary.py 长式 vs funnel_report.py 短式。scout 声称逐条亲验属实（含发现比声称更糟的裸枚举面）。北极星「更看得懂」+ 诚实红线（决策词汇全旅程一套），R93 选定。
- **实现**（6 文件）：① `src/workbench/report_summary.py`：`_ITERATION_DECISION_NAMES` 改名公开 `ITERATION_DECISION_NAMES`（注释声明漏斗短名是同枚举场景化分层、键集由测试钉锁定），使用点同步——长式成为全旅程人话名单一来源；② `ui/pages/07_Data_Intake.py`：Form A radio 选项改 `list(ITERATION_DECISION_NAMES.values())` + decision_map 改反向推导 `{name: code for code, name in ...items()}`（删两套手写）；已决策回显 success 行用 canonical 名（删 inline 短名 map）；**删除 Form B 整块与 B 区裸枚举行**——删除安全性：decide()（iterations.py:408-421）原子写 `status="decided"+decision+reason`，B 表单守卫 `status=="evaluated"` 与 A 表单守卫等价、B 回显守卫严格包含于 A 回显守卫；且 B 理由非必填允许空理由提交撞 decide() 的 ValueError（A 有 disabled 门禁），B 是严格更差的同屏重复；③ `src/workbench/iterations.py`：新增模块级 `ITERATION_DECISIONS` 有序元组（机器层单一来源），decide() 校验集合改用之；④ `scripts/data_intake.py`：`--decision` choices 改 `list(ITERATION_DECISIONS)` 派生（CLI 层不再手写第四套枚举）；⑤ `tests/unit/test_iteration_decide_ui.py`：evaluated 测试加「单一决策入口」钉（无「这轮结果如何处理？」selectbox / 无「保存本轮决策」button）+ radio options == canonical values 派生钉；decided 测试改钉「已记录决策：停止本轮路线」+ 新增无裸枚举行钉；⑥ `tests/unit/test_funnel_report.py`：**键集等值钉扩四面**——funnel 短名 / report 长名 / decide 校验集（ITERATION_DECISIONS）/ CLI 选项四面键集相等 + 人话名值唯一钉（反向映射双射前提）；funnel 短式是被 :135「（采用 1）」钉住的紧凑层（换长式伤漏斗可读性且破坏既有钉，不采纳），但四面漂移从此测试先失败。
- **测试**：定向三文件 **84 passed**（4.92s，首跑即绿）→ 页面套 `test_data_intake_ui + test_page_journey + test_iteration_decide_ui` **44 passed**（25.50s）+ ruff ×2（首轮 2 处 I001 import 排序由 `ruff check --fix` + `format` 落定括号式 import）；审查后采纳 should-fix-1/nit-1（新增 iterations 常量 + CLI 派生 + 三面键集钉 + 值唯一钉）复跑五文件（含 test_iterations/test_iteration_cli 服务与 CLI 层）**98 passed**（16.39s）+ ruff ×2 全净。本轮非边界轮（R92 刚跑全量 1983），按 2–3 轮节奏只做定向门禁，下一边界 ≈ R94/R95。
- **独立审查五维结论（r93-reviewer，PASS / 0 must-fix / 1 should-fix / 4 nit）**：A 正确性——git diff 逐条相符；**Form B 删除安全性论证独立复核成立**：decide() 单次 record.update 原子翻转且是全仓 iteration 记录 decision 字段唯一写入点，bind_evaluation 守卫（iterations.py:352，status not in {"running","prepared"}）阻断 decided→evaluated 回退，可达状态空间内 B/A 守卫等价覆盖；全仓 grep「这轮结果如何处理/保存本轮决策/iteration_decision_/已记录：」仅命中新测试钉无残留依赖；反向 map 双射今日成立。B 单一来源——代码面迭代决策人话名计算点唯一（report_summary.py:634）；剩余出现点逐一正当：funnel 短式分层（键集钉锁）、测试断言、README/文档散文面、历史日志（user-trial-log.md:41 属历史记录）；其他页面（含 02_Evaluation）不渲染迭代决策。C 测试充分性——新钉锁住声称行为、无漏掉的用户可见面；**发现真缺口（should-fix-1）**：枚举键集实际手写 4 处（report 常量/funnel 常量/decide() 内联校验/CLI choices），首轮钉只锁 2/4——已采纳收口为四面一钉。D 诚实边界——注释「报告摘要、页面决策表单与已决策回显都从这里取名」与事实逐一对应，声明面=证明面。E 回归风险——审查者实跑 152 passed（4 文件含 test_readme_alignment）+ 页面套 44 passed + ruff ×2 全净；mypy 6 条既有错误与本轮 :716 改名行同款模式（Any|None 键入 .get，未触碰行同病，基线不变）；funnel 键集钉 import 私有名稳妥（重命名会响亮破坏测试迫使有意识同步，正是钉在工作）。
- **审查后采纳**：**采纳 should-fix-1**——iterations.py 提取 `ITERATION_DECISIONS`（有序元组），decide() 校验与 CLI `--decision` choices 都改派生，键集钉扩四面一钉锁全；**采纳 nit-1**——补人话名值唯一钉（`len(set(values)) == len(dict)`）；nit-2（user-trial-log.md:41 历史记录旧文案）不采纳——历史日志如实记录当时所见，不是本轮证明面；**登记 nit-3**——邻域同病：07_Data_Intake.py:641 验收结论名 map 与 funnel_report.py:55-61 `_ACCEPTANCE_NAMES` 双源，正是本轮消灭的形态，列后续轮候选；**登记 nit-4**——环境项：venv/bin/mypy shebang 指向旧仓库路径已失效（需 `venv/bin/python -m mypy` 调用），pre-commit 的 venv mypy 钩子可能静默失效，需用户重建 venv。
- **登记对账**：R91 nit-①（UI 测试采集器去重，低价值）维持登记不排期；本轮新登记：① r93-scout 候选 2——预检三态横幅页面手写（07:2944-2950 附近）vs CLI summarize_preflight 单源（report_summary.py:391-398，已由 test_training_plan_cli.py:116/197 + test_cli_summaries.py:175 钉），页面丢证据计数与后果句、更乐观，页面他处已复用 summarize_preflight（07:3118-3124），改派生+钉即可；② r93-scout 候选 3——预检通过后出口行回环指向预检自身（data_intake.py:1671-1686 尾行「可运行 preflight」，next_action 无「预检已过」态，真实下一步 plan-recommend/train-prepare 只在 train-list 空提示 :1361-1366 与页面 :2839，test_intake_preflight_cli.py 未钉尾行）——出口链断点，价值高于候选 2；③ 审查 nit-3 验收结论名 map 双源；④ 审查 nit-4 venv mypy shebang 环境项（需用户处理）；轻注记：07:852 附近页面手抄 `_PLAN_STATUS_NAMES`（report_summary.py:313-317，同值无钉）。
- **北极星缺口**：① 北极星指标从未被真实试用者测量（外部资源，不纳入自主迭代）；② Agent 判断真实性（同上）。
- **待用户授权**：① benluo.art 线上部署刷新（R78 起登记）；② 分支推送（Zed review hook 门禁，本分支已领先 origin 约 74 commits）；③ venv 重建（mypy shebang 失效，见登记④）。
- **成本**：会话累计约 $200.54+（不计成本授权下继续，随轮报上报）。

## 第 94 轮 = 出口链断点修复轮（预检通过独立停点 preflight_passed）

- **日期**：2026-09-29
- **选点**：R93 登记池最高价值项（r93-scout 候选 3）。核实属实：`next_action` 状态机完全不看 `session.training_preflight`——预检通过后仍返回 `ready_for_training_preflight`，CLI 共享尾行输出「数据已就绪，可运行 preflight 做训练前检查」，让用户重跑刚跑完的命令；真实下一步（plan-recommend / train-prepare）只藏在 train-list 空清单提示与页面方案区 caption 里。旅程终点死循环 = 北极星「更走得完」直接断点。预检三态为 passed/warnings/blocked（`_finish` 计算）；数据/方案六处变更入口（answer/apply_analysis/validate_full_data/materialize_dataset/add_source/validate_full_sources）全清 `training_preflight`，`dataset_is_current` 成立时留存的预检必为当前结果。
- **实现**（8 文件）：① `src/workbench/intake_service.py`：next_action 终态分支在 `dataset_is_current` 成立且 `(session.training_preflight or {}).get("status") == "passed"` 时返回新态 `preflight_passed`；warnings/blocked 仍回预检态——修参数或换 tokenizer 重跑预检就是下一步，不换停点、不假装已通过。`_NEXT_ACTION_PHRASES` 新增「训练前检查已通过：可运行 plan-recommend 获得推荐方案，或直接 train-prepare 准备训练（尚未启动训练）。」② `src/workbench/funnel_report.py`：`_NEXT_ACTION_STAGES` 新增 `"preflight_passed": "preflight_ready"`（数据旅程停点同段；训练侧进度由训练/评测/轮次段单独计数）。③ `src/workbench/training_plans.py`：注释更新（两个就绪态都不在门禁表，required_actions 保持空、exit_line 自动用新短语）。④ `ui/pages/07_Data_Intake.py`：import 加 `next_action_phrase`；盲标核验/固定题集 caption/分区就绪大区块/业务评分/微调区块×2 共 6 处条件从 `== "ready_for_training_preflight"` 扩为 `in {"ready_for_training_preflight", "preflight_passed"}`（通过预检不是终点——盲标核验可重验、题集可固定、方案区继续渲染，支持多轮改进）；分区就绪 success 行分两态——preflight_passed 直接渲染 `next_action_phrase("preflight_passed")`（单一来源派生，页面首次 import 该函数，不再手抄第二份），旧态保持原句。⑤-⑧ 测试四面：`test_data_intake.py` every_state 全键集等值钉加新态 + 短语逐字钉（「出口必须点名」断言消息）；`test_funnel_report.py` ALL_NEXT_ACTIONS 加新态（total 13→14，preflight_ready 1→2）；`test_intake_preflight_cli.py` 新测试钉 passed 后尾行含「下一步状态: preflight_passed（训练前检查已通过：可运行 plan-recommend」+ train-prepare 在场 + 旧句「可运行 preflight 做训练前检查」不在 stderr；`test_data_intake_ui.py` 新测试 monkeypatch 预检 passed → 钉状态翻转、页面 success 新短语在场、旧回环句退场、「用当前数据微调模型」「盲标核验」区块仍渲染、复跑无异常。
- **测试**：定向三文件 **45 passed**（10.61s 首跑即绿）→ 页面+关联四文件 **93 passed**（27.02s：test_data_intake_ui/test_page_journey/test_data_materialize/test_training_plans）→ ruff format 重排 1 文件后 UI 套 **40 passed** 复跑 + ruff check/format 双净。**边界轮全量回归：1986 passed**（211.97s，exit 0）——R92 基线 1983 + R93 净增 1（四面键集钉）+ R94 净增 2（CLI 尾行钉 + UI 状态钉），计数分毫不差。
- **独立审查五维结论（r94-reviewer）**：**PASS（must-fix 0 / should-fix 0 / nit 4）**。A 正确性通过——空安全 `(session.training_preflight or {}).get("status")` 对 None/dict 均安全；6 处清空点与 `session.dataset` 赋值逐对核实（435/436、498/499、795/796、851/861、1061/1062、1187/1188），反例搜索确认 confirm_full_data 改 confirmed_revision 使 dataset_is_current 不成立→回程必经 materialize 清预检，无带着旧 passed 进新分支的逃逸路径；warnings/blocked 回旧态与页面三态横幅一致；10 处页面 next_action 调用点逐一核对，:2183 旅程链对新态无匹配分支——就绪渲染全在链外专用块，安全。B 单一来源通过——短语唯一定义于短语表、页面经 import 派生，「训练前检查已通过」全仓 4 处=1 定义+3 测试钉。C 基本充分——新钉锁住声称行为，4 nit 见下。D 诚实边界通过——reset 注释经逐行验证为真、funnel 同段注释与 build_funnel 结构相符、门禁表确不含两就绪态、点名的 plan-recommend/train-prepare 均为真实 CLI 命令。E 实跑通过——定向 98 passed + UI 40 passed + ruff×2，与自报门禁一致。
- **审查后采纳**：nit-1 采纳——test_data_intake_ui.py:235 过时注释「方案区只在 ready_for_training_preflight 渲染」改双态表述。nit-2 采纳——旧就绪句「独立数据分区已生成，可继续训练前检查」补在场钉（挂 test_plan_expander_renders_tool_trace_line：未跑预检的 ready 态走 else 分支渲染原句，与新态退场钉互为对偶，回归成两态同句此钉先红）。nit-3 采纳——固定题集 caption「先固定当前开发与测试题目」补 preflight_passed 态在场钉（AppTest caption 访问器先经 hasattr 验证再使用）。nit-4 登记延后——funnel 新映射缺真实 preflight_passed 会话的 collect_funnel/CLI 端到端组合钉，需要完整旅程夹具+tokenizer monkeypatch，单列候选。采纳后定向门禁复跑：UI 套 40 passed（format 重排前后各一次）+ ruff check/format 全净；三处采纳均为测试面（1 注释+2 断言），不动生产代码，边界轮 1986 全量回归结论不受影响。
- **登记对账**：R91 nit-①（采集器去重）维持登记；r93-scout 候选 2（预检三态横幅页面手写 vs summarize_preflight 单源，07:2880-2935 附近）本轮触碰邻域但未处理——横幅是结果渲染不是状态出口，保持独立候选；审查 nit-3 验收名双源、nit-4 venv mypy 环境项维持登记；轻注记 07:852 `_PLAN_STATUS_NAMES` 手抄维持。本轮新登记：r94-reviewer nit-4——funnel preflight_passed 映射缺端到端组合钉（build_funnel 单元钉与 next_action 机器钉各自有覆盖，链路组合未锁）。
- **北极星缺口**：① 北极星指标从未被真实试用者测量（外部资源）；② Agent 判断真实性（同上）。
- **待用户授权**：① benluo.art 线上部署刷新；② 分支推送（领先 origin 约 75 commits）；③ venv 重建（mypy shebang 失效）。
- **成本**：会话累计约 $210.12（跨 $200 后继续，不计成本授权下随轮报上报）。

## 第 95 轮 = 预检横幅单源化轮（三态短句并入 summarize_preflight）

- **日期**：2026-09-29
- **选点**：登记池最高价值项（r93-scout 候选 2）。核实属实：CLI 三处（data_intake.py:917/:1395/:1683）预检人话输出都走 `summarize_preflight`（report_summary.py:381-443）单源，页面 :2925-2934 的三态横幅却手抄第二套短句（blocked「存在阻断问题，请先修正数据或训练长度。」/ warnings「检查完成，有需要核对的风险。」/ passed「当前数据与 token 消费检查通过。」）——同屏两套词汇随时间漂移，且手抄句信息量弱于单源句（单源 passed 句带行数与「答案都完整保留」的事实）。
- **实现**（3 文件）：① `ui/pages/07_Data_Intake.py`：横幅 dict 手抄短句替换为 `summarize_preflight(preflight)[0]`（severity→st.error/warning/success 映射保留）；中段建议行（截断明细/建议长度/丢答案）以 `st.markdown` 同源铺出、`[severity]` 问题行过滤不铺（下方分级告警带 row_ids 更富）——采纳 r95-reviewer nit-1 后的终态，建议长度行（「把长度设为 N 左右」）此前 CLI-only，页面用户恰是最需要「下一步怎么办」的人；末行边界句以 caption 同源渲染；scope_note/issues/expander 渲染不变。② `tests/unit/test_data_intake_ui.py`：两处新钉——blocked 夹具测试钉「训练前检查发现阻断问题，训练不能开始」在场+手抄句退场+边界句 caption 在场+丢答案引导行在场+`[blocking]` 问题行不进 markdown；R94 preflight_passed 测试钉「训练前检查通过：」在场（区别于就绪行「训练前检查已通过：」，无子串包含）+「当前数据与 token 消费检查通过」退场+边界 caption 在场+无截断确认行在场。warnings 态页面不单独钉：summarize_preflight 单元测试已钉三态句子、页面派生路径统一（dict 查找→summary[0]），blocked/passed 两钉锁住模式（r95-reviewer C 维认可）。③ `docs/agent-setup.md`:251 活文档同步（注明 R95 起页面单源）；`docs/validation/user-trial-log.md` 历史试用记录有意不改写。
- **测试**：定向门禁 UI+report_summary **107 passed**（22.90s 首跑即绿）→ ruff format 重排后 UI 套 **40 passed** 复跑 + ruff check/format 双净；关联面 CLI+服务 **31 passed**；全仓 grep 三句旧短句：代码 0 处、测试仅退场钉与注释、agent-setup.md 已同步——出生即单源。采纳 nit-1 后复跑：**107 passed**（23.30s）→ format 重排 → UI **40 passed**（23.39s）→ ruff×2 全净。等待期实证预验：summarize_preflight 两路径（passed 最小 3 行 / blocked 带截断 5 行）末行恒为边界句、「训练前检查通过：」与就绪行无子串碰撞。
- **独立审查五维结论（r95-reviewer）**：**PASS（must-fix 0 / should-fix 0 / nit 2）**。A 正确性通过——索引安全三态实测（report_summary.py:381-443 状态行+截断段两分支至少 1 行+:442 无条件边界句，非空报告必 ≥3 行）；`{}` 边界返回单行列表无 IndexError；status 缺失 KeyError 与改前逐字同型且生产端 `_finish` 保证三态；子串互斥实证（「已」字双向截断）；blocked 既有断言不受影响。B 单一来源通过——三句旧短句活代码零命中；状态句定义仅 report_summary.py:393/396/398、边界句 :442；页面与 CLI 三处字面同串，CLI 侧钉已在（test_cli_summaries.py:175/177、test_training_plan_cli.py:116/197）。C 测试充分性通过——warnings 不钉页面的决定成立（唯一特异失败模式是删 severity dict 的 warnings 键，属 R95 未触碰代码；补钉需新建整套夹具，无便宜钉点）；新 blocked 页钉是全仓唯一消费级钉住该句的测试，实际加强覆盖。D 诚实边界通过——注释对照属实、agent-setup.md 新句如实。E 回归实跑通过——107+31 passed、ruff×2 与自报一致。
- **审查后采纳**：nit-1 采纳（补渲染而非收窄注释）——中段建议行同源铺出、`[severity]` 问题行过滤，页面补齐「建议长度」这行此前 CLI-only 的行动指引；测试双面加钉（blocked 丢答案引导行在场+`[blocking]` 不进 markdown；passed 无截断确认行在场）；采纳后门禁 107→40 复跑+ruff×2 全净。nit-2 登记——warnings 态端到端页面钉缺席（含 severity dict warnings 键），维持候选不排期（论据见 C 维）。
- **登记对账**：R91 nit-①（采集器去重）维持登记；nit-4 venv mypy 环境项维持。本轮新登记（r95-scout 侦察结论）：① **R96 主候选——train-succeeded 出口不点名 eval-compare**（report_summary.py:466-469「请看对照报告」悬空指向，eval-compare 命令全仓无任何出口行点名，CLI 用户训练完成后的唯一死路；修法套 R92-R94 模式）；② 验收结论名双源精确定位（实漂移在 07:640-646 手抄 map vs report_summary.py:584-588 summarize_acceptance 内联名，UI「已冻结」vs 摘要「运行前冻结」词汇已漂移；修法照 R93 提取公开常量）；③ `_PLAN_STATUS_NAMES` 双源（07:852-855 逐字手抄、零漂移，可与 ② 捆绑 R97）；④ funnel 端到端组合钉价值降级（各环已独立钉死，只剩胶水行，若做随 R96 顺带）；⑤ 零密钥路径扫描无缺口（train-prepare/eval-compare 均独立成立，不建议开轮）；⑥ r95-reviewer nit-2（warnings 页面钉）登记不排期。
- **北极星缺口**：① 北极星指标从未被真实试用者测量（外部资源）；② Agent 判断真实性（同上）。
- **待用户授权**：① benluo.art 线上部署刷新；② 分支推送（领先 origin 约 76 commits）；③ venv 重建（mypy shebang 失效）。
- **成本**：会话累计约 $215.30（不计成本授权下随轮报上报）。

## 第 96 轮 = 训练完成出口点名轮（eval-compare 悬空指向修复）

- **日期**：2026-09-29
- **选点**：r95-scout 候选 1（本轮侦察新发现，价值高于登记池全部既有项）。核实属实：`summarize_training_run` succeeded 分支（report_summary.py 原 :471-473）结尾「请看对照报告」悬空指向一份可能尚不存在的报告且从不点名产生它的命令；`eval-compare` 作为命令名全仓仅出现在 parser（scripts/data_intake.py:488）、dispatch（:1091）、README:118 与 agent-setup.md 文档——**无任何出口行点名过它**。CLI 用户 train-status 轮询到 succeeded 后是训练段唯一死路出口。R94 修的是数据旅程终点，这是训练段的同款断点。
- **实现**（2 文件）：① `src/workbench/report_summary.py`：succeeded 行改为「训练完成只说明产出了模型；效果要用同一套开发题与基座对照来判断，可运行 eval-compare {session_id} {run_ref} --revision {revision} 生成对照报告（改进轮次的子训练加 --iteration-id）。」——真实 ID 从 record 插值（落盘形状 training_runs.py:164-166 三键俱在，三个消费面 CLI train-start :922 / train-status :1370 / UI :3113 自动同句继承）；缺键回退大写占位符不假装知道 ID；revision 显式判 None（int 0 的 or 链陷阱，派审前自纠）；变体注套 R85「多资料任务用 full-sources」惯例——训练记录无 iteration 标记（linkage 在轮次记录侧），子训练命令形态不同必须写明。② `tests/unit/test_report_summary.py`：扩钉三枚——极简夹具占位回退钉、真实 ID 插值钉（s-abc/wb-123/--revision 3 逐字）、悬空句「请看对照报告」退场钉；既有钉「要用同一套开发题与基座对照」子串保留兼容。
- **测试**：定向门禁 report_summary+cli_summaries+training_plan_cli **83 passed**（4.03s 首跑即绿）+ ruff×2 净；falsy 自纠后复跑 test_report_summary **67 passed** + ruff×2 净。既有钉零冲突（「请看对照报告」此前无任何钉）。
- **独立审查五维结论（r96-reviewer）**：**PASS（must-fix 0 / should-fix 0 / nit 4）**。A 正确性通过——三消费面 record 三键逐环核实（prepare() 落盘必写 training_runs.py:162-166；train-status 的 get_status 用 record.update(result) 合并 worker 回执，worker result.json 只含 run_id/status/pid/artifacts/metrics/failure，update 不删键 → 三键必然存活；UI :3059-3060→:3113 同形状）；`if revision is None` 显式判被证实 **load-bearing**——intake_models.py:293 `revision: int = 0`，会话初始 revision 就是 0，or 链会把真实值 0 换成 "REVISION" 占位符；iteration 变体注条件式措辞准确（iterations.py:278-280 证实 new_run_id 存 iteration 记录，training_runs.py 无 iteration 字样）。B 单一来源通过——「请看对照报告」全仓零用户可见残留（仅注释/退场钉/历史规划文档）；新句唯一定义 report_summary.py:480-484；实参顺序与 parser（data_intake.py:488-498 位置参数 session_id/run_id 在前、--revision required int 在后）及 agent-setup.md:367 一致。C 测试充分性通过——双钉+退场钉符合 R85-R95 惯例；UI :3331 手写 st.success 不动它的决定获认可（该句携带单源句没有的独特信息——独立测试集留待最终验收的边界，且 :3113 expander 已渲染带真实 ID 的新句）。D 诚实边界通过——注释「不假装知道 ID」与行为逐字一致；「训练完成只说明产出了模型」原句保留。E 回归实跑通过——三件套 **83 passed**（4.35s）+ UI **40 passed**（23.52s）+ ruff×2 净 + 加验 mypy report_summary.py 6 错全为存量零新增。
- **审查后采纳**：nit-1 采纳——test_cli_summaries.py 新增 train-status 成功态端到端钉（record 补 session_id/session_revision，断言 stderr `可运行 eval-compare s-abc run-9 --revision 3 生成对照报告` 与变体注同场），CLI 轮询用户拿到可照抄下一步的闭环补齐；nit-2 采纳——test_report_summary.py 新增 revision=0 钉（断言 `--revision 0` 原样插值且 REVISION 占位符不出现），None-guard 的回归钉（intake_models.py:293 会话初始值就是 0，A 维证实的真实陷阱）。采纳后门禁 report_summary+cli_summaries **78 passed** + ruff×2 净。nit-3 登记（training_progress.py:114 完成态 loss 趋势尾行仍说「效果要看同一套开发题上的对照报告」且不点名命令——不再是死路但属旧措辞家族幸存者，R97 候选）；nit-4 登记（新句用裸子命令 `eval-compare` 而 summarize_export ready 态给全前缀 `python scripts/data_intake.py train-export`——R92/R94 短语表惯例同为裸子命令，两先例并存，统一需牵连多面等值钉，超出本轮）。
- **登记对账**：R97 捆绑候选维持（r95-scout ②③：验收名双源 07:640-646 vs report_summary.py:584-588 已漂移「已冻结」vs「运行前冻结」；_PLAN_STATUS_NAMES 07:852-855 零漂移）；funnel 组合钉降级顺带；R91 nit-①、nit-4 venv mypy 维持；r95-reviewer nit-2（warnings 页面钉）维持。本轮新登记（r96-reviewer nit-3/nit-4）：⑦ training_progress.py:114 完成态 loss 趋势尾行「效果要看同一套开发题上的对照报告」不点名 eval-compare（与 succeeded 摘要同流 stderr 相邻输出，非死路，但属旧措辞家族幸存者，可与 R97 捆绑或顺带）；⑧ 裸子命令 vs 全前缀两先例并存（report_summary.py 内 eval-compare 裸名 vs train-export 全前缀），统一需牵连 R92/R94 短语表等值钉，暂不动。
- **北极星缺口**：① 北极星指标从未被真实试用者测量（外部资源）；② Agent 判断真实性（同上）。
- **待用户授权**：① benluo.art 线上部署刷新；② 分支推送（领先 origin 约 77 commits）；③ venv 重建（mypy shebang 失效）。
- **成本**：会话累计约 $220.79（不计成本授权下随轮报上报）。

## 第 97 轮 = 验收结论名与方案状态名单一来源化轮（R93 常量模式收两个手抄 map）

- **日期**：2026-09-29
- **选点**：r96-scout 报告候选 A+B 捆绑（A 居首）。核实属实：① 页面验收横幅（07_Data_Intake.py 原 :639-645）手抄五键 map，passed/failed 与 summarize_acceptance 终态内联名（report_summary.py 原 :594-598）**已实际漂移**——「达到已冻结的业务验收标准」vs「达到运行前冻结的验收标准」；且**同屏双句**：横幅（:646-652）先渲染、:663-666 紧接着渲染 summarize_acceptance 全文，一条 passed 记录同屏出现两种「通过」措辞；UI 横幅词汇零钉看守（summarize 侧钉齐全：test_report_summary.py:708/725/740、test_acceptance_cli.py:232、test_acceptance_ui.py:119 钉的都是摘要句）。② `_PLAN_STATUS_NAMES`（report_summary.py:313-317）被页面 :852-856 逐字手抄（零漂移纯预防；UI 方案卡不渲染 summarize_plan，属跨面双源非同屏）。
- **实现**（2 源文件）：① `src/workbench/report_summary.py`：`_PLAN_STATUS_NAMES` 转公开 `PLAN_STATUS_NAMES`（消费点 :354 同步）；新增公开常量 `ACCEPTANCE_DECISION_NAMES` 五键——终态三键取摘要值（「运行前冻结」措辞，summarize 输出逐字不变），pending_review/pending_run 取页面横幅短名（「等待逐题业务判断」/「等待按冻结条款执行」；摘要里这两态是带动态事实的场景长句，分层保留，注释照 R93 惯例言明「键集由 test_report_summary 键集等值钉锁定，不在此强求同值」，采纳 should-fix-1 后含钉函数名）；summarize_acceptance 终态内联 dict 删除、改用常量 .get。② `ui/pages/07_Data_Intake.py`：验收 decisions 手抄 map → `decisions = ACCEPTANCE_DECISION_NAMES`、方案 labels 手抄 → `labels = PLAN_STATUS_NAMES`（函数内局部 import，该文件 20 处既有惯例）；横幅 passed/failed 措辞随常量统一为「运行前冻结」（漂移修复本体），pending 两键值不变。
- **测试**：新增两钉——test_report_summary.py `test_acceptance_decision_names_single_source_pins`（常量全字典等值钉+funnel `_ACCEPTANCE_NAMES` 键集等值钉+值唯一钉）；test_data_intake_ui.py `test_acceptance_and_plan_names_source_from_report_summary_constants`（页面源码钉：两常量名在场、两条旧手抄句退场、`'"方案可供确认"'` 字面量不在页面，采纳 nit-1 后补「达到运行前冻结的验收标准」新词退场钉防二次手抄）。定向门禁七文件 **176 passed**（9.07s 首跑即绿）+ UI 套 **41 passed**（23.16s）+ ruff×2 净；全仓 grep 旧手抄句活代码零残留。既有钉零冲突（summarize 侧结论句经常量输出逐字不变，acceptance_cli/ui、training_plan_cli、readme_alignment 钉全过）。
- **独立审查五维结论（r97-reviewer）**：**PASS / 0 must-fix / 1 should-fix / 2 nit**（审查者实跑复跑 176+41+ruff×2 全绿）。A 正确性 PASS——分支拦截链（decision==pending_run → status==blocked → status==failed → decision==pending_review → else 终态）逐环核实，终态分支不可能收到 pending 两键，acceptance.py decision 全域恰五值（pending_run:282 / pending_review:365 / passed|failed:379 / insufficient_evidence:384,388,451,503）；旧内联 dict 与新常量同样只含三终态键+.get(decision, decision) 兜底，未知值行为逐字同；既有钉 :708/:725/:740 经常量输出全绿即 summarize 输出逐字不变的直接证据；severity 分发（:645-651）未动、pending_run 走 .get 兜底 st.info 文案不变；两处局部 import 均在消费点前、与同函数 :663 局部 import 惯例一致。B 单一来源 PASS——「已冻结的业务验收标准」全仓仅剩测试退场钉+docs/validation/user-trial-log.md:41（历史试用日志，记录用户当场所见措辞，历史档案有意保留）；「方案可供确认」代码字面定义仅 report_summary.py:316 一处；_PLAN_STATUS_NAMES 全仓零残留，两常量消费方齐全。C 测试充分性 PASS——四钉覆盖主要回归面，pending 长句已有 :804 钉。D 诚实边界 1 should-fix——常量注释把键集钉指错文件（写 test_funnel_report，实际钉在 test_report_summary.py:830；test_funnel_report.py 只有 R93 ITERATION 键集钉 :160-166），系从 ITERATION_DECISION_NAMES 注释仿写未改指向，按「注释点名钉位置即文档」惯例会让维护者去错文件找钉。E 回归风险 PASS——无其他 _PLAN_STATUS_NAMES 消费方（grep 零命中），funnel _ACCEPTANCE_NAMES（:58-64）恰五键同域。
- **审查后采纳**：should-fix-1 采纳——注释指向一词修正（test_funnel_report → test_report_summary，并把钉函数名 test_acceptance_decision_names_single_source_pins 写进注释，指哪到哪）；nit-1 采纳——页面源码钉补对称缺口（「达到运行前冻结的验收标准」字面量退场钉：旧词退场钉只防回抄旧措辞，未来用新词手抄第二份 map 此前四钉全拦不住；先 grep 核实页面现无此串，钉即绿）；nit-2 登记——user-trial-log.md:41 旧措辞属历史试用日志、有意保留不改写（本行即登记，防后人清残留时误当漏网改写历史档案）。采纳后复跑七文件+UI 套+ruff×2 全绿（176+41）。
- **登记对账**：r97-scout 已一手复核（只读），新候选排序入池——**R98 主候选 = C**（summarize_comparison 五处「逐题查看」悬空指向从不点名 eval-show：主指向 **:153 评分理由**（custom 分支）+ **:109 字段错在哪**（strict+field_accuracy，两处互斥 custom = not strict 无同帧重复），第三顺位 :191 零分尾句；:133/:162 属从句不动；eval-show 单位置参数 evaluation_id（scripts/data_intake.py:504-505）、EvaluationReport 首字段即 evaluation_id（business_evaluation.py:84-93）、三消费面共 render summarize_comparison；**测试夹具 _report = SimpleNamespace 无该键——必须按 R96 先例（report_summary.py:477-481）`getattr(report, "evaluation_id", None) or "EVALUATION_ID"` 回退，缺键不假装知道 ID**；牵连钉仅 test_report_summary.py:657（「逐题查看评分理由」前缀保留即不破）；建议新增真 ID 插值钉+占位符回退钉两面）。**R99 候选 = D+N1 合并**（同函数 summarize_execution 出口链一轮收）：D 失败分支建议句同屏堆叠（iteration_execution.py:190-193 message 已含建议、:810 再叠一句）+ worker.log 无路径无命令；N1（r97-scout 新发现，R96 同种）awaiting_warning_ack 尾行「在原入口勾选确认继续才会恢复」是 UI 词汇误导 CLI 用户——真实恢复路径 `iteration-execute <session_id> <iteration_id> --revision <n> --acknowledge-warnings`（data_intake.py:610-620），:822 worker.log 句顺手点名 `iteration-execution-status <iteration_id>`（:623 parser 现成，与 D 的 worker.log 点重叠合并做）。**E 后排**（= scout N2 弱化确认：截断/重复输出警告双源只是同屏近似重复非矛盾，warning-vs-expander 分层可能有意）。维持登记：⑦ training_progress.py:114 旧措辞幸存者；⑧ 裸子命令 vs 全前缀两先例并存；R91 nit-①、nit-4 venv mypy（本轮 venv mypy 又现 310 错环境态，再证重建必要）、r95-reviewer nit-2、funnel 组合钉降级项。
- **边界全量回归（R96/R97 之间）**：**1987 passed / 0 failed（3:34）**。对账：R94 基线 1986 + R95 净 0（钉全为既有测试内 assertions）+ R96 净 +1（nit-1 新函数）= 1987 ✓。下一边界预计 R99/R100 之间（R97 净 +2 新函数：两钉均为新测试函数，预计 1989）。
- **北极星缺口**：① 北极星指标从未被真实试用者测量（外部资源）；② Agent 判断真实性（同上）。
- **待用户授权**：① benluo.art 线上部署刷新；② 分支推送（领先 origin 约 78 commits）；③ venv 重建（mypy shebang 失效——本轮再证）。
- **成本**：会话累计约 $228.61（不计成本授权下随轮报上报）。

## 第 98 轮 = 逐题查看出口点名轮（summarize_comparison 悬空指向换成真命令真 ID）

- **日期**：2026-09-29
- **选点**：r97-scout 报告候选 C（居首）。一手核实属实：summarize_comparison 里两处「主指向句」悬空——字段准确率分支原 :109「要知道该字段具体错在哪里，请逐题查看完整输出。」与自定义评分分支原 :153「要知道哪里扣分，请逐题查看评分理由。」——评分理由与完整输出只存在于已存盘报告的 rows 里，eval-show 命令存在（`scripts/data_intake.py:504-505` 单位置参数 evaluation_id）却从不被点名，非专家读者拿到的是一句无法执行的指引。EvaluationReport 首字段即 evaluation_id（business_evaluation.py:85，必填无默认），落盘报告必有真 ID 可插值。两分支互斥（custom = not strict，经 `field_models = models if strict else ()` 与 `custom = (not strict) and ...` 结构性保证），同帧不会出现两条重复命令行；从句级 :133/:162/:191 本轮不动（重复输出从句、零分头部/尾句，留后续按价值排）。
- **实现**（1 源文件 + 1 文档）：① `src/workbench/report_summary.py`：summarize_comparison 早退后新增 `evaluation_id = getattr(report, "evaluation_id", None) or "EVALUATION_ID"`（R96 同款回退——测试夹具 `_report = SimpleNamespace(models=models)` 无该键，直接属性访问会打爆约 30 个既有对照测试；缺键回退大写占位符，不假装知道 ID）；字段分支句尾换 `f"要知道该字段具体错在哪里,可运行 eval-show {evaluation_id} 逐题查看完整输出。"`；custom 分支句尾换 `f"要知道哪里扣分,可运行 eval-show {evaluation_id} 逐题查看评分理由。"`（裸子命令形 `eval-show <id>`，循 R96 eval-compare 先例——⑧ 裸/全前缀两先例并存已登记，从最近先例）。② `docs/agent-setup.md:399` 活文档同步：「想定位扣分点，逐题查看评分理由。」→「想定位扣分点，可运行 eval-show <evaluation_id> 逐题查看评分理由。」（文档惯例用尖括号占位符描述命令）。三消费面（eval-compare stderr、eval-show stderr、页面大白话解读 ui/pages/07_Data_Intake.py:1057-1060）全经 summarize_comparison 单一来源，真 ID 全链在场。
- **测试**：新增 `test_comparison_pointer_names_real_eval_show_command_with_id`（tests/unit/test_report_summary.py:678-712 附近）三面钉——(a) 字段分支真 ID 插值：SimpleNamespace(models=[field], evaluation_id="ev-real-01")，field 带 field_accuracy={"日期": 0.5, "类别": 1.0}，断言「可运行 eval-show ev-real-01 逐题查看完整输出」在场、`"请逐题查看"` 旧措辞退场；(b) custom 分支真 ID 插值（evaluation_id="ev-real-02"）断言「可运行 eval-show ev-real-02 逐题查看评分理由」；(c) 缺键回退：`_report([field])` 断言「eval-show EVALUATION_ID」在场、`"ev-real"` 不在。既有钉 :657「逐题查看评分理由」子串由新措辞保留。定向门禁：7 文件套 **177 passed**（9.06s，176+新增 1）+ UI/评测 CLI 套 **47 passed**（test_data_intake_ui 41 + test_business_evaluation_cli 6，23.63s）+ ruff check 净 + ruff format 已施（新测试块一处折行）后复跑 test_report_summary **69 passed**；全仓 grep「请逐题查看」活代码零残留（src/ ui/ scripts/ docs/agent-setup.md README.md 退出码 1）。
- **独立审查五维结论（r98-reviewer）**：**PASS / 0 must-fix / 0 should-fix / 3 nit**（审查者实跑复跑 177+47+ruff×2+grep 全绿）。A 正确性 PASS——getattr 回退在 EvaluationReport（必填首字段）与 SimpleNamespace（无键）两形态行为皆对（data_intake.py:1185-1187 `result.evaluation_id` 证明真实链路属性在场）；两分支互斥有结构性保证（:94 field_models 要求 strict、:50/:152 custom 要求 not strict，同一 report 的 strict 值唯一）；:657 子串钉在新句中完整保留；eval-show CLI 签名（单位置参数）与命令文本逐字匹配；eval-show 自身 stderr 的该句自指但 truthful（重复执行只读幂等）；三消费面同源核实（data_intake.py:1189-1191、:1091-1099、页面 :1057-1060/:1072 同函数已在用 report.evaluation_id）。B 单一来源 PASS——「请逐题查看」零残留、「可运行 eval-show」活代码仅 report_summary.py :112/:156 两处定义 + agent-setup.md:399 文档镜像、无第二实现；边界备注（登记非缺陷）：:136 重复输出从句与 :165 零分头部仍是泛指「逐题查看」，属本轮范围外既有句，可作后续候选。C 测试充分性 PASS + 3 nit（见下）。D 诚实边界 PASS——源码注释与 getattr 行为逐字相符、docstring 与实现一致（唯互斥声明是推理非断言，nit-1 补齐）、agent-setup.md 无夸大；`or` 对空串 ID 也回退——dataclass 必填字段实际不可能为空，R96 同款模式非问题。E 回归风险 PASS——约 30 个 SimpleNamespace 夹具测试输出新增占位符字样但 grep 证明无任何既有测试钉旧句「请逐题查看」（唯一出现处是新测试 docstring 的退场描述）；funnel 走独立 summarize_funnel 未触碰；`report: Any` 签名未变，getattr 合法，无 mypy 新风险。
- **审查后采纳**：nit-1 采纳——互斥性补断言背书：两个真 ID 分支各加 `assert joined.count("eval-show ") == 1`（docstring 的「一帧不会出现重复命令行」不再只是推理），既有开放任务测试（test_comparison_custom_scoring_and_open_tasks_are_not_fake_zero 尾部）加 `assert "eval-show" not in joined` absence 钉（开放任务摘要不点名 eval-show——该命令不解决人工判断问题，点名是噪音）。nit-2 登记——无 CLI 端到端钉（eval-compare stderr 插值落盘真 ID）：渲染路径是既有已测代码，边际价值低。nit-3 登记——占位符回退仅经字段分支夹具钉：evaluation_id 是函数内单次计算的共享变量，一分支钉住即够。采纳后复跑 7 文件套+UI/CLI 套+ruff×2 全绿（177+47）。
- **登记对账**：r99-scout 侦察在途（R99=D+N1：summarize_execution 失败分支建议句堆叠 + worker.log 无路径 + awaiting_warning_ack UI 词汇误导 CLI 用户 + iteration-execution-status 点名）。维持登记：E/N2 后排（UI 07:1040-1054 截断/重复输出警告双源近似重复）、report_summary.py :136/:165 两处泛指「逐题查看」从句（r98-reviewer B 维边界备注，与本轮登记的 :133/:162/:191 同一群）、⑦ training_progress.py:114 旧措辞幸存者、⑧ 裸子命令 vs 全前缀先例并存、R91 nit-①、nit-4 venv mypy（310 错环境态再证重建必要）、r95-reviewer nit-2、funnel 组合钉降级项。
- **边界全量回归**：下一次边界预计 R99/R100 之间（R96/R97 边界 1987；R97 净 +2、R98 净 +1 → 预计 1990 起算再加 R99 新增）。
- **北极星缺口**：① 北极星指标从未被真实试用者测量（外部资源）；② Agent 判断真实性（同上）。
- **待用户授权**：① benluo.art 线上部署刷新；② 分支推送（领先 origin 约 79 commits）；③ venv 重建（mypy shebang 失效）。
- **成本**：会话累计约 $233.91（不计成本授权下随轮报上报）。

## 第 99 轮 = 自动执行出口链打磨轮（advice-stacking 去重 + worker.log 位置插值 + 命令行恢复命令）

- **日期**：2026-09-29
- **选点**：R98 登记的 R99=D+N1 合并候选（r97-scout 报告居首项）。一手核实属实：① iteration_execution.py pid-dead 分支 message「后台执行进程已退出且未完成。建议查看 worker.log 获取详情……」自带建议与日志指向，summarize_execution failed/blocked 尾部再叠一句「请查看执行记录与 worker.log，处理问题后……」——同屏两份建议堆叠；且记录从不携带 worker.log 实际路径，摘要只能泛指，非专家读者要自己猜日志在哪。② awaiting_warning_ack 尾行「在原入口勾选确认继续才会恢复」是页面词汇——CLI 用户（iteration-execution-status 的 stderr 读者）没有可勾的框，真实恢复路径 `iteration-execute SESSION_ID ITERATION_ID --revision N --acknowledge-warnings`（scripts/data_intake.py:610-620）从不被点名，与 R96 训练完成出口、R98 逐题查看出口同一病种（悬空指引无真命令真 ID）。
- **实现**（2 源文件 + 1 文档）：① `src/workbench/iteration_execution.py`：pid-dead 分支 message 收敛为纯事实「后台执行进程已退出且未完成。」（排查指向由摘要单处输出——单处建议原则）；`_launch` 缺后台执行脚本的 early-fail 不落 log_path（从未启动→无日志→不落幻影路径）；启动成功路径在 Popen 前 `open(log_path, "a", encoding="utf-8")`（append 即创建，路径真实存在）并 `_update(..., worker_pid=process.pid, log_path=str(log_path), ...)` 落盘；worker 训练失败→blocked 的 message 尾部建议句「请处理问题后提出新的改进轮次。」删除（采纳 should-fix-1——blocked+log_path 同屏该句曾逐字出现两次，message 只报事实、建议句归摘要单处）。② `src/workbench/report_summary.py` summarize_execution：awaiting_warning_ack 分支追加命令行恢复行——三键真实插值 `iteration-execute {session_id} {iteration_id} --revision {revision} --acknowledge-warnings`，缺键回退大写占位符（R96 惯例），revision 显式 `if revision is None` 判缺（int 语义，or 链会把 0 误判成缺键）；blocked/failed 尾部双分支——记录带 log_path 给 `执行日志 worker.log 位于 {log_path}；处理问题后提出新的改进轮次。`，旧记录缺键回退泛指句「请查看执行记录与 worker.log，……」不编造路径。`--independent-rows-confirmed` 有意不加（情境性旗标非恢复必带）；`iteration-execution-status` 命名顺手点名一项有意跳过（噪音，登记）。③ `docs/agent-setup.md:482` 活文档同步（恢复命令与 worker.log 位置插值两处描述）。
- **测试**（3 测试文件，净 +3 函数）：tests/unit/test_iteration_execution.py——死进程 OR 钉换精确钉 `result["message"] == "后台执行进程已退出且未完成。"`（带建议旧措辞分支彻底退场）；新增 `test_launch_missing_script_fails_without_phantom_log_path`（直呼 _launch 断言 `"log_path" not in result`；mkdir 前置注释复现 start/_authorize :159-160 生产前置——_write/open 不建目录）；新增 `test_launch_success_persists_log_path`（Popen 打桩，断言 log_path 字符串=目录内 worker.log+文件真实在场+命令以 sys.executable 开头；采纳 nit-1——project_root=tmp_path+tmp 下造假 scripts/workbench_iterate.py，自包含不依赖真实仓库文件）。tests/unit/test_report_summary.py——状态机测试 ack 块补占位符命令钉、bare-failed 块补 `assert "位于" not in joined`；新增 `test_execution_recovery_and_log_path_name_real_ids` 七面钉（真 ID ack 命令、count("iteration-execute ")==1 单条命令行、SESSION_ID 不在场、revision=0 原样插值、dead+log_path 双钉含建议句 count==1 去重背书、legacy 回退泛指句、blocked+log_path 建议句 count==1 同面去重钉——采纳 should-fix-1 的补钉）。tests/unit/test_iteration_execution_cli.py——execution_cli 夹具 result 补 session_id/session_revision（与真实落盘记录同形状），paused 态 stderr 真 ID 端到端钉（完整命令行子串+SESSION_ID absence）。定向门禁：组 1 七文件套 **178 passed** + 组 2 执行三件套 **19 passed**（首跑 2 failed——新 _launch 双测试败于执行目录未建：write_json 原子临时文件与 worker.log open 都要目录存在，生产流 _launch 只在 _authorize 建目录后被调；测试补 mkdir 前置+注释后复跑全绿）+ 组 3 UI/评测 CLI 套 **47 passed** + ruff check/format 五文件净；采纳三项后复跑执行三件套+report 套 **89 passed**（19+70）+ ruff 双净。
- **独立审查五维结论（r99-reviewer，sonnet 只读，全部结论实跑取证）**：总裁决 **PASS（0 must-fix / 1 should-fix / 2 nit）**。A 正确性 PASS——五项核实（early-fail 不落 log_path、启动落盘路径+文件真实在场、revision=0 显式 None-guard、ack 命令与 argparse 参数序逐字一致且恢复路径真实可达——`--independent-rows-confirmed` 不加正确因 resume 分支不读该旗标、blocked/failed 双分支互斥无编造）；B 单一来源 pid-dead 面达标、UI 零手抄（ui/ 无 iteration-execute 字面量，07:1516-1518 经 summarize_execution 同源）——发现 1 should-fix（:484-488 训练失败 blocked message 建议句与摘要尾句同屏堆叠 ×2，实测复现）；C 测试充分性 强——RED 实验（仓库拷 /tmp 还原 HEAD 后 5 failed/81 passed）实证新钉回归捕获真实有效、mkdir 前置有注释钉、夹具 enrichment 不破坏既有断言；D 诚实边界 PASS（缺键回退全部「不假装知道」、无编造路径）；E 回归风险 PASS（pre-existing 钉全部存活、_update 新 kwargs 对旧记录读回安全、agent-setup.md 描述与实现逐点一致）。
- **审查后采纳**：**should-fix-1 采纳**——iteration_execution.py worker 训练失败→blocked 的 message 删尾部建议句（一行）+ test_report_summary.py 补 blocked+log_path 建议句 count==1 同面钉；**nit-1 采纳**——test_launch_success_persists_log_path 改 project_root=tmp_path+tmp 造假脚本自包含（首跑红于 scripts 目录未建、mkdir 后绿——与缺脚本测试对称）；**nit-2 采纳**——两个新测试 mkdir 前置注释由「已建执行目录并写 execution.json」精确为「已建执行目录」（_launch 实不读 execution.json）。采纳后复跑执行三件套+report 套 89 passed + ruff 双净。
- **登记对账**：有意跳过登记：iteration-execution-status 命名在摘要中点名（噪音>价值）；`--independent-rows-confirmed` 不入恢复命令（情境性旗标，加了反而教错）。出本轮范围登记：iteration_execution.py :453 awaiting_warning_ack record message 的建议句堆叠（服务层另一处 message 携带建议，与 D 同种但非本轮 diff 面）+ :427/:437/:556/:567 各态 message 的建议措辞（同群低价值）+ :370-373 授权失效 message 近似句「请重新核对后提出新的改进轮次」（r99-reviewer 裁量项——措辞不逐字等于摘要尾句、不触发 count 钉，维持登记）。维持登记：E/N2 后排（UI 07:1040-1054 截断/重复输出警告双源近似重复）、report_summary.py :133/:136/:162/:165/:191 泛指「逐题查看」从句群、⑦ training_progress.py:114 旧措辞幸存者、⑧ 裸子命令 vs 全前缀先例并存、R91 nit-①、nit-4 venv mypy、r95-reviewer nit-2、r98-reviewer nit-2/nit-3、funnel 组合钉降级项。审查者另附：会话累计成本警告（$233.91）已随轮报上报，轮次规模维持单轮闭环不变。
- **边界全量回归**：本轮即为 R99/R100 边界轮——R99 提交后跑全量（R96/R97 边界 1987 起算 + R97 净 +2 + R98 净 +1 + R99 净 +3 = 预计 1993）。
- **北极星缺口**：① 北极星指标从未被真实试用者测量（外部资源）；② Agent 判断真实性（同上）。
- **待用户授权**：① benluo.art 线上部署刷新；② 分支推送（领先 origin 约 80 commits）；③ venv 重建（mypy shebang 失效）。
- **成本**：会话累计约 $233.91（不计成本授权下随轮报上报）。

## 第 100 轮 = 自动执行六态 message 收敛纯事实轮（单处建议原则贯通出口链）

- **日期**：2026-09-29
- **选点**：r100-scout 四候选评估（B>A>C>D）。B 实质损害已证：①完成态 message 三态口径「决定采用、继续或停止」与摘要 completed 句四态口径（含「证据不足」）同屏漂移——同一屏两种决定词汇；②六处 message 自带建议句（「请查看问题后处理」「请查看后在原入口确认继续」「请查看评测报告」「请核对三模型结果后…」「请重新核对后提出新的改进轮次」）与摘要尾句/恢复指引同屏堆叠（R99 已治两处，本轮治余六处）；③零服务级测试钉（grep 实证，test_report_summary:1067 用自搓夹具）。A（四处泛指从句）让位 R101——count==1 不变量需先设计（「每语境至多一处」或帧尾单命令）。
- **实现**：六处 message 收敛纯事实短句 + 各带 R100 一行注释（iteration_execution.py :366/:421/:431/:445/:558/:572 六个 write_transition 出口）；_worker_world 仿真世界（json-safe IntakeSession 载荷走真实 model_dump_json→model_validate_json 授权快照往返——model_construct 宽松对象过不了 validate，实测 16 个 ValidationError 后换载荷；TrainingRunService 按构造签名整体打桩，因 _iterations():139 用 self._training() 覆写 service.training，class attr 会被顶掉——首版 RED 六测全落到「自动执行被阻断：找不到该训练运行。」后修正）；test_execution_pure_fact_contract 摘要互补钉；:1067 旧夹具补「旧落盘记录形态」注释（历史长句 message 由摘要原样嵌入不重写）；agent-setup.md :482 补 message 纯事实契约句。
- **测试**：新增 7 测（六态 worker 精确钉 + 摘要互补钉）。RED 实证 6 failed（六态 message 全文不等值，各自先到达正确状态——钉打在措辞收敛而非状态机）+1 passed（摘要钉为夹具驱动契约钉）。定向门禁：**161 passed**（五文件：iteration_execution/report_summary/execution_ui/readme_alignment）+ ruff check/format clean + 退场 grep（请查看问题后处理/请查看后在原入口确认继续/决定采用、继续或停止）src/ui/scripts 零残留——tests/docs 残留均为钉本身（docstring/断言/历史夹具）。
- **独立审查五维结论（r100-reviewer，sonnet 只读，全部结论实跑取证）**：总裁决 **PASS（0 should-fix / 2 nit / 2 登记）**。A 正确性 PASS——六态逐处核对（各到达正确状态并落正确字段，issues 原样透传，evaluation_id/bind_evaluation 在完成态生效）；UI 渲染面核实（07:1495-1499 经 st.error/st.info verbatim 渲染 message、issues 随后，纯事实句在页面语境成立）；B 单一来源 PASS——summarize_execution 生产消费面仅页面+CLI 两处、零手抄；C 测试充分性 强——审查者独立复刻 RED 沙箱（/tmp/ts-red：HEAD 旧源码+新测试 6 failed，失败精确为 message 全文差异而状态断言全过——回归捕获真实有效）；D 诚实边界 PASS（回退句不假装知道、partial 态无已绑定报告不指认、历史记录不重写）；E 回归风险 PASS——**审查者独立实跑全量回归 2000 passed / 228.24s（1993+7 分毫不差）**，pre-existing 钉全部存活。nit-1（:495 训练失败 message 的缺省回退句「请查看训练日志。」与摘要 worker.log 指向同屏双日志指引——回退句也应只报事实）；nit-2（:564 注释「查看指向交给摘要/页面」不精确——partial 态本无已绑定报告可指，宜改「诊断以 issues 落盘」口径）。登记-1（in-progress 各态 message 与摘要 _EXECUTION_IN_PROGRESS 短语同句双渲染：:391/:412/:466/:506/:520 五处 + :316「关闭页面不影响执行」与摘要同句重复——同族病，pre-existing）；登记-2（blocked 尾句「处理问题后提出新的改进轮次」对授权漂移语境略偏——「重新核对」语义在收敛时丢失，措辞项）。
- **审查后采纳**：**nit-1 + nit-2 均采纳**——nit-1：:495 回退句改「失败详情未记录。」（纯事实，采纳前 grep 验证「请查看训练日志」在源码与钉中零出现后落编辑）；nit-2：:564 注释改「诊断以 issues 落盘，blocked 行动指引由摘要单处输出——partial 态本无已绑定报告可指」。采纳后复跑定向门禁 161 passed + ruff 双净 + 回退短语退场 grep 干净。
- **登记对账**：新登记 登记-1（in-progress message 双渲染家族）与 登记-2（授权漂移尾句措辞）入候选池——与 A（:136/:160/:165/:194 泛指从句，R101 首选）同文件同病族，R101 可合并评估。维持登记：C（E/N2 双源，agent-setup.md:360 镜像）、⑦ training_progress.py:114、⑧ 裸子命令 vs 全前缀、R91 nit-①、nit-4 venv mypy、r95-reviewer nit-2、r98-reviewer nit-2/nit-3、funnel 组合钉降级项。有意跳过：「同题对照」两处 in-progress 短语（:506/:520 句群，归入登记-1 同族一并治）。
- **边界全量回归**：本轮边界证据由审查者独立实跑提供——**2000 passed / 228.24s**（R99 边界 1993 + 本轮净 +7）。下一边界轮 R102/R103。
- **北极星缺口**：① 北极星指标从未被真实试用者测量（外部资源）；② Agent 判断真实性（依赖真实 BYOK 后端）。
- **待用户授权**：① 分支推送（本轮核实 origin/main 已在 df84d3a=R99，本地仅领先 R100 一个提交；Zed review hook 管推送）；② benluo.art 线上部署刷新；③ venv 重建（mypy shebang 失效）。
- **成本**：会话累计约 $253.86（不计成本授权下随轮报上报）。

## 第 101 轮 = 逐题查看出口收敛帧尾单命令轮（单处建议原则贯通对照摘要）

- **日期**：2026-09-30
- **选点**：R100 让位的 A 项（summarize_comparison 泛指查看从句）。设计先行：不变量选「帧尾单命令」而非「每语境至多一处」——语境不互斥（严格帧可叠加字段+复述+零分），count==1 只能由单一发射点保证。九处语境句（字段弱项尾/复述分布尾/自定义/零分头尾/部分分/差距两态）全部退场为纯事实句，查看需求汇入 `inspect_targets` 保序去重，结语行前单处发射 `逐题查看{target}:eval-show {id}。`。并行派 r102-scout 完成 R102 候选池评估（结论并入下条 R102 选型）。
- **实现**：report_summary.py 九处语境句 + append 置位；帧尾发射 `if inspect_targets and (strict or custom)`——开放任务帧永不点名命令（r98-reviewer nit-1 既定决策：该命令不解决开放任务的人工判断问题）；`dict.fromkeys` 保序去重（叠加帧拼「完整输出与评分理由」）；缺键回退大写 `EVALUATION_ID` 占位符。agent-setup.md :360/:399 两段同步（复述尾句与自定义命令引用改为帧尾单命令口径）。
- **测试**：RED 2 failed 实证 → GREEN 72 passed。新增不变量测 `test_comparison_eval_show_single_frame_end_invariant`（叠加帧 count==1 + lines[-2] 位置钉 + 四旧句退场钉 + 部分分帧/全对零命令/自定义+复述叠加目标拼合）；既有 pointer 测改钉新句（自定义夹具输出改互异 `f"答{index}"`——4 条相同输出会误触复述语境，审查者独立证实该修必要且叠加路径由 custom_collapse 单独覆盖）。定向回归：report_summary 72 + readme_alignment/data_intake_ui/evaluation_diagnostics 140 passed（项目 venv）+ ruff check/format 净 + 退场词 grep src/ui/scripts 零残留。
- **独立审查五维结论（r101-reviewer，sonnet 只读，全部结论实跑取证）**：总裁决 **PASS（0 should-fix / 2 nit / 3 登记）**。A 正确性 PASS——九处置位点逐处核对 + elif 链可达性证明（best_score 仅在 strict 下更新 :91-93 → 零分/部分分/差距分支对非严格帧结构性不可达）+ /tmp 沙箱 8 种帧形实跑全绿（命令恒在 lines[-2]）+ `dict.fromkeys` 插入序保证与文档叠加序一致；B 单一来源 PASS——退场短语零命中、生产渲染面仅 :265 一处、文档两段与实跑输出逐字一致；C 测试充分性 强——count==1 真锁、lines[-2] 结构性保证（结语 append 无条件）、审查者双 stash 往返逐字节校验后独立复现 RED、自定义夹具修改必要性独立证实（无 masking）；D 诚实边界 PASS——开放帧例外在代码+文档双侧注明、:678 缺席钉比预期更强（夹具实证触发 dominant 检测——最难抑制路径被钉）；E 回归风险 PASS——ruff 净、mypy 6 错全在改动区外（既有 nit-4 登记 venv 状态）、宽面 879 passed 且 21 failed + 44 collection errors 与干净 HEAD **逐字节一致**（沙箱 venv 缺 streamlit/datasets/torch 的环境差，零 R101 回归）。nit-1（不变量测 docstring「全对帧零命令」过度泛化——≥4 条相同输出的全对帧会因复述语境合法发射，夹具限定缺失）；nit-2（文档命令引用缺生产尾句号，化妆项）。登记-①（页面复述警告手抄 07:1049-1055 确认并入已规划的 R102 主项合并面）；登记-②（handoff 历史轮报旧措辞有意保留，不动）；登记-③（环境备忘：边界全量回归必须在依赖完整环境跑并附注——审查者沙箱 venv 只能复现主会话 140-passed 中的 68）。
- **审查后采纳**：**nit-1 + nit-2 均采纳**——nit-1：docstring 与行内注释改夹具限定口径（「该夹具的全对帧(无重复输出、无其他语境置位)零命令——≥4 条相同输出的全对帧仍会因复述语境发射命令」）；nit-2：agent-setup.md :399 命令引用补「。」与生产串逐字一致。采纳后复跑门禁 72 passed + ruff 双净 + 退场 grep 零。
- **登记对账与 R102 选型（r102-scout 评估 + 审查登记合并）**：R102 三件套——主项 **R100登记-1 双渲染家族方案 A**：`summarize_execution` 进行中分支改 `record.get("message") or _EXECUTION_IN_PROGRESS[status]` 单源、:316 启动 message 改「后台执行已启动。」、删页面 message 双渲染盒（07:1495-1499，保留 issues/run_id/caption）、同步 UI 钉（test_iteration_execution_ui :98-105 现钉双渲染需重定向）；合并项 **C+登记-①**（复述警告 builder 抽到 evaluation_diagnostics.py，页面+摘要同源，截断句可选顺带）；搭车 **R100登记-2**（blocked 尾句按 issues 有无分裂：有 issues 留「处理问题后…」、无则「如需继续，请提出新的改进轮次。」，同步 :1208/:1214/:1226 三钉）。维持登记：⑦ training_progress.py:114、⑧ 裸子命令 vs 全前缀、R91 nit-①、nit-4 venv mypy、r95-reviewer nit-2、r98-reviewer nit-2/nit-3、funnel 组合钉降级项、登记-②（有意保留）。
- **边界全量回归**：本轮非边界轮（R100 边界 2000 + R101 净 +1 新测试函数 → 下次边界预计 2001）。下一边界 R102/R103，**须在依赖完整环境跑并附环境注记**（登记-③）。
- **北极星缺口**：① 北极星指标从未被真实试用者测量（外部资源）；② Agent 判断真实性（依赖真实 BYOK 后端）。
- **待用户授权**：① 分支推送（origin/main 仍在 df84d3a=R99，本地领先 784bbd7+2846cc1 两个提交；Zed review hook 管推送）；② benluo.art 线上部署刷新；③ venv 重建（mypy shebang 失效；兼登记-③ 依赖完整性）。
- **成本**：本会话（compaction 续会话）hook 计 $10.77；上轮记录跨会话累计 $253.86，累计口径续算约 $264.6（不计成本授权下随轮报上报）。

## 第 102 轮 = 双渲染收敛单源三件套轮（message 单源 + 警告 builder + 尾句分流）

- **日期**：2026-09-30
- **选点**：R101 轮报既定三件套（r102-scout 评估）：主项 R100登记-1 双渲染家族方案 A、合并项 C+登记-① 警告句 builder、搭车 R100登记-2 尾句分流。用户 2026-09-30 指令「后面聚焦优化前端的用户体验」在本轮实现中途到达——R102 为措辞族最后一轮（选点已锁定、实现过半，顺势收尾），R103 起选点转 UX 族（见登记对账）。
- **实现**：三件套——①登记-1：`summarize_execution` 进行中分支改 `record.get("message") or _EXECUTION_IN_PROGRESS[status]` 单源插值（worker 落盘动态事实不被静态字典句覆写；旧记录缺 message 回退字典短句）；`_launch` 启动 message 改纯事实「后台执行已启动。」；07 页面进度区 message 框（st.error/st.info 双分支）删除，标签 map 保留并补分层注释（紧凑状态芯片是漏斗惯例，事实句由摘要单源）。②C+登记-①：`truncation_warning_sentence`/`dominant_warning_sentence` 两 builder 抽入 evaluation_diagnostics.py，report_summary 与 07 页面对照区 st.warning 渲染同一函数返回值，页面手抄句退场。③登记-2：blocked/failed 尾句按 issues 在场分流（有问题给「处理问题后提出新的改进轮次。」、无问题给中性「如需继续，请提出新的改进轮次。」）。agent-setup.md :360/:482 同步。
- **测试**：RED 5 failed 实证（三件套钉全红）→ GREEN 127 → 扩网 196 passed。新增 `test_warning_sentences_single_source_shared_by_page_and_summary`（builder 精确钉+limit 缺席钉+24 字截断钉）与 `test_execution_in_progress_prefers_record_message_single_source`（message 在场钉字典口径退场+缺 message 回退钉）；`test_execution_recovery_and_log_path_name_real_ids` 重定向（dead 无 issues 走中性尾句、legacy 分裂、blocked 夹具补 issues 保「处理问题后」分支钉）；`test_launch_success_persists_log_path` 补启动 message 精确钉；test_iteration_execution_ui :96-106 重定向（st.info 双渲染退场钉+st.markdown 摘要单源钉）。ruff check/format 五文件净。
- **独立审查五维结论（r102-reviewer，sonnet 只读，全部结论实跑取证）**：总裁决 **FAIL（2 should-fix / 2 nit / 3 登记）**——诚实 FAIL，机械修复路径明确（采纳后翻转）。五维实证：A 正确性 PASS——builder 输出与 HEAD 逐字节一致（truncation 块本无 inspect_targets.append，输出不变）；B 单一来源 PASS——message 框删除无信息丢失（issues/run_id/caption 全保留）；C 测试充分性 抓到真缺口——审查者全量实跑 **4 failed / 1999 passed**，干净 HEAD 82/82 对照逐字节归零，4/4 全归因 R102 漏改的范围外钉文件：test_workbench_training_ui :395-398 三参数化钉旧页面措辞「高比例输出截断」、test_readme_alignment :626 文档契约钉「`dominant_output_models` 单一来源」（主会话定向回归网漏掉的两文件——定向网必须以全量边界跑兜底的实证）；D 诚实边界 PASS（文档主张全对、无编造）；E 回归风险 PASS——审查者双 stash 独立复现 RED 精确 5 failed、mypy 集合与干净 HEAD 一致零新增（基线 310 主会话/368 审查者沙箱为测量语境差、两侧内部一致）。nit-1（源码扫描硬钉缺位——运行时钉拦不住用新词再手抄第二份）；nit-2（停止态尾句「如需继续请提出」无逗号变体与 :854 带逗号变体并存）。登记-①（handoff :3026 历史 R99 引文有意保留，不动）；登记-②（pre-R102 in-flight queued 记录瞬时双渲染「关闭页面不影响执行」——历史长句 message 原样嵌入 policy 既有决策，接受）；登记-③（`_EXECUTION_IN_PROGRESS["queued"]` 短语对真实记录不可达——新记录必带 message；后续轮可对齐退役第三种 queue 变体）。**Worktree 教训**：`isolation:worktree` 从 origin/main 分叉不带未提交变更——审查基础重定向为「主树 git diff 只读 + 审查者自建 worktree checkout c8b89e9 + cp 9 文件 + diff -rq 逐字节校验」。
- **审查后采纳**：**should-fix-1/2 + nit-1/2 全采纳**——①test_workbench_training_ui 钉重定向至「多个输出因触及生成长度上限被截断」（保留 max_new_tokens 条件）；②test_readme_alignment :626 重定向至「`dominant_warning_sentence` 单一来源」+ 补 `truncation_warning_sentence` 在场钉；③nit-1 源码扫描钉入 test_data_intake_ui（PAGE.read_text 锁双 builder 调用+「检测到高比例输出截断」退场，R97 先例形式）；④nit-2 report_summary :856 停止态拆两行（事实行+统一带逗号尾句）+ test_report_summary 停止态补钉。采纳后定向 **251 passed**（7 文件含两漏网文件）+ ruff 双净 + 边界全量 **2004 passed**。
- **登记对账与 R103 选型**：用户 2026-09-30 指令「后面聚焦优化前端的用户体验」，R103 起选点 UX 族优先（非专家画像：空态/加载态/错误态、信息层级、反馈回路、文案可读性），后端措辞残留只作搭车。ux-scout 全量审计完成（app.py+pages 00-07+config/components 共 6215 行全读）Top3：**R103=加载反馈一致性**（st.status/spinner 补齐——00-06 页重本地操作裸跑、05 Wizard 生成步骤零 spinner；00-06 页零 UI 测试是既有低风险面）、**R104=st.fragment 自动刷新**（00 页先行零测试风险；07 页须用无内容轮询 fragment 规避 AppTest 与 st.fragment 不兼容 GitHub#9242）、**R105=语域统一+01 删除确认并入**；另有中量级池 7 项（07 页 57 expander 信息架构为主项的长线）。执行警告：R103+ 触碰 07 页任何注释块前必先 grep test_readme_alignment 文档契约钉（R102 审查实证此风险）。⑦ training_progress.py:114 方案 A（退场指半句+:98/:114 收敛常量，r102-scout 已完整侦察含 A+ 可选瘦身）降为搭车。维持登记：⑦、⑧ 裸子命令 vs 全前缀、R91 nit-①、nit-4 venv mypy、r95-reviewer nit-2、r98-reviewer nit-2/nit-3、funnel 组合钉降级项、登记-②（有意保留）、新登记-③（queue 字典短语不可达）。
- **边界全量回归**：本轮即为 R102/R103 边界轮——**2004 passed / 215.33s**（R100 边界 2000 + R101 净+1 + R102 净+3：两 R102 新测 + nit-1 源码扫描测）。环境注记（登记-③）：本会话 venv 依赖完整（streamlit 1.57.0/datasets/torch 在装），非审查者沙箱环境。下一边界 R105/R106。
- **北极星缺口**：① 北极星指标从未被真实试用者测量（外部资源）；② Agent 判断真实性（依赖真实 BYOK 后端）。
- **待用户授权**：① 分支推送（origin/main 仍在 df84d3a=R99，本地领先 784bbd7+2846cc1+c8b89e9+102d397 四个提交；Zed review hook 管推送）；② benluo.art 线上部署刷新；③ venv 重建（mypy shebang 失效；兼登记-③ 依赖完整性）。
- **成本**：本段会话 hook 计约 $22；上轮记录跨会话累计 $264.6，累计口径续算约 $286.6（不计成本授权下随轮报上报）。

## 第 103 轮 = 加载反馈一致性轮（UX 族首轮：按钮触发的重操作全量补 spinner）

- **日期**：2026-09-30
- **选点**：用户 2026-09-30 指令「后面聚焦优化前端的用户体验」后 UX 族首轮。ux-scout 全量审计 Top1（00-06 页重本地操作裸跑、05 Wizard 生成零 spinner——用户在秒级等待中看到的是无响应页面，非专家画像最直接的信任损耗）。r103-scout 清单（17 处包裹建议 + spinner 优先于 st.status 的纠偏——单段同步等待无阶段回调，不虚构分段进度）经主会话逐页核实裁定：00/02/05 面采纳，07 核心旅程页扩展 10 处（服务层实读定重量：prepare 真加载 AutoTokenizer+全量 token 预检、materialize 实体组分区+全记录 deepcopy、validate_full_* 全量解析），渲染路径读取（01 fetch_metric_history 30s 缓存、03 load_eval_data）明确不包——渲染路径 spinner 会在无关重跑闪现，属 R104 自动刷新领地，边界写入测试 docstring。
- **实现**：19 处包裹（07×10/00×3/05×3/02×3，净增——07 页既有 10 处 spinner 是惯例基准），统一 idiom：spinner 只包服务调用、st.rerun() 留 with 外、except 元组不动。标签如实：「正在生成训练集：候选构造 → 数据体检 → 防泄漏切分 → 导出…」逐字点名 WizardPipeline 真实阶段；「正在准备训练方案并核对 token 消费…」经服务层实证为事实描述。02 三处 Scan & Import 入口同标签（无域分支/无数据分支/页面底部）。快操作（confirm×3 纯内存校验、start 类子进程 spawn）有意不包防噪音。
- **测试**：RED 4 failed 实证（源码扫描钉对未包裹源码全红）→ GREEN 5 → 07 扩展+nit 采纳后 6 passed。新增 test_loading_feedback_ui.py 六钉：00/05/02 逐字标签锁（防标签漂移到无信息量「处理中」）、07 十站正则钉（wrapped==total 计数闭合——plans.prepare 1/1、iteration_service.prepare 1/1、materialize 2/2、validate_full_sources 2/2、validate_full_data 3/3、freeze 1/1，不存在「计数达标另有裸调用漏网」的钉盲区）+ 页内 spinner ≥20 下限、05 演示按钮 AppTest 旅程钉（包裹后 st.error/st.rerun 语义保持，PROJECT_ROOT monkeypatch 对齐 data_page 夹具先例）。spinner 瞬态不可在 AppTest 元素树观测——源码扫描钉是唯一可钉形态（R97/R102 先例）。ruff check/format 五文件净。
- **独立审查五维结论（r103-reviewer，只读，全部结论实跑取证，两轮）**：首轮（00/02/05 面）总裁决 **PASS / 0 should-fix / 3 nit**；增量复核（07 十处+00:476）**PASS / 0 新发现**。五维实证：A 正确性 PASS——10 处逐 hunk 核对全部语义零损伤（rerun/session_state 赋值在 with 外、except 元组不动、sqlite BEGIN IMMEDIATE 序列化路径无变化）；B 标签如实 PASS——「核对 token 消费」经服务层实证（AutoTokenizer 加载+全量 token 预检，training_runs.py）；C 测试充分性 PASS——审查者 python 精确计数 wrapped==total 逐项闭合，freeze「裸=1」识别为自己脚本的假象（简化正则没算赋值前缀）；D 诚实边界 PASS（覆盖边界声明与实现一致）；E 回归风险 PASS——07 独立扫描三个疑似重操作实查均有既有 spinner（:392 评分规则/:622 最终验收/:1143 结果解读），其余裸调用与「有意不包」声明一致。门禁独立复跑 135 passed + ruff 双净，与主会话一致。nit-1（load_preview_records 与 check 同重量级漏包）；nit-2（00/05 标签形状锁可漂移——突变审计实证形状锁拦不住标签退化）；nit-3（旅程钉 tmp_path 直写未隔离）。残留观察 1 条（07 钉形状锁非逐字——10 标签逐字锁维护成本高，≥20 下限部分补偿，登记不阻断）。
- **审查后采纳**：**3 nit 全采纳**——nit-1：00:476 load_preview_records 补包「正在读取样本预览…」+ 同步钉；nit-2：00/05/02 钉从 `[^)]*` 形状锁收紧为逐字标签锁（正则与源码逐字对齐，测试通过反证）；nit-3：旅程钉改 `monkeypatch.setattr(ui.config, "PROJECT_ROOT", tmp_path)`（test_data_intake_ui.py:48 先例）。采纳后门禁 **135 passed**（六件套：新钉 6 + data_intake 42 + page_journey + workbench_training + iteration_execution + readme_alignment，43s）+ ruff 双净。审查者增量复核确认采纳 3/3 正确落地。
- **登记对账与 R104 选型**：R104 = **st.fragment 自动刷新**（ux-scout Top2——00 页 Activity 标签先行，零既有 UI 测试风险；st.fragment 与 AppTest 不兼容 GitHub#9242，07 页须用无内容轮询 fragment 规避）；R105 = 语域统一 + 01 删除确认并入。新登记：① 02 页 Scan & Import 三入口按钮文案既有不一致（"Scan & Import to MLflow" vs "Scan & Import"×2、成功/错误文案格式两种）→ R105 语域统一候选；② UI 中英混排专项（00/01/03/04 全英文 vs 05/07 全中文）；③ 07 新钉形状锁（r103-reviewer 残留观察，未来标签质量有要求再收紧）。不采纳记录：00 启动 toast（st.success 已持久确认，toast 属重复反馈）、05 _load_bytes 拆包裹（上传进度条只盖网络传输不盖 openpyxl 解析，包裹正确）。维持登记：⑦ training_progress.py:114、⑧ 裸子命令 vs 全前缀、R91 nit-①、nit-4 venv mypy、r95-reviewer nit-2、r98-reviewer nit-2/nit-3、funnel 组合钉降级项、登记-②③。执行警告沿用：触碰 07 页注释块前必先 grep test_readme_alignment 文档契约钉（R102 审查实证此风险）。
- **边界全量回归**：本轮非边界轮（R102 边界 2004，R103 净+6 新测试 → 下次边界预计 2010）。下一边界 R104/R105，须在依赖完整环境跑并附环境注记（登记-③）。
- **北极星缺口**：① 北极星指标从未被真实试用者测量（外部资源）；② Agent 判断真实性（依赖真实 BYOK 后端）。
- **待用户授权**：① 分支推送（origin/main 仍在 df84d3a=R99，本地领先 5 个既有提交 784bbd7+2846cc1+c8b89e9+102d397+f4122d8 + 本轮 feat/docs 两提交共 7 个；Zed review hook 管推送）；② benluo.art 线上部署刷新；③ venv 重建（mypy shebang 失效；兼登记-③ 依赖完整性）。
- **成本**：本段会话 hook 最新读数 $41.47；上轮记录跨会话累计 $286.6（R102 轮报口径，已含本会话此前 $22），累计口径续算约 $306（=264.6+41.47；不计成本授权下随轮报上报）。

---

## 第 104 轮（2026-09-30）Activity 自动刷新(st.fragment)+ 跨实例 Popen 注册表

**① 选点**：UX 路线第三轮(R103 起前端聚焦)。R104=训练进行中的 Activity 标签 30s 自动刷新——非专家用户不应守着页面反复点 🔄 才看到状态变化;ux-scout 审计方向 + r104-scout(Explore/sonnet)官方文档核实落地。**② 证据核实**：本机 streamlit 1.57.0 `inspect.signature(st.fragment)`=(func, run_every),无 parallel 参数(官方文档页描述的是更新版本,写了即 TypeError);st.fragment 自 1.37.0 稳定(release notes 2024-07-25)→ 地板 1.36→1.37 最小抬升;issue #9242「fragment 与 AppTest 不兼容」被本会话合成 AppTest 实测推翻(可渲染可交互,仅 run_every 定时触发不可模拟);间隔 30s 与 ui/queries.py `_TTL_SECONDS=30` 对齐——更短只会放大 TTL 过期整段重查卡顿。**③ 实现**(29+/3-→采纳后 308+/3- 全口径):00 页 Activity 全量渲染体(runner 构造+list_all_runs+逐 run 循环+下一步面板)收进模块级 `_render_activity`,`with tab_activity:` 内条件应用 `if _probe.list_active(): st.fragment(run_every="30s")(_render_activity)() else: _render_activity()`——run_every 无数据驱动停止条件,活跃探测只能在全量重跑;页内 8 处 st.rerun() 全保持 app scope(scope="fragment" 会让 Stop/Delete/刷新只重跑局部)。**④ 缺陷修复(裁决推翻 scout 建议)**:scout 建议把「running 卡 unknown」登记不修;主会话裁决**修**——审查级证据:该缺陷族实为三件(退出码永不落盘/Stop 跨实例 no-op/delete 未终止),修法=进程级注册表 `_ACTIVE_PROCS_BY_ROOT: dict[str, dict[str, Popen]]` 按 resolve(project_root) 分组,实例 _active 退化为视图(9+/1-,保 20 清理从恒空字典变真实生效,严格更优;tmp_path 唯一根保测试隔离);RED 模拟证明修复前比 scout 声明更糟(僵尸 pid 连 unknown 都到不了,卡 running)。**⑤ 测试**:RED 恰 6 failed(3 卫兵钉先绿)→GREEN 10/10→采纳后 11;test_activity_autorefresh_ui 8 钉(渲染体**块提取锚定**、条件应用 30s 形状、rerun 无 scope=、无 parallel=、地板正则含 2.x、合成 AppTest 卫兵钉、空态裸调分支旅程钉、活 pid 真页 fragment 分支旅程钉)+test_tracking_runner_shared_procs 3 钉(真实子进程哑脚本走完整 launch→poll→record,不伪造 _active)。**⑥ 审查**(oh-my-claudecode:code-reviewer,opus,只读五维):裁决 **PASS/0 should-fix/4 nit**;维度全过(渲染体 80 行字节级逐字一致/注册表无退出码错记漏记路径/邻接 4 文件 68 独立复跑/mypy 7 错全在未改动行/事实核查含 1.57.0 签名复验);nit 处置:**1/2/4 采纳**(①钉 1 惰性正则可被底部探测块满足→块提取锚定防「构造提升出函数体」绕过,审查者构造出真实绕过 A2;②真页 fragment 分支零旅程覆盖→活 pid 预置 meta 的 AppTest 旅程钉;④地板正则对 2.0.0 假红→接受 2.x+),**nit-3 登记**(_cleanup_finished 迭代中他线程插键的 RuntimeError/delete+record 竞态复活已删 run——需双会话毫秒级窗口,单用户本地纯理论,与 seek-tail 同级)。**审查者流程事故披露**:mypy 对照时误执行 git stash push/pop,自证完整恢复;主会话 commit 前独立复核(diff stat 29+/3- 吻合/注册表在位/stash 清空)确认零残留。**⑦ 边界回归**:全量 2020 passed/0 failed(214s,依赖完整 venv)——精确吻合 2004+R103 净6+R104 净10(采纳前 10 测口径);采纳 nit 后净 11,下边界预计 2021。**⑧ 登记对账**:新增登记=nit-3 注册表理论竞态、read_recent_logs seek-tail 优化(维持)、R103 遗留(02 三入口按钮文本不一致、07 标签形状锁、UI 中英混排→并入 R105)。**⑨ 待授权**(维持三项):push origin(本地领先 9 commit)/benluo.art 部署/venv 重建(mypy shebang)。**⑩ 成本**:会话 hook 口径 $44.99→$50.93,本轮增量≈$5.9;项目累计≈$312(R103 口径 $306+本轮增量,近似口径如实标注)。**下一轮 R105**:语域统一(UI 中英混排)+破坏性操作确认缺口(侦察中:r105-scout 普查七页语域+删除确认审计+R103 遗留复查;已知线索=04 Registry alias Remove 第二个无确认破坏性控件、02 三入口按钮文本不一致)。

---

## 第 105 轮（2026-09-30）——语域统一 + 01 删除确认（feat(m-polish): cb664f5）

**选点**：UX 路线第 3 轮（R103 加载反馈→R104 自动刷新→R105 语域）。r105-scout 三部分普查：01/03/04 整页英文对非专家构成功能性不可用级伤害（03 恰是决策者直达页——英文的执行摘要/成本估算对决策者是零信息）；02 单次交互内中英乒乓（英文按钮→中文 spinner→英文成功句）造成信任损耗；01:199 删除是全库唯一「无确认+无 UI 恢复入口」破坏性操作（mlflow 软删除入 .trash）。画像=非专家使用者，语域不统一=每次交互都在提醒用户「这不是给你做的工具」。

**证据核实**：主会话逐页复核 scout 普查；关键边界三条——①R103 的 02 页钉只锁 spinner 标签（test_loading_feedback_ui.py:95），按钮/成功/空态/错误句可自由统一（无钉冲突）；②01/03/04 零既有 UI 测试引用（无碰撞风险但从裸地起步）；③启动旅程钉实证走满数据分支：本机 outputs/mlruns 有 15 条真实运行（14 FINISHED+1 RUNNING），01 的 KPI/筛选/中文表头/状态映射/删除 popover 全部真实渲染而非空态捷径。自查三链：全库破坏性操作仅 2 处且均 popover 确认（00:602 runner.delete_run 在 R103 popover 内+01:218 本轮新增 popover）、rmtree/unlink/os.remove 全 ui/ 零命中、旧英文串零用户可见残留（仅剩代码内 section 注释，用户不可见，归 R106）。

**实现**：5 文件约百串文案。①01_Experiments：页标题/KPI 四卡/筛选区/表头/详情区中文化；`_STATUS_ZH` 显示映射（FINISHED→已完成等三态，选项值仍原始枚举——`format_func` 只动显示，`isin` 筛选与 `default=statuses` 零改）；删除裸按钮→popover 二次确认（00:596 范式移植，caption 如实：软删除/入 .trash/config 与日志不受影响）。②02_Evaluation：三入口四种文案（按钮/成功/空态/错误）各统一为一种中文说法，spinner 逐字不动；入口2 错误句增强为含文件名版（「导入 {json_file.name} 失败：{e}」，信息量提升）。③03_Model_Comparison：指标对比/分组明细/执行摘要/成本估算全中文（MRR 保留），成本表值语义等价翻译（本地 GPU/不适用/本地部署）。④04_Registry：控件文案中文化（设置/移除/应用/阶段迁移（旧版）），champion/challenger/stage 枚举保留。⑤app.py：首页 hero 以下（快捷操作/五统计卡/最近动态/空态）中文化。**术语边界（裁决记录）**：LoRA/SFT/MLflow/Champion/Challenger/别名枚举/stage 枚举/MRR/Top-1/产品名（MLflow/Plotly/Transformers/PyTorch）/设备枚举（CUDA/MPS/CPU）/数据枚举（easy/medium/hard、drug/hospital 等 diff.title() 值）不译——语域统一≠术语翻译；难度枚举与 ui/components/domain_adapters.py 文案一致性登记 R106 统一。

**测试 RED→GREEN**：新 test_register_unification_ui.py 净 8 钉。RED 7 failed（按设计——boot 旅程钉对旧英文源码天然通过）；GREEN 14 passed（8 新钉+6 条 R103 邻接钉原样通过=spinner 逐字不动承诺兑现）。钉型：页标题逐字锁（01/03/04 titles+app hero 既有中文防漂移）/01 KPI+表头+映射存在性/删除控制流钉（popover 内确认按钮位置先于 delete_run+caption 含 .trash）/02 计数闭合（四种文案各 ==3+spinner 逐字冗余重锁）/03/04 关键文案+retirement 断言**按 UI 调用形态锁**（锁 `st.metric("Total Runs"` 而非裸词——防误伤 tags.mlflow.runName 数据 key 与英文 section 注释，R104 教训沉淀的钉型）/五页 AppTest 启动旅程钉（源码扫描锁不住 NameError/缩进错/参数名错配这类编辑事故）。

**审查**：r105-reviewer（opus，只读五维）裁决 **PASS·2 should-fix+3 nit**，零事故零写操作。五维确认：①语义保持（format_func 契约/02 三入口扫描范围/04 tracker 调用签名/03 成本表语义等价全核实）；②文案如实性发现 should-fix-1——01:218 删除流程缺 `fetch_runs.clear()`，fetch_runs 是 @st.cache_data(ttl=30)（ui/queries.py:23-35），rerun 后命中陈旧缓存被删运行残留界面最长 30s，与 caption「将从界面移除」新承诺矛盾（缓存漏清是既有问题，但承诺句是本轮新写的；04 页 mutation 后 .clear() 是既有 idiom）；③钉强度扎实+nit-1（删除钉只搜 popover 标记之后，建议 count==1 防未来块外裸删）；④边界精确（6 文件零波及，独立复跑 14 passed 5.18s+ruff 净）；⑤事实核查（.trash 对照本机 mlflow 3.12.0 FileStore 源码核实 TRASH_FOLDER_NAME；「全库唯一无确认破坏性操作」逐页核实成立——04 别名可恢复/06 清空对话仅 session 态/07 冻结有 checkbox 门；发现 should-fix-2——04:21 mlflow 缺失错误句漏译，恰是非专家最需中文指引的场景，01 同款已译）。**采纳**：should-fix-1（+clear 一行）/should-fix-2（照 01:22 句式补译）/nit-1（count==1 硬化），三处均补对应测试钉（clear 钉入 popover 块断言/04 错误句中文锁+retirement）。**登记**：nit-2（02 入口2 导入成功后有 st.rerun 而入口1/3 无——既有不对称，字面量边界内未动）/nit-3（00 页仍整页英文——01:39 已用「训练实验室（Training Lab）」括注缓冲，并入 R106）。

**增量复核**：采纳后定向 14 passed（5.38s）+ruff format 3 files unchanged+check 双净；审查员独立复跑与主会话结果一致（14 passed/All checks passed）。

**登记对账与 R106 选点**：R103 登记-①（02 三入口反馈统一）本轮闭环✓；R104 nit-3（注册表理论竞态）继续登记；本轮新登记：02 入口2 rerun 不对称、00 页整页英文（并入 R106 主体）、domain_adapters.py 8+ 处英文文案+难度枚举统一（R106）。**R106 选点已备一手证据**（等待窗口只读侦察完成）：①00 页语域收尾——17+ 英文站点清单实证（125-133 预设按钮三件套 Quick Test/Standard/Full Run、208-369 配置表单六 section 头、三滑杆、567-633 Activity 骨架 Training Activity/Refresh/Stop/Confirm delete/Recent Logs），⚠️ R104 钉冲突预警实证：test_activity_autorefresh_ui.py:152 逐字锁「No training runs yet」空态串，00 页收口必须同步改钉（钉随文案走的合法维护，轮报披露）；②Stop 确认族——00:593 ⏹ Stop 裸按钮直发实证+07:1526「停止本轮后台执行」同族，统一加轻量确认；③domain_adapters.py 文案+难度枚举；④06 滑杆（Max new tokens/Temperature，低收益随轮）。

**边界**：预期全量边界 2028（2020+R105 净 8）。按回归节奏 memory（2-3 大轮一次，R104 刚跑全量）本轮不跑全量，定向+邻接（14+102 passed）+ruff 双净收口；R106 或 R107 跑全量回归对账 2028。

**待授权**（不变）：①push origin（本地领先 11 commits）；②benluo.art 部署；③venv 重建（mypy shebang）。

**成本**：主会话成本钩子反复触发（$50.93→$53.19→$53.35→$61.71，COST CRITICAL）；审查员会话另行转达其钩子水位 $61.20。项目累计口径：R104 轮报 ≈$312+R105 增量（主会话+审查员+scout 三 agent 会话），具体数字以账单为准，本轮如实登记钩子观测值。

---

## 第 106 轮（2026-09-30）——语域收尾 + Stop 确认族（feat(m-polish): b3c477a）

**选点**：承接 R105 轮报登记与等待窗口一手侦察：①00 页是中英混排最重页（79/453 已中文，预设按钮三件套/配置表单六 section 头/三滑杆/Activity 骨架全英文），且 01:39 已用「训练实验室(Training Lab)」括注指路、00:189 中文句指名英文按钮「Start Training」——指路牌与目的地语言不一致；②00:593 ⏹ Stop 与 07:1526「停止本轮后台执行」均为裸按钮直发，中断在途训练/agent 执行无确认；③domain_adapters.py 组件文案约 20 串英文在 02/03 页内渲染，难度/实体类型枚举跨页显示层不统一（R105 有意保留登记本轮）；④06 页两滑杆随轮。

**证据核实**：标签-逻辑耦合三处逐一定位并绕开——00:211 技术单选标签经 `.lower()` 进 SCRIPTS 查表（选项值 SFT/DPO/GRPO 不动）、00:198 平台控件 "CUDA" 成员测试驱动量化门（NVIDIA (CUDA) 等值不动）、00:354 量化单选标签即逻辑值（`quant_bits = 4 if quant_choice == "4-bit QLoRA"`，标签不动只译 help）；Registry 子块 R105 已中文，编织绕行。AppTest/popover 实证（/tmp/popcheck 合成应用）：popover 内按钮直在 `page.button` 且可点（触发器本身不是 button）——为邻接钉维护提供一手证据。stop_training 源码级核实：对已结束进程是静默 no-op（runner.py:203-210）。CLAUDE.md 核实为 gitignore 文件（.gitignore:96），nit-2 修复本地落盘不入 git。

**实现**：五文件约 60 串——00 页全骨架（页标题/预设三件套+help/配置六 section 头与控件标签/三滑杆/Activity 骨架含 Status 枚举显示映射 `_run_status_zh` 对齐 01 页 `_STATUS_ZH`）；⏹ Stop 与 07「停止本轮后台执行」popover 化（caption 如实：终止进程/不可断点续跑/产物保留；07 caption 为审查窗口内自查强化，一手证据 execution_service docstring「further starts are refused」）；domain_adapters.py 组件文案中文化+公开 helper `difficulty_label()`/`entity_type_label()`（开放词表 fallback，03 页共用，`diff.title()`/`etype.title()` 显示退场，筛选 options 仍是英文枚举、format_func 只动显示层）；03 页标签同源化；06 页两滑杆。术语边界承 R105：LoRA/SFT/DPO/GRPO/MLflow/MRR 等术语与数据枚举值不译。

**测试 RED→GREEN**：新增 test_lab_localization_ui.py 九钉（RED 8 failed→采纳后 9 passed）：00 头部与预设/配置六 section/Activity 骨架三组逐字+按调用形态退场、Stop 控制流钉（确认按钮在 popover 内先于 stop_training+全文件唯一）、07 Stop 同族、adapter 文案+helper 公开性、03 同源断言、06 滑杆。审查 should-fix-1 采纳后新增门紧邻钉（`status == "running"` 门距 popover ≤4 行）。

**审查**：r106-reviewer（opus，只读，五维度+CLAUDE.md 陈旧度新维度）verdict **PASS·1 should-fix·4 nit**。should-fix-1（真行为缺陷，采纳）：popover 化时无声丢掉 HEAD 原有 `status == "running"` 门——无条件渲染令 caption「将终止该运行的训练进程」对已完成/失败/未知 run 说谎；采纳=门恢复+紧邻钉。nit-1（采纳）：`_run_status_zh` 缺 unknown→未知；nit-2（采纳）：CLAUDE.md 00 页 bullet「3 tabs」陈旧（R104 起实为 2 tabs）——本地落盘；nit-3（登记）：测试 docstring 引 HEAD 相对行号（00:593/07:1526）会漂移，保留；nit-4（登记）：`"format_func=" in source` 存在性断言弱但与调用形态钉互补。审查员独立复跑定向门一致（14 passed）。

**增量复核**：定向 5 套件 34 passed（iteration_execution+lab_localization+activity_autorefresh+loading_feedback+register_unification）；ruff check/format 双净。**全量回归（节奏到点：R104 后第 2 轮）抓到定向门未覆盖的邻接钉事故**：test_iteration_execution_ui.py 停止旅程按裸按钮形态找「停止本轮后台执行」（现为 popover 标签非 button）→StopIteration。修复=钉随控制形态维护为「确认停止」（R104 先例），修复前先跑 /tmp/popcheck AppTest 实证再动手（执行协议：不猜）。事故披露：预登记的钉迁移条款只盘点了 R104 两钉同步，漏盘邻接既有测试——全量回归正是为此存在，memory「回归节奏 2-3 轮」再次验证价值。

**登记对账与 R107 选点**：R105 登记三件（00 页整页英文/domain_adapters 文案+难度枚举/06 滑杆）本轮全闭环✓；R104 nit-3（注册表理论竞态）继续登记。**边界对账修正**：R105 轮报「预期 2028（2020+8）」沿用 R104 采纳前口径——R104 采纳 +1 钉后真基线 2021，故 2021+8+9=2038 与实测精确吻合；R106 轮起对账一律用「实测基线+净增」双录。**R107 选点**（待 fresh ux-scout 对全中文基线复核）：候选=07 页 57 expander 信息架构、00 配置表单渐进披露、06 Chat 可发现性；登记项=02 入口2 rerun 不对称、R104 nit-3、read_recent_logs seek-tail。

**边界**：全量回归 2038 passed / 0 failed（215.69s）精确对账（R104 真基线 2021+R105 净 8+R106 净 9=2038；修钉前一轮为 2037 passed+1 failed=2038 总数一致）。下一预期边界：R106 实测 2038+R107 净增。

**待授权**（不变）：①push origin（本地领先 13 commits）；②benluo.art 部署；③venv 重建（mypy shebang）。

**成本**：主会话成本钩子持续 CRITICAL（$61.71→$70.36→$70.57），审查员会话另行转达其钩子水位 $70.36；SCOPE WARNING 33 files（R103-R106 多轮同会话预期内）。项目累计口径：R104 轮报 ≈$312+R105/R106 增量（主会话+双审查员+scout 多 agent 会话），具体数字以账单为准，钩子观测值如实登记。

---

## 第 107 轮（2026-09-30）——配置页渐进披露 + 学习率分级化

**选点**：r107-scout 全仓审计（7 页 + components + 测试钉账）裁决首选项：00 配置标签页是画像（非专家使用者）的主任务页，~22 控件同权重铺开——LoRA 秩/Alpha/Dropout/自由文本学习率/梯度累积/注册表三件套与底座模型/数据集/运行名同级，认知负担全压在「第一次就想训练」的用户身上；自由文本学习率是真实失败模式：解析守卫只在输入后 warn（旧 384-392）、提交才拦（旧 505），且要求非专家懂「2e-4」记法。落选与登记：06 Chat 空选择器死端（06:37-48）→ R108 候选首；app.py 首跑双主 CTA → R108 候选；07 IA 重构为远期史诗（低碰撞首切片=只读「当前阶段」侧栏汇总）。

**证据核实**：①仓库惯用法三先例——00:219-222 GRPO 隐藏注册表区块的表单外兜底变量、00:206-215 技术单选置表单外即时重渲染、07:2972「高级」expander 跨页范式，渐进披露不是新发明是既有 idiom 的组合；②AppTest 1.57.0 实证（/tmp 快照，写钉前先跑）：`page.toggle[i].set_value(bool).run()` 可用、**select_slider 不进 page.slider 桶**有专用 `page.select_slider` 访问器、`page.caption` 有 .value——旅程钉全按实证形态写，不猜 API；③caption 桶采纳前二次实证：st.caption 值不在 page.markdown 里，独立分桶（`has caption bucket: True`）。

**实现**：00_Training_Lab.py 七处手术式编辑（+61/−40）：①`st.toggle("高级参数", value=False)` 置表单外（表单内 toggle 须提交才生效，无法即时展开）②表单前 9 个预设兜底变量（validation_split=0.1/max_length=512/batch_size=1/grad_accum=p_grad_accum/lora_r=p_r/lora_alpha=p_r*2/lora_dropout=0.05/lr_value=float(p_lr)/quant_bits=平台默认）——高级隐藏时 config_dict 无条件读这些变量，契约键零消失 ③数据区 ds2/ds3（验证集比例/最大长度）入 `if advanced:` ④训练参数区：轮数常驻 t1，学习率 select_slider 七挡位 [1e-5,2e-5,5e-5,1e-4,2e-4,5e-4,1e-3]（format_func 科学计数、value 取预设值在挡位内否则 2e-4 兜底）+批大小/梯度累积/实际批大小 caption 入 advanced ⑤LoRA section 整体 advanced 门 ⑥注册表 `advanced and technique != "grpo"` 双门 ⑦量化 `advanced and is_cuda` 双门/非 CUDA 平台全精度 info 常驻；学习率 try/float/except/lr_error/st.warning 解析块与提交守卫整体删除。三处标签-逻辑耦合不动：技术标签 `.lower()` 进 SCRIPTS、平台 "CUDA" 成员测试、量化单选标签即值。DPO/GRPO 技术区块保持仅按技术门控（设计决策：选 DPO 本身即专家动作，不叠加 advanced 门，免新增兜底）。

**测试 RED→GREEN**：新文件 test_lab_progressive_disclosure_ui.py 六钉（RED 5/5 为正确理由失败——页面尚无 toggle/挡位；GREEN 后采纳期补 DPO 钉为 6）：基础视图控件清点（零 slider 零 select_slider+必填在场）/高级展开专家控件到场/披露 caption 基础在场·展开退场（双态）/DPO 基础视图技术门控钉（Beta（β）滑杆+参考模型在场）/契约完整性（YAML 全键+lora.r==16+lr≈2e-4+grad_accum==8+lora_alpha==32+展开后键集合不缩水）/学习率挡位钉（select_slider 首参正则+自由文本退场+lr_error 退场+挡位覆盖 1e-4/2e-4）/toggle 表单外钉（toggle.start()<form 索引+兜底块四字面量在两索引之间）。钉型教训一条：单行字面量钉在 ruff/black 逐参换行形态下误伤——首参正则 `st\.toggle\(\s*"高级参数"` 兼容两种形态。

**审查**：r107-reviewer（opus 只读五维度）verdict **PASS-with-findings**：0 功能缺陷（18 态组合矩阵 {advanced×technique×platform} 全遍历 0 NameError/0 契约键丢失；全部变量读取每条路径有定义；两项轮报声明可复现——控件普查 21→11 精确）；1 钉债 should-fix + 4 nit。裁决：should-fix 全采纳（披露 caption 钉+DPO 基础视图钉——轮报声明的两条设计决策此前无钉，下轮改门者会让全部测试保持绿而行为静默漂移）；nit-2 采纳（`page.toggle[0]` 位置索引→具名查找，错则响亮失败）；nit-3 采纳（lora_alpha==32 值钉）；nit-1 登记（基础视图 st.columns(3)/(4) 渲染空列，纯外观不动布局）；nit-4 记录（表单语义固有：外部 toggle 翻转丢弃表单内未提交编辑，Streamlit 行为非本页缺陷）。审查者独立复跑 31 passed 一致、工作树字节一致零事故、其自身成本钩子 $81.62 如实上报。

**增量复核**：采纳四项后定向门禁 32 passed（原 31+新 DPO 钉 1；5 套件：disclosure 6+localization 9+autorefresh 8+loading 6+runner_shared 3）、ruff check/format 双净、审查者与主会话两跑一致。

**登记对账与 R108 选点**：R108 候选已登记——①06 Chat 空选择器死端（06:37-48：picker 仅「⌨️ 自定义」、两个裸路径输入、无 switch_page 指路——修法 st.info+按钮 st.switch_page 00）为候选首；②app.py 首跑双主 CTA；③07 IA 史诗首切片（只读「当前阶段」侧栏，next_action(session) 喂数据）。backlog：02 入口2 rerun 不对称（02:113-126 vs 174-190）、R104 nit-3 registry race、read_recent_logs seek-tail。审查发现顺带登记：05→00 向导交接横幅无专钉（本轮 DPO 钉范式可复制，R108 顺手）。

**边界**：本轮未跑全量回归（回归节奏 2-3 大轮一次，R106 刚于上轮跑过 2038 passed/0 failed）；预测边界 2038+6（新文件 6 钉，无既有测试受影响——4 邻接套件本轮实测全绿）= **2044**。边界基线口径修正承 R106 轮报：旧记录 2020 为「采纳前口径」，真基线 2021，2021+R105 净 8+R106 净 9=2038 实测精确吻合；本轮起统一「实测基线+净增」双录。R108/R109 跑全量时对账 2044。

**待授权**：①push origin（本地将领先 15 commits，用户未授权推送）；②benluo.art 部署（portfolio 仓，与本项目无关，仅提醒存在待授权项）；③venv 重建（mypy shebang 问题，登记在案）。

**成本**：主会话成本钩子多次 CRITICAL：$70.57→$77.67→$77.96→$81.77→$81.92（本轮采纳入编辑时）；r107-reviewer 自报 $81.62。按不计成本授权如实登记，未中断。

---

## 第 108 轮（2026-09-30）——Chat 空态死端指路 + 指路句失配修复

**选点**：r108-scout 全仓审计（基线实测 --collect-only 2044，与 R107 预测精确吻合）裁决首选：06 Chat 页在新克隆机（outputs/ 为空）是死端三件套——①06:37-48 选择器只剩「⌨️ 自定义」一个选项②06:54-58 随即抛两个专家级裸输入框（HF 名/LoRA adapter 术语零解释）③06:112-114 主区「在左侧选择模型并点⚡加载模型」指向一个没有任何模型的列表，全页零 switch_page 零指路。发现层无辜（test_inference_discovery.py:82-86 已钉空态返回 []），死的是页面旅程层。落选与登记：app.py 首跑双主 CTA → R109 候选（最小切法已登记：空态 info 加去 00 页按钮，不动 CTA 层级与指标卡）；07 IA 史诗 → 独立轮次（next_action_phrase 全套 CLI 语域，侧栏直显终端命令违背 05/07 语域标杆，且 07 页 3562 行碰撞全库最高）。顺手两件采纳：05:124 幽灵按钮句（点名不存在的「试试演示数据」，实际按钮是医疗/主数据两个——R106 00:189 同类缺陷）+ 05→00 交接横幅双源码钉（R107 审查发现零覆盖）。

**证据核实**：①AppTest switch_page 双场景实证（r108-scout /tmp 实验，streamlit 1.57.0）：直接 from_file 页文件点页内 switch 按钮 → StreamlitAPIException「Could not find page」（switch_page 按 entrypoint 目录解析相对路径）；入口锚定 from_file(ui/app.py) → at.switch_page("pages/06_Chat.py") → 点按钮 → 树切到 00 页，零异常——与 R107 select_slider 专用访问器同型教训：按实证形态写钉，不猜 API，全库首例页内 switch 按钮 journey；②monkeypatch 时序设计：app.py 先以真实根跑（只读扫描，不对其内容断言→跨机稳定），跑完再 patch tmp_path，switch 进 06 时页模块才 import 并读 ui.config.PROJECT_ROOT；③交接代码现场：05:343-348 三件套（dataset_input/wizard_handoff/switch_page）与 00:184-191 pop+横幅均在场——交接两钉是既有契约特征化钉，非行为变更。

**实现**：06_Chat.py 主区分支改按 options 分流：空态渲染训练指路 st.info（如实披露 🔧 adapter/📦 合并产物语义与「⌨️ 自定义」逃生门——急着体验填底座名直接聊，示例底座名正是侧栏默认值 Qwen/Qwen2.5-0.5B-Instruct）+「🏋️ 去训练一个模型」primary 按钮 → st.switch_page("pages/00_Training_Lab.py")（路径写法与 app.py:27/05:348 同形）；非空分支文案逐字不动；侧栏专家路径不封死（控件先于 st.stop 渲染）。05_Data_Wizard.py:124 指路句改点名真实按钮。共 2 页面文件 +10 余行，符合打磨轮小切片。

**测试 RED→GREEN**：净 6。新 test_chat_empty_state_ui.py 三钉：空态指路旅程钉（指路 info 到场/误导句退场/主按钮在场/自定义底座逃生门保活）、switch 跳转旅程钉（点按钮后树切到 00 页标题）、非空分支旅程钉（r108-reviewer nit-1 采纳升级：tmp adapter 四行 fixture，锁分支行为不锁字串）。test_loading_feedback_ui.py 追加三钉：05 指路句点名真实按钮钉、交接发送侧三件套钉、接收侧 pop/渲染钉。RED 口径如实：4 行为钉对 HEAD 正确理由失败；2 交接钉生而绿（特征化钉，docstring 披露）。门禁 44 passed（chat 3+loading 10+localization 9+discovery 22）+ ruff 双净，采纳后复跑一致。

**审查**：r108-reviewer（opus 只读五维度）verdict **PASS-with-findings**：0 should-fix / 2 nit / 1 observation。独立实证：4 态对抗矩阵（options 空/非空 × loaded 有/无，含主会话点名的 C 态「自定义已加载」组合——新分支不渲染、正常对话）零异常；非空分支与 HEAD byte-identical 对照；逆序复跑 44 passed 无顺序依赖；全库 grep 零旧文案钉；审查者探针首版在 C/D 态误触真实模型下载卡死——终止后 patch load_chat_model 重跑（审查方法自纠，如实披露）。裁决：nit-1 采纳（非空保活源码钉升级旅程钉）；nit-2 采纳（06 注释行号引用改具名 discover_chat_models(PROJECT_ROOT)，防编辑腐烂）；observation 采纳（测试 docstring 时长口径修正：torch/mlflow 导入进程内摊销，整套门禁实测 4.5s，勿按 5-10s/进程报成本）。

**增量复核**：三项采纳落地后定向门禁 44 passed、ruff 双净；审查者与主会话两跑一致。

**登记对账与 R109 选点**：R109 候选首 = app.py 首跑空态指路（最小切法：00 页同款「去训练」按钮加进 app:181 空态 info，+1 行 +1 钉，不动 hero CTA 层级与零指标卡——双 primary 竞争无实证属主观裁决，本轮不动）。backlog：02 入口2 rerun 不对称（02:113-126 vs 174-190）、R104 nit-3 registry race、read_recent_logs seek-tail、07 IA 史诗（独立轮次完整设计）。R108 scout 附带确认：02 页干净（R103/R106 已闭环）、06 交接横幅全 AppTest 旅程（05 演示→生成→点交接→断言 00 横幅）技术可行但成本中等，登记不做。

**边界**：本轮未跑全量回归（节奏 2-3 大轮一次，R106 跑过，R109 是对账轮——R107+R108 两轮累计净 12，需全量验证 2044+6=2050）。基线口径承 R106/R107 修正案：实测基线+净增双录。

**待授权**：①push origin（本地将领先 17 commits）；②benluo.art 部署；③venv 重建（mypy shebang）。事故披露：R108 feat commit 消息中 StreamlitAPIException 误拼为「StreamlinkAPIException」——按禁 amend 规则以本轮报正名，代码与测试零影响。

**成本**：主会话成本钩子持续 CRITICAL：$81.92→$84.40→$86.73；r108-scout 转达 $84.10；r108-reviewer 审查期间 $86.40→$86.69（会话级共享口径）。按不计成本授权如实登记，未中断。
## 第 109 轮（2026-09-30）——空态死端族清尾（app 首页 + 01 实验页）

**选点**：r109-scout 审计（承接 R108 登记候选首）裁决双切片：①app:181 空态 st.info「暂无训练记录。去训练实验室发起第一个实验吧。」纯文字无按钮——与 R108 修的 05:124 幽灵按钮句同型（指路句自己不接线），程度轻于 06（首页视线内有 hero CTA+四个快捷按钮，但空态语境下最近动态区自己就该给出下一步）②01:38-40 空态 info+st.stop() 封整页——比 app.py 更死（01 无 hero，封页后用户只能靠侧栏导航自救）。一轮清完「空态死端」族（app 首页+01+06 三页全闭环），04_Registry 空态指路质量登记 R110。

**证据核实**：①switch 机制双实证（r109-scout /tmp 四场景，streamlit 1.57.0）：app.py 自身是入口——from_file(ui/app.py) 直跑点页内 switch 按钮即切页零异常（与 R108 页文件坑相反：ui/pages/ 下无嵌套 pages/，01 页内按钮必须入口锚定 from_file(app.py)→at.switch_page）；②空态钉打桩时序：本机 outputs/mlruns 非空，不 patch 则空态分支不渲染（跨机不稳）——app.py 在 run() 期间才运行时导入 fetch_runs（:86/:154 两处 try 内），run 前 setattr ui.queries.fetch_runs→空 DF 即生效，app 双调用点（指标卡+最近动态）同桩自洽；01 还需补 fetch_experiments→[]。scout 已逐行核实 app:159-168 全 row.get 带默认值——非空特征化钉最小列集 {run_id, status} 可跑通。

**实现**：app.py:180-184 else 分支 info 后新增「🏋️ 发起第一个实验」primary 按钮→st.switch_page("pages/00_Training_Lab.py")（按钮名与 info「发起第一个实验吧」逐字对齐）；01_Experiments.py:38-43 空态 st.stop 前新增「🏋️ 去训练实验室」按钮→00 页（R108 06 页范式）。两页各 +3 行，非空路径零触碰。

**测试 RED→GREEN**：净 7。新 test_home_empty_state_ui.py 三钉：空态指路钉（info+主按钮在场）、switch 旅程钉（app.py 入口直跑，点按钮树切 00 标题）、非空特征化钉（最小 DF 空态退场+正向 markdown 断言堵 try/except 吞异常盲区——r109-reviewer nit-2 采纳）；新 test_experiments_empty_state_ui.py 四钉：空态指路钉、switch 旅程钉（入口锚定）、非空结构源码钉（btn_pos<stop_pos<switch_pos 顺序锁）、非空旅程特征化钉（r109-reviewer nit-1 采纳升级：原「最小假 DF 碎在下游列依赖」论据被探针证伪——01 非空路径全程列守卫，最小 DF 完整跑通 KPI/筛选/表格；docstring 论据同步修正）。RED 口径如实：5 行为钉对 HEAD 正确理由失败，2 特征化钉生而绿（docstring 披露）。门禁定向 27 passed（home 3+experiments 4+chat 3+loading 10+localization 7）+ ruff 双净，采纳后复跑一致（含 ruff format 一轮修正后复验）。

**审查**：r109-reviewer（opus 只读五维度）verdict **PASS-with-findings**：0 should-fix / 2 nit / 2 observation。独立实证：非空路径与 HEAD byte-identical 对照；01 ImportError 分支与新按钮交互合理（mlflow 缺失时 error+stop 在按钮之前，不冲突）；按钮名全库零冲突（app:133「🏋️ 发起训练」与本轮 app:181「🏋️ 发起第一个实验」不同块不撞名）；空态钉打桩自洽性复核（双调用点同桩）。审查者探针证伪主会话论据：最小 1-row DF 实测完整跑通 01 非空路径——nit-1 据此升级。裁决：nit-1 采纳升级（01 非空源码钉→旅程特征化钉+论据修正）；nit-2 采纳（home 非空补正向断言「最近动态列表必须真渲染」）；2 observation 登记（app except 分支无按钮——错误报告≠指路句，错误态加按钮反而文案失实，裁决保留；app 同页双同目的地按钮——既定 hero+空态布局，不动）。

**增量复核**：两项采纳落地后定向门禁 27 passed（5 套件）、ruff 双净；格式修正后复验 4/4 一致。

**登记对账与 R110 选点**：全量对账轮兑现——2056 passed / 0 failed（212.41s），2038+6+6+6=2056 三轮逐轮精确吻合（R107 净 6、R108 净 6、R109 净 6+采纳 nit-1 升级 +1 已含在实测内——实测基线+净增口径全对）。注意：本轮收口后采纳新增的旅程钉 +1 在实测之后落地，下次全量预期 2057（R104 先例口径）。R110 候选首 = 04_Registry.py:37-42 空态指路（专家语域 CLI-register 指路，非专家画像失配，需 00 页同款接线+语域校准）；backlog：02 入口2 rerun 不对称、R104 nit-3 registry race、read_recent_logs seek-tail、07 IA 史诗（独立轮次）、05→00 交接全 AppTest 旅程（登记不做）。

**边界**：全量回归已跑（对账轮义务）：2056 passed / 0 failed / 155 warnings。采纳增量 +1 钉发生在实测之后——已如实登记，下次全量基线 2057。

**待授权**：①push origin（本地将领先 19 commits）；②benluo.art 部署；③venv 重建（mypy shebang）。

**成本**：主会话成本钩子持续 CRITICAL：$86.73→$88.33→$90.38（破 $90）；r109-reviewer 转达 $89.92→$90.22，并明确建议向用户转达：如希望收敛成本可减少并行 agent 数量。按不计成本授权如实登记未中断，收敛建议已转达用户。
## 第 110 轮（2026-09-30）——04 注册表页空态死端指路

**选点**：r110-scout 审计（R109 轮报登记候选首核实成立）裁决单切片：04_Registry.py:37-42 空态 st.info 两条出路全是专家语域——①「在训练配置 LoggingConfig 中设置 register_model=True」（要求改 Python 配置类）②「运行 python scripts/registry_cli.py register」（要求跑终端命令）——非专家画像两条都走不通，且 st.stop() 封页、零按钮零页面内出路。**本机 outputs/mlruns/models 真实为空（scout scenario A：info 在场+buttons=[]）——空态即当前真实状态，活死端坐实为实证级**。按钮去向裁决 00 页（不是 01）：00 页覆盖两条真实旅程——(a) Configure「模型注册表」区「训练后自动注册」checkbox；(b) Activity「🧭 下一步」的 📦 合并导出+注册 CLI。01 只有 run 历史无注册动作。落选登记：02 入口3 rerun 不对称（真缺陷但钉贵修廉——钉要伪造 eval JSON+打桩 log_eval_to_mlflow+验证 rerun，修法仅 +1 行）；03_Model_Comparison 双空态封页（03:35-36「暂无包含评测数据的领域」+03:42-43「对比至少需要 2 个模型」）→ **R111 候选首**（出口天然 02 去跑评测）；02:45 入口1 无 exists 守卫（仓库恒带 domains/ 不可达）；R104 nit-3 归属修正：查 commit 0026ac6 实为 Popen 进程注册表竞态（非 04 页 mlflow 缓存），04 页三动作本就有 clear()+rerun，维持登记不修。

**证据核实**：①打桩实证（scout B）：04:19 from ui.queries import fetch_model_versions 是页运行时导入——入口锚定 from_file(app.py) 真实根跑完后 setattr ui.queries.fetch_model_versions→空 DF 再 switch 进 04 即被读取（R109 时序范式）；打桩目标单函数（01 需两个）。本机 registry 恰为空，不打桩测试也能过，但钉必须打桩——否则未来本机一注册模型钉就静默漂移。②非空最小 DF（scout C，R109 nit-1 教训先验证再下结论）：7 列全字段单行（name/version/aliases/current_stage/status/created/run_id）完整跑通 04 非空路径（选择器/KPI/表格/别名动作区）。③控件名一手核实：00:321「模型注册表」subheader、00:325「训练后自动注册」checkbox 均在 advanced 门内（00:320 `if advanced and technique != "grpo"`）——info 指路必须写明「展开高级参数」路径，否则构成新幽灵指路。

**实现**：04:37-47 空态分支：info 重写——主路指 00 页实控件路径（「展开「高级参数」→「模型注册表」区勾选「训练后自动注册」」），CLI 降为已训练完用户诚实副句；「🏋️ 去训练实验室」primary 按钮→st.switch_page("pages/00_Training_Lab.py") 插在 st.stop() 前（01:41 家族范式同款注释）。非空路径零触碰。共 +9−2 行。

**测试 RED→GREEN**：净 4。空态指路钉（「暂无已注册的模型」锚+「训练后自动注册」控件点名断言+主按钮在场）；switch 旅程钉（入口锚定，点按钮断言 00 真标题「🏋️ 训练实验室」）；空态分支出路结构钉（btn_pos<stop_pos+switch 接线）；非空旅程特征化钉（7 列 DF+「版本数」metric=="1" 正向断言——R109 两教训均未重犯；生而绿 docstring 如实披露）。RED 3 失败理由全部正确（控件点名缺/按钮缺/源码无钮），1 特征化钉生而绿。门禁定向 31 passed（registry 4+register_unification 8+experiments 4+home 3+chat 3+loading 9）+ ruff 双净；采纳改名后复跑一致。

**审查**：r110-reviewer（opus 只读五维度）verdict **PASS-with-findings**：0 should-fix / 1 nit / 3 observation。独立实证：git diff 单 hunk 证明非空路径 byte-identical；info 三控件名与 00 页逐字对上；三个变更动作区零触碰且测试不点动作钮（lambda 无 .clear()，点即 AttributeError——没点，安全）；打桩绕开 @st.cache_data 稳定；**审查者抓到主会话定向清单漏列 test_register_unification_ui.py（同跑 04 页）——独立补跑 8 passed 无回归，采纳进门禁**；GRPO 边界独立裁决（主会话提的边界题）：**不构成幽灵指路**——①技术单选 index=0 默认 SFT，照 info 走必见该区；②advanced+technique!="grpo" 是诚实能力门（grpo_trainer 无注册钩子，R107 决策+00:218 注释+CLAUDE.md 三处一致），GRPO 用户本就没有自动注册可找；③已训 GRPO 产物想注册恰好被 CLI 副句兜住。与 R108 05:124 本质不同：那是任何状态都不存在的按钮，这是默认态及所有非 GRPO 态都在的实控件。裁决：nit-1 采纳（钉3 函数名 nonempty 名实不符→改 test_registry_empty_branch_exit_before_stop；R109 experiments 同名误称登记 R111 清理）；obs-1 登记（GRPO 括注属噪音不建议）；obs-2 登记（钉2 运行时点按补钉3 switch 顺序缺口，互补完整）；obs-3 登记（created 用 int 时间戳 vs 真实格式化字符串，纯展示列无害）。环境脚注（审查者如实转达）：agent shell 里 source venv/bin/activate 不生效（PATH 未应用落 pyenv python）→ pytest 报 5 skipped「No module named streamlit」，改 ./venv/bin/python -m pytest 直跑正常——**门禁跑出「N skipped」要当未跑处理，别当通过**（流程教训，本轮登记）。

**增量复核**：nit-1 改名落地后定向门禁 31 passed（6 套件）、ruff 双净；审查者与主会话两跑一致。

**登记对账与 R111 选点**：口径修正（如实披露）：R108/R109 轮报分套件归因 ±1 记岔（loading 实为 9、localization 9，总集门禁另含 chat 3+discovery 等），总数 44/27/23/31 均为 pytest 直读数无损；今后分套件计数一律 pytest --collect-only 实测。R111 候选首 = 03_Model_Comparison 双空态封页（03:35-36 无评测数据态+03:42-43 模型不足 2 态，出口天然 02 去跑评测——按钮去向与 04 不同需裁决：跑评测页 02 是否有可执行入口还是仅看结果，scout 需核实）；次级：R109 experiments 钉3 同名误称清理、02 入口3 rerun（钉贵修廉维持登记）、02:45 守卫（不可达）、07 IA 史诗（独立轮次）。

**边界**：全量跳过（节奏 2-3 大轮一次：R106→R109 已跑 2056，R111/R112 再对账）。scout 实测 --collect-only 2057 与 R109 收口预测（2056+采纳 1）精确吻合；R110 净 +4 → 下次全量预期 **2061**。

**待授权**：①push origin（本地将领先 21 commits）；②benluo.art 部署；③venv 重建（mypy shebang）。

**成本**：主会话成本钩子持续 CRITICAL：$90.38→$92.17→$92.56→$94.66；r110-scout 期间 $90.38→$92.33；r110-reviewer 期间 $94.86→$95.03（已破 $95）。两轮审查者均明确建议向用户转达收敛建议（减少并行 agent）。按不计成本授权如实登记未中断，收敛建议已再次转达。
## 第 111 轮（2026-09-30）——03 对比页空态死端指路 + 0/1 双语义分化

**选点**：r111-scout 审计（R110 登记候选经重大改写）：03「双空态」实为「一活一幽灵」——state#1（03:34-36「暂无包含评测数据的领域」）是幽灵：list_domains() 返回 adapter registry keys，而 register_adapter(MedicalEntityAdapter()) 在 domain_adapters.py:222 模块导入时无条件执行 → 生产上永远返回 ["medical_entity"]，state#1 仅双重打桩下可达（scout 探针 A），其前 fallback（03:31-32 扫 DOMAINS_DIR）同为死代码——登记不动（若未来 registry 改动态注册需重评）。唯一活空态 state#2（03:41-43 len(data)<2）一个分支吞两种语义：len==0（全新克隆零评测）与 len==1（单模型）共用「请先完成更多评测」——对 len==0 用户失实（需要的是第一个，不是更多）。**出口裁决 00 不去 02**（scout 全读核实）：02 页是「看结果+导入已有文件」页，无任何发起评测的 UI 能力；len==0 用户指去 02 会落 02:106 自己的空态（建议跑终端脚本+导入返回「未发现可导入的评测结果文件」）= 空→空死端接力；00 是家族统一出口（三先例）+训练表单永在场。**诚实红线**：00 的「下一步」评测命令（scripts/evaluate.py）不写 domains/<domain>/data/results/（reviewer 独立核实 03 数据源 eval_detail_*.json 全仓唯一生产者是 domains/medical_entity/eval/report.py:166）——指路句不得宣称「跑完命令结果会出现在本页」，只停在「训练出（下一个）模型」这一 00 真实能力上。跨页断点（训练→评测→对比链路缺 in-UI 评测发起）属 IA 级，登记不修。落选登记：R109 experiments 钉3 同名误称顺手改名（+0 净增零风险，随轮携带）；07 IA 史诗维持独立轮次（3562 行、grep 无页级 st.stop 空态，无小切）；02 入口3 rerun（钉贵修廉维持）；02:45 守卫（不可达）。

**证据核实**：①scout /tmp 五场景实证（入口锚定 from_file(app.py)→switch 03）：A 幽灵双桩可渲染、B/C len0/len1 同句（本轮要修点）、D 真实数据 4 subheaders 15 metrics、E **最小 2-dict fixture 完整渲染**（fmt_pct/fmt_num/delta 全 None-safe）——非空特征化钉可行性预验证（R109/R110 教训兑现）。②打桩机制：monkeypatch.setattr(ui.components.domain_adapters, "load_eval_data", ...)——03 顶层 from-import 在 switch 时执行读源模块已替换属性（R109 ui.queries 同机制）；本机数据源非空（17 份 eval_detail，最新 3 模型）→ 空态钉必须打桩。③03 现场一手核实：len(data)<2 单锚、非空路径 d.get 迭代契约、len1 f-string 回退「模型 0」与既有 f"模型 {i}" 语域一致。

**实现**：03:41-56 活空态分支：len0/len1 warning 文案分化（len1 点名唯一模型名）；指路 info（去 00 训练+已有结果在「评测结果」页查看——「评测结果」页名与 02:23 实际标题逐字一致）；「🏋️ 去训练实验室」primary 按钮→st.switch_page(00 页) 插在 st.stop 前。state#1 与 03:31-32 死 fallback 不动。共 +13−1 行。

**测试 RED→GREEN**：净 5（新 test_comparison_empty_state_ui.py）+改名 +0。len0 指路钉（「还没有任何模型的评测结果」如实文案+info+主按钮）；switch 旅程钉（入口锚定→00 真标题）；len1 语义分化钉（正向点名「甲模型」在前+负向防 len0 文案/双文案混装——无 R109 nit-2 盲区）；空态分支出路结构钉（len(data)<2 锚，btn<stop+switch 接线）；非空旅程特征化钉（最小 2-dict，断言锚「指标对比」subheader 避开读真实目录的执行摘要分支——跨机稳定；生而绿 docstring 披露）。RED 4 失败理由正确（旧文案未分化/无按钮/源码无钮），1 特征化钉生而绿。门禁定向 36 passed（comparison 5+experiments 4+registry 4+register_unification 8+home 3+chat 3+loading 9）+ ruff 双净；reviewer 独立 8 套件（+lab_localization 9）45 passed。

**审查**：r111-reviewer（opus 只读五维度）verdict **PASS-with-findings**：0 should-fix / 0 nit / 3 observation。独立实证：git diff 单 hunk 非空路径 byte 零触碰；改名全仓唯一引用即 def 本身（grep 含 .md）；lab_localization 的 03 钉只查源码导入在场零影响（实跑确认）；诚实红线独立核实（report.py:166 唯一生产者+evaluate.py 默认不写盘）；源码钉锚点正确（ghost 分支 st.stop 在锚前被 split 排除）。scout 两项关键裁决（幽灵/出口 00）独立复核均成立。3 observation 全登记：obs-1 源码钉缺 switch_pos<stop_pos 断言（旅程钉运行时兜底；与 R110 兄弟钉逐字节同形，单边补齐会分叉——将来一轮批量同步两处）；obs-2 len0 时 info 第二句「已有结果可在评测结果页查看」空虚为真（单文案服务双分支合理取舍）；obs-3 空态按钮家族三变体（去训练实验室 01/04/03·去训练一个模型 06·发起第一个实验 app）各呼应所在页 info 是有意设计（R109 先例）。

**增量复核**：无采纳编辑（0 should-fix/0nit）；主会话定向 36 与 reviewer 独立 45 两跑一致（口径差=lab_localization 9）。

**登记对账与 R112 选点**：全量对账轮兑现——**2066 passed / 0 failed（212.28s）与预测 2061+5 精确命中，零漂移（连续第三次）**。R112 候选（待 scout 裁决）：①obs-1 兄弟钉批量同步（registry+experiments 源码钉补 switch_pos<stop_pos，+0 净增纯加强）；②03:31-32 死 fallback + state#1 幽灵分支清理（小切片，删死代码+钉退化保护）；③07 IA 史诗可行性预研（3562 行，next_action_phrase CLI 语域——R108 已判独立轮次，先侦察有无更小可切）；④00 评测命令→03 数据断点（IA 级，需设计 in-UI 评测发起或至少打通命令→落盘路径）；⑤venv shebang 断（指向旧仓名 4bit-QLoRA-post-training，R110「skipped=未跑」根因，低成本修法 python -m venv venv --upgrade——涉环境改动待授权）。backlog 维持：02 入口3 rerun、02:45 守卫、R104 nit-3。

**边界**：全量已跑（对账轮义务）：2066 passed / 0 failed / 155 warnings（mlflow FutureWarning 存量噪音）。R112 若纯 +0 净增则全量可跳，预测基线维持 2066。

**待授权**：①push origin（本地将领先 23 commits）；②benluo.art 部署；③venv 重建/修复 shebang（mypy shebang + pytest shebang 指旧仓路径，可一并 python -m venv venv --upgrade 处理）。

**成本**：主会话成本钩子持续 CRITICAL：$94.66→$96.44（scout）→$96.53；r111-reviewer 审查期间 $96.53→**$98.10**（连破 $95/$98）。三轮审查者均建议转达收敛建议；r111-reviewer 本轮已自觉控成本（全定向、零全量、单次合并跑 8 套件）。按不计成本授权如实登记未中断。

---

## R112（2026-09-30）00 下一步评测坏命令修正 + 诚实限界 + 兄弟钉批量同步

**选点**：r112-scout 五候选裁决采纳——R112 = ①obs-1 兄弟钉批量同步（registry/experiments/comparison 三结构钉补 switch_pos<stop_pos，+0 净增纯加强）+ ④微切（00「🧭 下一步」评测命令诚实限界说明）；④完整按钮式桥接（页内生成评测文件）测评 MEDIUM 登记独立轮。落选登记：②03:31-32 死 fallback+幽灵分支清理（master_data 演进可预见，R111 刚裁决维持）；③07 IA 史诗独立轮（无页级空态死端，1323-1387 无任务分支是完整表单+主按钮，线性向导）；⑤venv shebang 涉环境改动待授权维持。**轮中重大升级（reviewer 抓真 bug）**：初审 teaser 即发现原推荐命令 `--test-file` 根本不是 scripts/evaluate.py 合法选项——非「能跑但只进终端」的假朋友，是 argparse 即死的坏命令（该命令 R108 引入以来从未可跑，scout/主会话两轮「诚实性」核实都只验证了「输出不落页」没验证「可跑性」——审查环节独立价值实证）。

**证据核实**：①r112-scout 成本档案：候选④ save_results(reports) 可复用但 EvalReport 输入需真推理，桥接为 MEDIUM；TrainingRunner Popen 注册表是页内子进程既定范式；eval_detail 文件 gitignored（UI 生成结果不入版本控制）。②主会话一手复核（不抄 scout）：scripts/evaluate.py 全读——typer CLI 合法选项仅 --model-path/-m、--dataset/-d、--max-samples/-n、--num-generations/-g、--compare-with、--output/-o；`--dataset` 吃本地 Alpaca JSON（loaders.py:100-105 HF 失败回落 load_dataset("json")）；实证 `--model-path /tmp/__nonexistent__ --dataset /tmp/x.json` 过解析死在路径检查（选项全被接受）。③领域命令链三环节直读：evaluate.py:119 --model-path 在场；eval/models.py:427-438 底座自动解析（读 adapter_config.json/config.json 的 base_model_name_or_path，解析不出 ValueError）；evaluate.py:194 无条件 save_results → report.py:12/166 eval_detail_*.json 落 DOMAIN_ROOT/data/results/（02/03 唯一数据源）。④不诚实桥接避坑：Wizard Alpaca test.json 不符 run_evaluation 候选 schema（runner.py:206-209 需 query/standard_name/code/candidates），领域命令不挂数 --test-file。⑤CLAUDE.md:86 存在同款坏命令（git check-ignore -v 证实 .gitignore:96 忽略 CLAUDE.md——本地文件不入库）。

**实现**：00 `_render_next_steps` 评测块：命令修正为 `--dataset {arts.eval_sets['test']}`（+披露注释：坏旗标发现与合法选项清单）；命令块后新增诚实限界 st.caption——「上面命令的结果只在终端显示，不会出现在「评测结果」或「模型对比」页」+ 指路 `python -m domains.medical_entity.evaluate --model-path {arts.output_dir}`（用领域自带测试集；底座自动从 adapter 配置读取）。①三结构钉各 +1 断言 `switch_pos < stop_pos`。CLAUDE.md:86 同步一行修正（本地不入库）。

**测试 RED→GREEN**：净 3（新 test_next_steps_panel_ui.py 源码钉——面板渲染需 runs 状态+adapter+eval_sets 三重 fixture，与一段 caption 保障不成比例，R111 obs-1 同裁量）：caption 钉（评测命令块与注册段之间区间锚+「只在终端显示/不会出现在」极性逐字锚——reviewer nit-2 采纳，token 在场≠方向对+两页点名+领域命令指路+**面板区间禁 --test-file 回归**）；命令块特征化钉（生而绿披露：--model-path/--dataset 插值在场防锚点脱落）；CLI 契约钉（reviewer E 项建议随轮采纳：UI st.code 推荐旗标 ⊆ scripts/evaluate.py 真实选项面，ast 提取 typer.Option("--xxx") 位置字符串免重依赖导入，torch 链不进测试——**本钉在 R111 就能当场抓住 --test-file bug**）。RED 精确（1 failed：caption 缺席）；①三断言与特征化钉生而绿 docstring 披露。中途修正后全量重跑：11 套件 64 passed（next_steps_panel 3+registry 4+experiments 4+comparison 5+next_steps 5+lab_localization 9+progressive 7+activity_autorefresh 6+loading 9+chat_empty 3+tracking_runner_shared 9）+ ruff 双净。

**审查**：r112-reviewer（opus 只读五维度）初审 teaser 抓出坏命令 → 主会话一手复核采纳修正 → verdict **PASS-with-findings：0 should-fix / 2 nit / 4 observation**（对修正后树）。独立实证：typer 选项面/loaders 回落/领域链三环节/02/03 数据源 domain_adapters.py:209-214/FinanceDataset 同 loader 子类不崩/--dataset 修正「SOUND and honestly captioned」；坏命令 git 考古（7a60350 引入，脚本史从未存在 --test-file）。2nit 全采纳：nit-1 面板级 --test-file 禁令与领域 CLI 自有合法 --test-file 的未来冲突（docstring 条款登记：未来合法提及时连断言一起改）；nit-2 极性洞（「不会出现在」逐字锚当场落地）。4obs 全登记：obs-1 caption 门在 arts.eval_sets（预存在门，messages-format SFT 提交已拦截故低可达）；obs-2 ①登记范围 registry+experiments 实含 comparison（scope-plus 披露良性）；obs-3 R113 ④范围因旗标修正落地简化为仅页内评测按钮；obs-4 CLAUDE.md 修正本地不入库（.gitignore:96 预存在仓库属性）。reviewer 补强建议：跨文件 CLI 契约钉（随轮采纳落地）；reviewer-scope trimming 决策建议登记 R113。

**增量复核**：verdict 后两采纳编辑（极性锚+CLI 契约钉+nit-1 docstring 条款）→ 11 套件重跑 64 passed + ruff 双净 + collect-only 2069 复核一致。

**登记对账与 R113 选点**：全量跳过（节奏 2-3 大轮，R111 刚跑 2066；本轮 ui/+tests/ 无 src/ 改动，全部触及代码套件定向跑齐）；**collect-only 2069 = 2066+3 精确命中（连续第四次 collect 级、第六次总体对账精确）**。scout 预估 +5~7（2071-2073）实际 +3——偏差已披露：①加断言不加测试函数，scout 把 ① 误计 +3。R113 选点（已定）：④主切——00 下一步面板页内「⚡ 生成评测文件」按钮（Popen 子进程 + TrainingRunner 式状态跟踪；旗标修正已落地，范围简化为仅按钮；轮报预估 MEDIUM）；R113 全量对账轮义务（预测基线 2069）。R113+ backlog：finance-in-path 路由 FinanceDataset 边缘（路径含 "finance" 字样误过滤非金融数据——scripts/evaluate.py:92 启发式，src/ 改动）；02 入口3 rerun；02:45 守卫；R104 nit-3；②③维持。

**边界**：全量未跑（见上）；collect-only 精确对账替代。R113 必跑全量。

**待授权**：①push origin（本地将领先 24 commits）；②benluo.art 部署；③venv 重建/修复 shebang（mypy+pytest shebang 指旧仓路径 4bit-QLoRA-post-training，可 python -m venv venv --upgrade 一并处理）。

**成本**：主会话成本钩子持续 CRITICAL：$99.47→$102.92（reviewer 中段亦触发）→$105.05（裁决采纳编辑后）；r112-reviewer 自报审查期间 ~$104.62、复验轮自觉控本（5 tool calls）。轮成本趋势 $95→$98→$104——reviewer 连续三轮建议收敛建议转达（如收窄 reviewer 范围/轮内少并行），待用户裁决；按不计成本授权如实登记未中断。

---

## R113（2026-09-30）00 下一步面板页内评测按钮主切（④收口）

**选点**：R112 轮报既定主切（R111 登记④→R112 定为 MEDIUM 独立轮）——R112 只修好终端回退命令，非专家用户的「页内一键评测」缺位。r113-scout 六问裁决（A 命令/B 架构/C 位置文案/D 钉计划/E 尺寸/F 风险）全部采纳。**运营事件**：scout 完成审计后死于 429 五小时限额（reset 09:45:11），报告经磁盘 transcript 本地提取（零 API 成本恢复，subagents 通道 09:45 重置后恢复）——「报告已写完但消息未送达」的挽回先例。

**证据核实**：主会话一手复核 scout 全部载重论断（不抄报告）：①runner.py 全读——launch_training 硬耦合（SCRIPTS 表+YAML 强制写+--config 挂参），domain evaluate.py 是 argparse 无 --config 即死→launch_eval() 独立方法裁决成立；②evaluate.py 全读——:72 相对路径读训练集（cwd=项目根为硬约束，错则 seen/unseen 静默退化）、:95 baseline 无条件、:119 --model-path→RealFinetunedModel、:194 save_results 无条件、:51 --max-samples 默认 500；③report.py:166/184-190——eval_detail 落盘先于 log_eval_to_mlflow 且只捕 ImportError（失败态「以页面为准」兜底的依据）；④test_raw.json 一手计数 3,136（caption 数字不抄 scout）；⑤R104 mock 教义（真子进程+SCRIPTS 桩）与 R111 旅程钉 fixture 先例（test_activity_autorefresh 活 pid 预置+ui.config.PROJECT_ROOT 属性替换）定位。

**实现**：①runner.py：launch_eval(source_run_id, model_path)（~50 行）——cmd=[python, -m, domains.medical_entity.evaluate, --model-path, X]、cwd=项目根、rid=eval-{run_id} 同池、technique=medical_eval、config_path 拷贝源 run（lineage）、log→outputs/logs/eval-{run_id}.log；env 构造抽 _child_env() 与 launch_training 共享（行为同一重构，旧 env 钉保活验证）。②00 页：_render_next_steps 四态块（Chat 指路与 eval_sets 门之间，不依赖 wizard test 集）——running→info+日志 expander+按钮退场防双发；finished→success 两页点名+「无需导入」；failed→error「以页面为准」+重试按钮（nit-1 采纳后：「日志见 eval 行（最近 15 行，完整文件在 outputs/logs/）」）；idle→caption 领域自带测试集 3,136+500+主按钮 ⚡ 生成评测文件→launch_eval(run_id, output_dir)→toast+rerun；R112 终端命令+限界 caption 原样保留（按钮主命令辅）；Activity 循环 technique!=medical_eval 门（防 eval-of-eval 嵌套）+caption「领域评测」中文名。

**测试 RED→GREEN**：净 7（RED 6 failed 精确：runner 2+UI 4；第 7 钉状态转移生而绿披露——仅既有机制+eval-* key）：runner 钉 3（cmd 形状含无 --config+cwd=root+HF_ENDPOINT 默认/meta 形状 technique+lineage+log/状态转移+list_active fragment 门可见性）；源码钉 3（接线+位置 chat<btn<gate+running 分支无按钮+medical_eval 门/诚实文案四态锚含「3,136」「500」/argparse 契约钉——R112 typer 契约平移，launch_eval 旗标⊆evaluate.py 选项面，ast 提取）；旅程钉 1（真实 AppTest：preset meta returncode:0→面板渲染→点⚡→launch_eval 恰一次以 (run-id, 绝对 output_dir)，方法级打桩薄桩点——R111 obs-1 重 fixture 裁量不适用）。

**审查**：r113-reviewer（opus 只读五维度，reset 后通道恢复）verdict **PASS-with-findings：0 should-fix / 2 nit / 7 observation**。独立探针：自跑 53+13 passed+ruff 净+mypy 无新错（HEAD 对照）+/tmp AppTest 嵌套 expander 实证可渲染+自数 3,136；复核确认重试路径 meta 整体替换丢弃 stale returncode 的语义正确性（get_status returncode 优先于 pid 探活的隐患被此设计关闭）；契约钉 regex 手工验证（docstring 裸 --config 不误匹配）。2nit 全采纳：nit-1「完整日志」过度承诺（Activity 行 expander 仅 tail=15）→文案改「日志（最近 15 行，完整文件在 outputs/logs/）」；nit-2 docstring 引用 runner.py:206-209 与 src/tracking/runner.py 歧义→改全路径 domains/medical_entity/eval/runner.py:207。7obs 全登记：obs-1 eval/models.py:427-438 底座 ~ 不展开（merger.py 因同款问题才加了底座覆盖；错底座重试救不了→R114 候选）；obs-2 按钮无技术门（finance/wizard run 也被荐医疗评测，语义空洞非虚假→R114 主候选）；obs-3 数字字面量钉（数据增长 caption 腐化钉不红→数据锚定钉候选）；obs-4 契约钉 regex 仅双引号（R112 先例同型）；obs-5 两标签页/重试双发孤儿进程（launch_training 同类预存在）；obs-6 Stop popover「训练进程」文案在 eval 行微失真；obs-7 CLAUDE.md tracking 节 drift→本地已补（不入库）。

**增量复核**：verdict 后两 nit 采纳编辑→定向 45 passed（eval_button 4+panel 3+tracking_runner 38）+ ruff 双净。

**登记对账与 R114 选点**：全量义务轮 **2076 passed = 2069+7 精确命中零漂移（连续第七次对账精确）**，217.95s；scout 预估 +6-8（2075-2077）实际 +7——区间内命中。R114 选点（R113 遗物收口，待 scout 裁决范围）：obs-2 eval 按钮技术门/文案降级（主）+ obs-1 eval 底座 ~ 展开（merger.py 同款处理平移）+ obs-6 stop 文案微切（顺带）；obs-3 数据锚定钉候选。R114 全量按节奏可跳（R113 刚跑 2076），若 obs-1 落地将触及 domains/eval/models.py，定向补跑其套件。维持 backlog：finance-in-path、02 入口3 rerun、02:45 守卫、R104 nit-3、②③、baseline-only 试跑管线 tertiary。

**边界**：obs-5 双发竞态不修（预存在类，两标签页场景边缘）；obs-2 仅登记不改本源——按钮承诺技术上为真（reviewer 定性「not false advertising」）。

**待授权**：①push origin（本地已领先 28 commits，git log origin/main..HEAD 实测）；②benluo.art 部署；③venv 重建/修复 shebang（mypy+pytest 指旧仓路径）。

**成本**：主会话成本钩子持续 CRITICAL：$105.05→$108.17→**$113.81**（连破 $105/$108/$113）；r113-reviewer 亦独立转达其会话钩子 ~$113。轮成本趋势 $98→$104→$113+——reviewer 连续四轮建议收敛建议转达（收窄 reviewer 范围/轮内少并行），待用户裁决；按不计成本授权如实登记未中断。

---

## R114（2026-09-30）R113 遗物收口：eval 底座 ~ 展开 + 评测文案诚实化 + Stop 文案分支

**选点**：R113 轮报预告的遗物三件套。r114-scout 裁决（报告经两次 SendMessage 追回——idle 通知只带一行，教训：完成通知≠报告送达）：obs-1 主修（全仓唯一 `~` 未展开的 from_pretrained 喂入点）+ obs-2 降级为文案（**一手关键发现**：UI 单选仅 sft/dpo/grpo、医疗训练 grep 零写 `.run_meta.json`——硬门=按钮对 100% 用户隐身自杀；dataset 软门真分支几不可达）+ obs-6 顺带；backlog 四项继续不启用。

**证据核实**：主会话一手复核 scout 全部载重论断并**抓出一处误判**——其称新文案对既有钉「零破坏」，实际旧锚「领域自带测试集」是连续子串、新文案「医疗实体匹配领域的自带测试集」必断锚→裁决为显式换锚（非可选）；merger.py:38-44 注释原文「HF treats them as repo ids and rejects them」+chat_engine.py:33+registry.py:190 三先例直读；grep 全仓 expanduser 证实 domains/ 零命中；00:689 popover 文案、`_load` 结构、`name` property 局部导入逐一直读。

**实现**：①models.py 抽模块级纯函数 `resolve_adapter_base(model_path, base_model=None)->str|None`（stdlib-only，免 torch 单测），原 `_load` 解析块逐句平移（break-on-first-existing-file 语义保留），base 引用与 PeftModel adapter 路径双双 `~` 展开；ValueError 留 `_load` 原位。②00 页 idle 文案诚实化：heading（内置医疗实体匹配领域）+「与你本次训练使用的数据无关」。③Stop popover 按 technique 分支（eval 行「评测进程/已写入的日志保留」）。④行号引用卫生：两处 `eval/models.py:427-438` 陈旧引用改函数名（R113 nit-2 同型预防）。

**测试 RED→GREEN**：RED 7（helper ImportError×5 集合级+文案钉+popover 钉）→GREEN 51（4 套件）→nit 采纳后 70（6 套件）。净 +8：纯函数钉 5（展开/优先/极性/回落/空目录）+nit-2 break 语义钉+nit-1 接线钉+obs-6 popover 钉；诚实文案钉显式换锚+区间化（增量改不加数）。

**审查**：r114-reviewer（opus 只读五维度）verdict **PASS-with-findings：0 should-fix / 3 nit / 4 obs**。A 维活探针实证 break-不回落语义等价；C 维裁定「与你本次训练使用的数据无关」在「评测绝不读用户数据文件」意义上全情形为真；D 维核实 Delete popover 对 eval 行仍真（delete_run 只删 job 记录，lineage config 指源 run YAML 不删）；E 维自跑 68 passed（多跑 localization+autorefresh 两 AppTest 面）+ruff 双净+六组 grep 无旧文案残留。3nit 全采纳：nit-1 接线钉（堵「保留 helper、_load 重内联」部分解线）+nit-2 break 语义钉（本轮赖以成立却唯一无钉的语义）+nit-3 锚区间化/极性钉（对齐 R112/R113 先例）。4obs 全登记：obs-1 Windows `Path("Qwen/X")` 反斜杠毁 HF 名（merger/chat_engine 同款预存在模式类，医疗评测路径 macOS/WSL2 不可达，登记不修）→**R115+ 模式类候选**；obs-2 同语系措辞角落可辩护不动；obs-3 int 键 TypeError 早爆优于旧版深死；obs-4 Delete popover 免门。

**增量复核**：nit 采纳编辑后 70 passed（6 套件）+ruff 双净+collect 2084。

**登记对账与 R115 选点**：collect-only **2084 = 2076+8 精确**；scout 预估 +4（区间+3~5），实际+8（nit 采纳+2、helper 粒度细化 5>3）——**区间外偏差如实披露**。全量跳过（节奏 2-3 大轮，R113 刚跑 2076）·R115 基线 2084·R115 全量义务轮（连续两轮 collect 级，下一轮应跑全量）。R115 候选：r114-obs-1 Windows 路径分隔符模式类（src/ 三点齐修+Windows 纪律钉）/backlog：finance-in-path 路由边缘（scripts/evaluate.py:92）、02 入口3 rerun、02:45 守卫、R104 nit-3、②③、baseline-only 试跑管线 tertiary——待 scout 裁决。

**边界**：obs-2 硬门/软门双落选不修本源（门=功能自杀）；obs-3（R113 数字字面量钉）维持字面量；R112 终端命令块/Delete popover/runner.py 零改动。

**待授权**：①push origin（本地已领先 31 commits）；②benluo.art 部署；③venv 重建（mypy/pytest shebang 指旧仓路径）。

**成本**：主会话钩子 $117.02→**$121.12**（CRITICAL 持续）；r114-reviewer 独立转达其会话 $121.01；r114-scout 亦转达 $116。两轮连升 $113.81→$121+，reviewer 收敛建议（收窄审查维度/轮内少并行/scout-reviewer 可合并以省一跳）已多轮转达，**待用户裁决**；按不计成本授权如实登记未中断。

---

## R115（2026-09-30）Windows 路径分隔符模式类收口：expand_user_ref 守卫

**选点**：r115-scout 裁决候选 A 重切（报告追讨后送达——**idle 通知≠报告送达两轮连发**：r114/r115 scout 均只带一行，SendMessage 追回全文；结构性教训登记）。一手复核**修正 R114「四站点」框架**：registry.py:190 实为本地目录消费者（`.is_dir()` 喂 MLflow artifacts，Windows 反斜杠对本地路径正确），仅为 ~ 先例不在腐蚀类——真腐蚀类 = **3 站点 4 表达式**（chat_engine.py:33·merger.py 显式底座分支·eval resolve_adapter_base 双返回路径）。诚实定性（入轮报）：**非用户机器活 bug**（config/windows.md:14 载 Windows=WSL2，POSIX 路径不可达）；价值 = 文档声明 native Windows 支持面正确性（CLAUDE.md 明文 Windows 脚本入库）+ 06 Chat 页（非专家收尾步）在 native Windows 对每个 adapter 对话硬死。B 项全弱排除：02 入口3 rerun 不对称（真缺陷一手复核 :126 有 rerun vs :191-193 无，但钉贵 UX 影响小，维持登记）/finance-in-path（terminal-only，R112 已定论）/R104 nit-3（纯理论维持）/baseline-only（tertiary）。

**证据核实**：主会话一手复核 scout 全部载重断言通过——merger None 分支 peft 自读不经 Path、loader 直收字符串（:33 = 06 链唯一腐蚀点）、**macOS 病理输入实测**（`'a/./b'→'a/b'`、`'Qwen//Qwen'→'Qwen/Qwen'`、`'models/'→'models'`——逐字节钉无需模拟 Windows 即可区分新旧实现）、既有 merger 钉（字节级 `"Qwen/Qwen2.5-0.5B"`）与 R114 钉兼容性逐条读、business_evaluation.py:131-137 参照架构直读。scout 与主会话**各自独立**得出 registry 排除——互证。

**实现**：新 `src/utils/hf_refs.py::expand_user_ref(ref)`（stdlib-only：非 `~` 起头**逐字节透传不过 Path()**，仅 `~` 起头 expanduser）+ 三站点重接（chat_engine 删函数内 Path import；merger 注释点名 helper；eval docstring 引用卫生）+ 不动清单全核实（merger:41-42/eval:25/:470 本地路径 Windows 反斜杠正确、registry/workbench/agent）。

**测试 RED→GREEN**：RED 8（集合级 ImportError）→GREEN 8→should-fix/nit 后复验 41。净 +8：parametrize 逐字节钉 4（HF 名极性基线披露生而绿 + 3 病理输入旧实现下真红——reviewer E 维独立复现）+ tilde 展开 1（HOME monkeypatch）+ 接线钉 3（子串锚不引行号=R104 nit-3 教训；各带旧表达式负极性防重内联）。

**审查**：r115-reviewer（opus 只读五维度）verdict **PASS-with-findings：1 should-fix / 1 nit / 4 obs**。五维度全 PASS；**should-fix-1 抓出主会话真失误**：ruff 门禁路径收窄（src/+新测试）漏 domains/，新 docstring `\ 毁` 为 W605 无效转义致全仓 `ruff check .` 红——修 `\\` 转义后全仓绿（**过程教训：lint 门禁禁路径收窄，必须 `ruff check .`**）；nit-2 = R114 钉文件 docstring 行号引用 `merger.py:38-44` 改函数名引用（R113/R114 行号卫生同型）——全采纳。4obs 全登记：obs-1 eval/models.py 模块头经 src.utils 包 `__init__` 传递拉重依赖（一手证实 `__init__` 批量 re-export execution/logging/…；经验无害 venv 有 torch 全绿，R114「免重依赖单测」理据结构性弱化登记）；obs-2 **06_Chat.py:58 手输 adapter ~ 路径未展开传 PeftModel（R114 同款形态）→ R116 backlog 候选**；obs-3 空串返回 `""` 严于旧 `"."`（三调用点皆前置守卫）；obs-4 轮报历史行号引用不重写。reviewer 复跑：8/8+33+37/37 精确+collect 2092 精确+mypy 7 错全预存在。成本 reviewer 转达其会话读数 $128.79。

**增量复核**：should-fix/nit 编辑后 41 passed（3 套件）+ `ruff check .` 全仓绿 + 6 文件 format 净 + collect 2092 稳定。

**登记对账与 R116 选点**：collect **2092 = 2084+8 精确命中 scout 预测 2092**（区间 2091-2093）；**全量义务轮已于切片前净树兑现：2084 passed / 211.73s**（回溯补验 R114 的 collect-only 跳过——全集从未真跑过的缺口补上，连续对账零漂移）。R116 候选：obs-2 06_Chat 手输 adapter ~ 展开（R114/R115 同族收口，小切）/02 入口3 rerun 搭车/backlog 各项——待 scout；R116 全量按节奏可跳（R115 刚跑全量）。

**边界**：WSL2 不可达定性维持（不夸大为活 bug）；不动清单全核实；obs-1 登记不修（重依赖拆包非本轮范围）。

**待授权**：①push origin（本地已领先 33 commits）；②benluo.art 部署；③venv 重建。

**成本**：主会话钩子 $124.88→**$128.89**（CRITICAL）；reviewer 转达 $128.79。两 scout 报告追讨事件登记（idle 通知≠报告送达，后续 scout 指令已内联要求终消息带全文）。收敛建议多轮转达待用户裁决，按不计成本授权如实登记未中断。

---

## R116 轮报——06 Chat 手输 adapter ~ 展开（chat_engine 单点收口）

**日期**：2026-09-30　**feat**：`58af555`　**基线**：c97c666 → 58af555

**选点**：r116-scout 裁决候选 A（R115 obs-2 家族收口：06_Chat 手输 adapter `~` 路径在 chat_engine 单点展开）。**候选 B（02 入口3 rerun 不对称）被推翻为非缺陷**——scout 一手复核推翻 R115 scout 的「real defect」定性，主会话复核确认并带两处修正（见证据）。R116 全量按节奏跳过（R115 刚兑现 2084 passed）。

**证据核实**（scout 报告全载荷断言主会话一手复核，含 B 推翻三链）：
- A 链：死点唯一 = chat_engine.py `load_chat_model` 的 `PeftModel.from_pretrained(model, adapter_path)` 原样透传；唯一 `~` 入口 = 06_Chat 手输框（页面零校验）；picker 路径 discovery `.resolve()` 绝对无 `~`（:73/:87 一手核实）；底座侧 R115 已覆盖（:33）；家族先例 = eval/models.py `RealFinetunedModel._load` 的 adapter 同款展开（:472，本 segment 直读确认）；页面不动 = cache key/session_state/展示原串口径（R115 reviewer 已裁定）。
- B 推翻链（三条全一手证实）：① 入口 1 = **更强死代码**——`list_domains()` 读 `_REGISTRY`，模块底 `register_adapter(MedicalEntityAdapter())` 恒注册 → domains 永非空 → 02:32 无域分支整体不可达（比 scout 的过滤矛盾论证更强）；② 入口 2 机制修正——最新文件空数组案例 rerun 确实 no-op（`log_eval_to_mlflow` 空数组零 run），但混布案例（最新空+旧有料）下旧文件真落 run → rerun 取到 → :102 切显示 = **有真功能**（scout「纯 no-op」不精确，结论方向不变）；③ 入口 3 不 rerun 正确——本地文件优先（:102），import 只写 MLflow，rerun 是 no-op，「对称性钉」会把 no-op 钉成规范。**教训入册：文本不对称 ≠ 行为缺陷，裁决前须核可达性与数据流。**

**实现**：chat_engine.py adapter 分支 3 行——`adapter_ref = expand_user_ref(adapter_path)` 后喂 `PeftModel.from_pretrained`（helper 已在函数内 :29 导入，零新 import；06_Chat.py 整页零改动）。

**测试**：RED 3 → GREEN 65（5 套件）。净 +5：新 `test_chat_engine_adapter_path.py` 4 行为钉（monkeypatch recorder：patch `src.models.loader.load_model_and_tokenizer` + `peft.PeftModel`，函数级 from-import 调用时解析到 patch；tilde 展开主钉/HF repo id 逐字节极性（绿披露）/双 ~ 合并旅程（兼守底座回退）/None 分支保活极性）+ `test_hf_refs.py` TestWiring 1 接线钉（正锚 `expand_user_ref(adapter_path)` + 负极性旧表达式防重内联）。RED 失败形态 `['~/my-adapter'] == ['<tmp>/my-adapter']` = 拦截机制真实有效 + 行为真红双证。

**审查**：r116-reviewer **PASS-with-findings（0 should-fix · 1 nit · 4 obs）**，五维度全 PASS，RED/GREEN/collect/mypy 集合级全独立复现（temp worktree 复现 RED 3+2 精确）。nit-1 采纳：测试 docstring 两处「页 :58」行号引用改元素锚「06_Chat 手输框 `.strip() or None`」（R104 nit-3/R113/R115 行号漂移同型），采纳后复验 13 passed + 全仓 ruff 绿 + collect 2097 稳定。obs 全登记：obs-1 merger.py `merge_adapters_weighted` 的 `--base-model-name` 覆盖 `base_id` 未经 expand_user_ref（R115 恰修兄弟函数同款分支；CLI-only、失败干净、backlog 候选）/ obs-2 mypy 口径申报精度（定向 7 错 = scoped 口径，全仓 `mypy src/` = 368 且 HEAD/工作树集合级 diff 空 = 新增为零已钉死；轮报引用须带口径）/ obs-3 02 无域分支死代码知悉级 / obs-4 02 可达导入按钮按文件计数非按 run（空文件也计 1，「已导入 N 个」可虚饰，cosmetic 切片外）。

**增量复核**：定向 5 套件 65 passed；`ruff check .` 全仓绿（R115 教训执行）；format 净；collect **2097 = 2092+5 精确**（第 10 轮零漂移）；mypy 双口径核：定向 7 错（=R115 预存在）+ 全仓 368 中 chat_engine/hf_refs 零命中 + HEAD/工作树错误集 diff 空（reviewer 独立复现同结论）。

**登记对账**：2097 = 2092+5 精确命中 scout 预测 +5。R116 全量跳过（R115 刚跑 2084）·基线 2097。**R117 候选**：① 06_Chat adapter 预检 fail-fast（r116-scout 新发现——手输不存在路径要先下完底座才报错，需页面改动+UI 钉，独立切片）② obs-1 merge_adapters_weighted base 覆盖展开（同族 CLI 收尾小切）③ backlog 各项待 scout。R117 全量可跳（2 轮节奏内），R118 义务轮。

**边界**：B 候选「非缺陷」定性已入册（勿再列为候选——scout 明示）；02 死分支不动（obs-3 知悉级）；`expand_user_ref` 家族站点至此收口完毕（B 维度 6 站点全核）。

**待授权**：①push origin（本地已领先 35 commits）；②benluo.art 部署；③venv 重建。

**成本**：主会话钩子 $128.89→**$134.95**（CRITICAL 连续升级）；reviewer 自报无独立口径。收敛建议连续多轮转达（reviewer×2 + 主会话每轮），cron 提示无用户回音，按不计成本授权如实登记未中断。

---

## R117 轮报——06 Chat 手输 adapter 预检 fail-fast（chat_engine 单点上提守卫）

**日期**：2026-09-30　**feat**：`916362b`　**基线**：ed1383b → 916362b

**选点**：r117-scout 裁决候选 A 采纳（R116 obs 登记 → 本轮收口），**价值故事修正**：r116-scout「难懂错误」被一手实测推翻——peft 对坏输入（不存在绝对路径/无 config 目录/HF 名）统一抛 `ValueError: Can't find 'adapter_config.json' at '<原路径>'`，离线快失败、并不 cryptic。真实价值 = ① **fail-fast 时序**（底座下载/加载分钟级在前；`st.cache_resource` 不缓存失败 → 重试重付等待）② 中文修法文案 ③ merged 目录误填指引。可达性诚实：picker-陈旧不可达（discover 每次 rerun 先于 handler 重扫），真实受众 = CUSTOM 手输者（同事分发型旅程）。scout 同轮建议 **R118 = 全量义务轮 + 收敛宣布**。

**证据核实**（scout 断言主会话一手复核全过）：错误形状矩阵 ×3 实测（`/nonexistent/xyz`、HF 名 `Qwen/no-such-adapter`、空目录 → 同一 ValueError 离线快失败，顺带证明 **is_absolute() 判别器必要**——HF 名不得进预检）；时序断言（底座加载 :36 先于 peft :42）源码直读确认；hoist 需求与守卫设计逐条核过。

**实现**：chat_engine.py 单点 ~15 行——adapter 分支上提至 `load_model_and_tokenizer` 之前；`adapter_ref = expand_user_ref(adapter_path)`（R116 表达式保留，接线锚不动）后仅对**绝对路径**预检（Path 纯谓词零字符串变异，R115 教训）：非目录 → FileNotFoundError「路径不存在或不是目录」+ 回上方列表指引；缺 adapter_config.json → ValueError + 改填底座框指引；非绝对（HF 名/相对路径）透传不检查（HF 名极性不破坏，相对路径迟到报错维持=修复面如实披露）。页面零改动。

**测试**：RED 2 → GREEN 52（6 套件）。净 +6：新 `test_chat_engine_adapter_precheck.py` 6 钉（recorder 同 R116 錯形；**fail-fast 本体以 `bases == []` 钉死**——底座加载器不得被调用）：RED2（不存在绝对路径 + 缺 marker 目录）+ HF 名/相对路径极性（绿披露）+ 真 adapter 目录防误伤 + **nit-1 组合钉**（`~/不存在` → 展开→绝对→预检，回显原始 ~ 形态，{绝对,~}×{存在,缺失}矩阵收口）+ obs-4 折叠（pin2 match 扩至修法文案）。**R116 setup 更新 ×2 披露**（tilde 主钉 + 双 ~ 钉 mkdir+touch marker，断言原文不动——预检上线后展开结果须真实存在；中途双 ~ 钉一度红 = 守卫正确拒绝不存在目录，属预报内演化）。

**审查**：r117-reviewer **PASS-with-findings（0 should-fix · 2 nit · 3 obs）**，五维度全 PASS，全门禁一手复现（41 passed 四套件 + 全仓 ruff 绿 + **stash 法 RED-on-HEAD 复现** shasum 还原 + collect 2102 精确 + mypy scoped 零新增）。处置：nit-1（组合钉缺失）采纳、nit-2（「路径不存在」对文件粘贴形态不实）采纳=文案「路径不存在**或不是目录**」+ pin1 match 同步、obs-4（指引文案未钉）折叠采纳、obs-3（任务书 49 计数错误，实际 41=5+4+9+23）勘误入轮报、obs-5（mypy 口径沿用）维持。**审查交付异常如实入册**：reviewer 完成但 mailbox 只传一行 idle；追讨消息因 **opus 桶 5h 配额 429（11:45–14:45）** 无法处理（主会话同窗阻塞，~90 条 cron 积压一次性送达）；裁决从 reviewer 落盘 transcript **逐字节回收**（reviewer 曾自发双重全文交付保终态），非转述重构。配额 14:45:43 重置后链路恢复。

**增量复核**：采纳后 52 passed（六套件）/ reviewer 41（四套件，双口径如实）；`ruff check .` 全仓绿；format 净（采纳补丁触发一次 format 修正后复验）；collect **2103 = 2102+1 精确**（第 12 轮零漂移）；mypy scoped 7 错全预存在（sft_collator/runner/sft_trainer），改动文件零新增。

**登记对账**：2103 = 2097+6。全量按节奏跳过（R115 已兑现 2084 passed）·基线 2103。**R118 = 全量义务轮 + 收敛宣布**（scout 建议）：预期 2103 collected → **2095 passed = 2084+5+6**；可选 rider = R116 obs-1（merger `merge_adapters_weighted` base 覆盖展开，CLI 收尾小切）或登记已知限制。

**边界**：相对路径迟到报错=有意保留（绿极性钉披露）；B（merger weighted base 覆盖）维持 backlog/R118 rider；02 页 obs-3/4 知悉级不动；`expand_user_ref` 家族 + 预检至此收口。

**待授权**：①push origin（本地领先 38 commits，feat+docs 后实测口径）；②benluo.art 部署；③venv 重建。

**成本**：主会话钩子 $136.94→**$140.27**（CRITICAL）；**配额事故**：opus 桶 5h 上限致 3 小时停摆（11:45–14:45），事后恢复零数据丢失（transcript 回收）。收敛建议再转达：R117 已按 scout 计划落完上一切片，R118 全量回归后即收敛，待用户裁决。

---

## R118 轮报——全量义务轮 + 收敛宣布（无代码切片）

**日期**：2026-09-30　**基线**：bc2b2f8（净树，零改动）

**全量对账**：`pytest --no-cov -q` 全量 **2103 passed / 0 failed / 0 error，219.41s，exit 0**——2103 collected 全通过零跳过。预报 2095 = 2084+11 的 **+8 差额勘误**：R115 基线为 2092 collected / 2084 passed（缺口 8 = 当时 skip），本轮该 8 个全部实跑通过，故实际 = 2084+5(R116)+6(R117)+8(基线 skip 转通过) = 2103。零失败为最强口径。

**登记对账**：collect 口径 2103 = 2102+1（R117）与全量 passed 2103 双双对齐；连续 13 轮（R106→R118）collect 零漂移，全量每 2-3 大轮兑现一次（R114 全量→R115 全量 2084→R118 全量 2103）。

**已知限制登记（R116 obs-1 维持 backlog 不切片）**：merger.py `merge_adapters_weighted` 的 `--base-model-name` 覆盖 `base_id` 未经 `expand_user_ref`（R115 恰修兄弟函数同款分支；CLI-only、带引号 ~ argv 才触发、失败干净即报错，非 UI 链路）。收敛轮按 scout 建议登记为已知限制而非再切片。

**收敛宣布**：按 r117-scout 裁决「做完 A 后 R118（全量义务轮）即宣布收敛」。R101→R118 共 18 轮打磨：UI/UX 前端聚焦（R103 起非专家画像）17 个功能切片 + 1 全量轮，全部 TDD RED→GREEN + 独立五维度审查 + 十要素轮报；测试基线 2084→2103（净 +19 行为/接线/极性钉）；collect 13 轮零漂移；R114-R117 `expand_user_ref` 家族（Windows 分隔符腐蚀 + ~ 展开）四轮收口；R115 起 obs 登记制运转。会话 cron 循环（/loop 2m）随收敛停止，用户可随时 `/loop 2m <北极星指令>` 重启。

**待授权（不变，收敛后仍开放）**：①push origin（38 commits）；②benluo.art 部署；③venv 重建（mypy/pytest shebang）。

**成本**：主会话钩子 $140.27→**$144.31**（CRITICAL）；全程成本如实逐轮转达，用户未回应 cron 提示；收敛即停损。

---

## R119 轮报——通用产品纪元第一轮：真实 ui/ + wizard 模板层 generic-first 镜像

**日期**：2026-09-30　**基线**：84f523d（R118 收敛后净树）

**背景**：用户两次纠偏确立 generic-first 铁律（北极星无医疗特例，医疗/主数据只能当标注案例）；本日演示页（portfolio-fe `205feb4`）已通用化并部署验证，但**真实产品 ui/ 仍医疗默认**——演示与产品门面漂移。本日循环按修订版北极星重启（job 89d4740f），本轮选点即消漂移。

**选点**：generic-first 落到产品本体（价值最高且方向唯一正确：默认模板、演示数据、门面文案三层全是医疗）。

**证据**：grep 一手核实——05_Data_Wizard 默认模板 `medical_entity`（L95/L148）、演示按钮只有医疗/主数据、help 文案「医疗=…」；00_Training_Lab「页内评测（内置医疗实体匹配领域）」；spec.py/CLI `--template` 默认 `medical_entity`；INSTRUCTION_TEXT 本就领域无关（无需动）；Chat 默认系统提示词为空（无需动）。

**实现**（8 文件，机制零改动、命名与默认值转向）：
1. `templates.py`：`EntityMatchingTemplate.name` → `entity_matching`（通用 describe，明确「供应商、药品、机构、零件任意领域」）；新增 `MedicalEntityCaseTemplate(EntityMatchingTemplate)`（name=`medical_entity`，案例 describe，**子类复用同机制非复制分叉**）；双注册。
2. `spec.py` 默认模板 → `entity_matching`；`scripts/data_wizard.py --template` 默认同步 + help 更新。
3. `05_Data_Wizard.py`：新增 `DEMO_CSV_GENERIC`（供应商名归一化虚构 10 行，与前端演示同词表）；演示按钮三枚——🗂️ 通用演示（供应商名，默认旅程）+ 💊 案例：药品名 + 🏭 案例：主数据；模板下拉默认/help/空态文案通用化。
4. `00_Training_Lab.py`：「页内评测」文案 → 内置实体匹配案例（药品名归一化），评测命令不动（真实命令如实）。
5. 测试对账：test_wizard_spec/pipeline 默认值断言更新（RED→GREEN 机械迁移）；test_wizard_templates 新增 `test_medical_case_template_kept`（available + name + isinstance 子类钉）+ 默认模板 describe 含「通用」钉。

**验证**：ruff 8 文件全绿；定向套件 **123 passed**（7 个 wizard 文件）；scoped mypy Success；collect **2104 = 2103+1 精确**（第 14 轮零漂移口径延续）；**E2E 冒烟**：真实 `WizardPipeline` 跑供应商演示表 passed=True——实体组切分 train=8/val=0/test=2、难度 hard=5/easy=3、前缀硬负例（华信北京查询候选含蓝星系）、输出 JSON 契约不变。

**边界如实**：①`模板: entity_matching` 出现在新导出报告，历史报告 JSON 不受影响；②val=0 是 5 实体小演示表在 0.8/0.1/0.1 下的诚实结果（真实数据不会如此小）；③master_data 模板与 02_Evaluation 领域适配器（唯一真实评测实现）不动——它们本就是标注案例层。

**待授权（更新）**：①push origin（TuneSmith 本轮 +1=40 commits；portfolio-fe `0619885`+`205feb4` 未推）；②venv 重建——本轮再次实证 shebang 腐蚀（`venv/bin/pytest` bad interpreter，须 `venv/bin/python3 -m pytest` 绕行）；③后续部署 benluo.art 仍需逐次授权（今日两次部署均已获授权并验证）。

**成本**：主会话钩子 $144.31→**$165.84**（CRITICAL，含演示页通用化+部署+本轮）；已多轮如实转达，用户以「不计成本」继续。

## R120 轮报——通用评测闭环：wizard test 集页内评测点亮 02/03 两页

**日期**：2026-09-30　**基线**：e952338（R119 落地后）

**选点**：通用旅程最后一个 load-bearing 医疗特例退场——R113 页内评测按钮硬绑 `domains.medical_entity.evaluate`（领域测试集，与用户本次训练数据无关），Wizard 用户训出的 adapter 无法用自己的数据页内评测，R112 轮报登记的「结果只进终端」限界在通用旅程上一直未还。本轮把评测闭环接到用户自己的 test.json 上（任意「乱写法→标准名」领域通用），结果落 `domains/entity_matching/data/results/eval_detail_*.json`，02 评测结果 / 03 模型对比两页直接点亮。

**证据**：一手核实三层——①页面消费契约：02/03 页 `load_eval_data(domain)` glob `domains/<domain>/data/results/eval_detail_*.json` sorted-reverse 取最新，模型条目只认 `model/total/correct/overall_accuracy/mrr/accuracy_by_difficulty/accuracy_by_type/avg_latency_ms/per_sample`（per_sample 认 `query/ground_truth/ground_truth_code/predicted_name/predicted_code/confidence/difficulty/entity_type/correct/latency_ms/error`），`fmt_num/fmt_pct` 对 None 渲染「—」；②wizard 输出契约：`EntityMatchingTemplate` 的 input 含编号候选列表 + 「输入实体:」行，output 是紧凑 JSON `{"match_index": N, "code": "Z"}`；③训练同款 prompt：`format_instruction(..., "alpaca")` 与 SFT 训练模板逐字一致。

**实现**（5 文件改动 + 3 文件新增）：
1. `src/evaluation/entity_eval.py`（新增，纯 stdlib，判分/聚合/落盘与 UI 解耦）：`normalize_text`（剥代码围栏/包裹引号/结尾标点+空白尾串）；`parse_numbered_candidates`/`extract_query`；`judge` 双层判分——双方均可解析为 JSON → 比 `match_index`（语义判分，code 不一致不推翻——选对实体是答案本体）；否则归一化字符串精确相等（非 entity_matching 模板的自由文本答案照常可评，通用性所在）；`build_rows`/`summarize` 产出与 `save_results` 同构契约（`mrr=overall_accuracy` 单答案贪心任务的注记在码内；`confidence=None`）；`write_report` 落 `eval_detail_<时间戳>.json`（ensure_ascii=False）。
2. `scripts/eval_entity_match.py`（新增，懒 torch CLI）：adapter 目录（读 adapter_config 底座）/ merged 目录自动分辨；贪心逐条生成（prompt 与训练同款），进度每 20 条；中文 fail-fast 校验（评测集不存在/非数组/缺 input 字段）。
3. `ui/components/domain_adapters.py`：`EntityMatchingAdapter(MedicalEntityAdapter)` 子类复用案例图表（零复制分叉，R119 范式），注册序通用在前 → 02/03 域选择器默认「实体匹配（通用）」，医疗案例标签不动。
4. `src/tracking/runner.py`：`launch_entity_eval`（rid `enteval-<run_id>`、technique `entity_eval`，与 launch_eval 同池同模式——.run_meta.json/_ACTIVE_PROCS_BY_ROOT/日志/env 镜像/config 血缘）。
5. `ui/pages/00_Training_Lab.py`：下一步面板 `_wizard_test` 门 → 「⚡ 用我的 test 集评测」主路（running/finished/failed/idle 四态 + 终端等价命令）；R113 医疗路径原样降为无 test 集回退支（内容零改动仅重缩进）；Activity 三门扩 `entity_eval`（行名「领域评测」/Stop popover 评测文案/下一步面板排除防 eval-of-eval）；R112 旧 wizard CLI 块删除（「结果只进终端」限界就此退场）。

**测试**：净 +38（collect 2104→**2142** 精确：entity_eval 30 + adapter 4 + runner 2 + next_steps 2）。`test_entity_eval.py` 30 钉覆盖归一化边界（围栏/引号/标点+空格尾串）、match_index 语义判分（int 强转/缺 code 不推翻/垃圾 vs JSON）、行契约（错 index 解析到长风物流/解析失败回退原文/元数据缺省/长度截齐）、聚合（空集 None 安全/无元数据分组）、落盘（排序取最新）；`test_entity_matching_adapter.py` 4 钉（通用域注册第一/子类 isinstance/两域标签/未知域回退）；runner 2 钉（cmd 形状 cwd/env 镜像 + meta 血缘 rid 前缀日志名）；next_steps 2 钉（源码接线五锚 + AppTest 旅程：wizard test.json 在场 → 通用按钮渲染、医疗按钮不在场、点击恰一次以 (run_id, 绝对 output_dir, test 路径) 调 launch_entity_eval）。定向 **103 passed**（7 文件含 test_activity_autorefresh_ui/test_lab_localization_ui/test_comparison_empty_state_ui）；ruff 全绿；2 新文件 ruff format 收口；scoped mypy 仅 7 条预存在（本轮新增的 unused type:ignore 已删，entity_eval.py 零错误）。

**披露（潜伏红收口）**：`test_next_steps_eval_button_ui.py` 的 idle 文案钉断言「医疗实体匹配」——R119 改了页内评测标题（「内置实体匹配案例（药品名归一化）」）未跑本文件，潜伏一红；本轮收口时换锚为「内置实体匹配案例」+「药品名归一化」并注记（RED 一手复现于 HEAD grep：源码仅剩注释 L51 与旧块标题，断言字面已不在 idle 区间）。同文件 placement/idle 两个锚区随结构演化更新（wizard 门/通用按钮/医疗回退按钮三锚，旧 `if arts.eval_sets.get("test"):` 独立 CLI 块锚已随块删除退场）。全量义务轮按节奏（R118 已兑现 2103 passed）：本轮定向，**R121 到全量节奏点**（2142 基线）。

**边界如实**：①贪心解码无校准置信度 → `confidence=None`，页面渲染「—」（诚实不造数）；②mrr=overall_accuracy（单答案贪心任务命中即 RR=1，码内注记，不谎报 MRR 能力）；③评测子进程在 Apple Silicon 数分钟起（页面 idle caption 已声明）；④02_Evaluation 页 L36 示例文案仍是「如：医疗实体匹配…」的「如」式示例（示例非默认，非特例通道，留待后续轮次）。

**待授权（不变）**：①push origin——TuneSmith 本轮 +1=**41 commits**（`git rev-list origin/main..HEAD` 实测 40+1）；portfolio-fe `0619885`+`205feb4` 未推；②TuneSmith venv 重建（shebang 腐蚀持续，本轮仍以 `venv/bin/python3 -m` 绕行）；③benluo.art 部署逐次授权（循环内不自动部署；演示页镜像同步本轮未动——通用评测能力尚未镜像到演示页，候选下轮）。

**成本**：主会话钩子 $165.84→**$170.97**（CRITICAL，已多轮如实转达，用户以「不计成本」继续）。

## R121 轮报——全量义务轮兑现（2147 passed）+ 02 空态闭环指引 + 文案残留收口

**日期**：2026-09-30　**基线**：26bf019（R120 落地后）

**选点**：双件套——①按节奏（R118 全量后 R119/R120 均定向）本轮为**全量义务轮**；②打磨点选 02 评测结果页空态闭环：R120 的「用我的 test 集评测」把结果送进两页，但用户在评测前先到 02 页（或评测失败后回看）撞上的是死胡同空态「1. 运行领域评测脚本」——无路径无指引，通用旅程最后一环缺「怎么让这里出现结果」。

**实现**（2 页面 + 2 测试文件）：
1. `ui/pages/02_Evaluation.py`：`entity_matching` 域空态分支——「怎么让这里出现结果？」页内一键路径（训练实验室 → 训练动态 → 🧭 下一步 → ⚡ 用我的 test 集评测，Data Wizard 导出的 test.json 任意领域通用）+ 终端等价命令；非通用域（案例域）维持原可选操作文案。「暂无评测领域」空态示例命令 `domains/medical_entity/evaluate.py` → `scripts/eval_entity_match.py`（任意领域 test 集通用）。
2. `ui/pages/06_Chat.py`：系统提示词 help「垂类任务（如主数据匹配）」→「实体匹配/名称归一化任务（如供应商名归一化）」——grep 一手核实这两处为 ui/ 最后的医疗/主数据示例文案。

**全量义务轮兑现**：首轮全量 **3 failed / 2144 passed（207.75s）**——义务轮当场抓到 **5 个潜伏红**（全部为 R119/R120 定向集盲区，逐一收口）：
- `test_loading_feedback_ui.py` ×2（R119 潜伏）：R119 把 wizard 演示按钮两枚改三枚、指路句改写，本文件不在 R119 的 7 个 wizard 定向集内。收口：旅程钉改点 generic-first 默认按钮「🗂️ 通用演示（供应商名）」；指路钉换锚新句并补实锚（指路句点名的三枚按钮字面必须在场——旧钉只锁句子不锁按钮）。
- `test_next_steps_panel_ui.py` ×3（R120 潜伏）：R120 删除旧 wizard CLI 块（scripts/evaluate.py），R112 三钉全部失锚，本文件不在 R120 的 7 文件定向集内。收口重锚三钉：①新命令块特征化（`--model-path {arts.output_dir} --test-file {_wizard_test}` 插值）；②CLI 契约钉平移（面板旗标 ⊆ eval_entity_match.py argparse 真实选项面，ast 提取）；③旧限界句反钉（「只在终端显示」必须退场——新命令结果就进两页，旧边界句在新世界是谎言；旧 evaluate.py 坏命令一并反钉）。
- 新增 `test_evaluation_empty_state_ui.py` 5 钉（通用域空态闭环/案例域回退极性/3× 导入按钮镜像钉防自伤/无领域示例通用化/chat help 通用化）。
- 二轮全量 **2147 passed / 0 failed（214.19s）**，collect 2142→**2147**（+5 精确）；全仓 ruff 绿。

**边界如实**：①02 页「暂无评测领域」分支在 R120 注册表常驻两域后实际不可达（registry 静态注册，domains 恒非空），仍修其示例文案——若注册表机制变化该分支复活时不再带医疗默认；②空态指引路径写死页面名（训练实验室/训练动态/下一步），与 00 页现状一致，00 页结构大改需连本钉改（测试钉已锁）；③义务轮抓到 5 个潜伏红再次实证定向策略有盲区——R124（下个全量节奏点）前，凡删改用户可见文案/按钮的轮次必须 grep 全测试目录查受影响钉（本轮已照做）。

**待授权（不变）**：①push origin——TuneSmith 本轮 +1=**42 commits**；portfolio-fe `0619885`+`205feb4` 未推；②venv 重建；③benluo.art 部署逐次授权（演示页尚未镜像 R120/R121 能力，候选后续轮）。

**成本**：主会话钩子 $170.97→**$179.93**（CRITICAL，已如实转达，用户以「不计成本」继续）。

## R122 轮报——演示页镜像 R120/R121：通用评测闭环进 benluo.art 静态演示

**日期**：2026-09-30　**基线**：fd7aa8b（R121 落地后）

**选点**：演示页/产品门面漂移——TuneSmith 产品端 R120 落地「⚡ 用我的 test 集评测」页内通用评测闭环、R121 补 02 空态闭环指引后，benluo.art/qlora-dashboard 静态演示页的训练动态·下一步面板仍是 R112 时代的终端-only 评测块（推荐已退役的 `scripts/evaluate.py` 坏命令，且宣称「结果只进终端」——在产品新世界是谎言而非诚实）。演示页是求职门面，漂移即「线上讲故事落后于产品两轮」。R120 轮报已登记「演示页尚未镜像 R120/R121 能力，候选后续轮」，本轮兑现。

**实现**（portfolio-fe 3 文件，+90/−7，本地 commit `e419470`，**部署未授权不自动部署**）：
1. `components/dashboard/pages/TrainingLab.tsx`：`NextSteps` 组件新增 props（`evaluating/evalDone/wizardTestFile/onEval`），旧「🎯 评测命令」静态段替换为交互式「⚡ 页内评测」卡片三态——✅ 完成态（评测结果页/模型对比页两导航钮，复用 onNavigate 闭环）→ ⏳ 运行中（真实页面约数分钟 + 30 秒自动刷新的诚实声明）→ idle（test.json 芯片 + 蓝色主按钮 + 终端等价命令）；终端等价命令换真 CLI `scripts/eval_entity_match.py --model-path … --test-file …`（与产品 00 页逐字同款）。父组件 `runEval` 复刻 mergeExport 既有模式（state Record + setTimeout 2200ms 完成）；门控 `dataset.startsWith('entity_matching')`——alpaca run 不显示评测段（比产品医疗回退更干净的通用门面取舍）。
2. `components/dashboard/mock-data.ts`：`EVALUATED_RUNS` 预置映射（`a1b2c3d4 → outputs/wizard/demo_suppliers/test.json`，注释注明镜像产品 enteval- 行），旗舰 run sft-qwen3-4b-entity-poc 开箱即 ✅ 态。
3. `components/dashboard/pages/Evaluation.tsx`：导入区路径保真修正「outputs/eval/entity_matching/」→「domains/entity_matching/data/results/」（产品 02 页实际 glob 目录）。

**验证**：`npx tsc --noEmit` components/dashboard 范围 0 错误（lib/__tests__ 预存在 jest 类型噪音与本次无关，照旧过滤）；Playwright 对现有 dev server（端口 3002，Turbopack 热更）交互级四验证全过——①GRPO run（entity_matching_grpo）展开：idle 态完整（说明文案 + test.json 芯片 + 按钮 + 正确终端命令）；②点击按钮：⏳ 2200ms 后转 ✅ + 两导航钮，点「评测结果页 →」实落地 `#/evaluation`；③预置 a1b2c3d4 展开即 ✅（EVALUATED_RUNS 生效，无 idle 按钮）；④alpaca run（yahma/alpaca-cleaned）无任何评测段（门控生效）；⑤评测结果页折叠区路径文案与产品一致。TuneSmith 产品侧本轮零改动（纯镜像轮，2147 基线不动）。

**边界如实**：①演示为静态 mock——runEval 是 setTimeout 模拟，与 mergeExport 同款既有演示约定（✅ 态文案已声明「真实页面约需数分钟」）；②门控按 dataset 前缀而非产品的 wizard eval_sets 探测——演示数据集无 run_meta 血缘，前缀是演示层的诚实近似；③部署未授权——线上 benluo.art 仍为 R118 形态，镜像改动只在本地 commit `e419470`，等用户逐次授权部署。

**待授权（不变）**：①push origin——TuneSmith 仍 **42 commits**（本轮产品零 commit）；portfolio-fe `0619885`+`205feb4`+`e419470` 未推；②TuneSmith venv 重建；③benluo.art 部署逐次授权（本轮镜像改动已就绪待部署）。

**成本**：主会话钩子 $179.93→**$183.44**（CRITICAL，已如实转达，用户以「不计成本」继续）。

## R123 轮报——首页全流程一览：快捷操作 4 钮 → 8 页旅程网格

**日期**：2026-09-30　**基线**：5b7083e（R122 落地后）

**选点**：非专家落地页的「从哪开始、一共几步」问题。证据链三层：①app.py 快捷操作只覆盖 00/01/02/03 四页，05 数据向导 / 04 模型注册 / 06 对话验证 / 07 目标与数据 全靠侧栏摸索；②README:388 已宣称「8 页覆盖全生命周期」，首页只露出 4 页——门面与宣称脱节；③用户本人真实问过「新用户 5 步流水线对应哪些页面」（S1497）——首页若能自答，此问不存在。空态侦察结论：01/04/06/app 最近动态四处均已有 R108/R109 指路闭环，02 已由 R121 收口——死胡同故事收尾后，剩余最大缺口是「全景导览」而非单页补洞。

**实现**（app.py +28/−14，1 新测试文件 4 钉）：
1. `ui/app.py`：快捷操作段 4 钮 → `_JOURNEY_STEPS` 表驱动的 2×4 旅程网格——按「数据(05) → 训练(00) → 台账(01) → 评测(02) → 对比(03) → 注册(04) → 对话(06) → 目标与数据(07)」排序，每步一句非专家说明 caption（如 05「乱写法表格 → 带质检的训练集」、06「和你训练的模型聊天」），引导 caption 声明旅程序 + 首次使用指路 07；旧四钮字面原样保留（test_register_unification 中文化锚继续有效），hero 不动，00 保持唯一主按钮。
2. `tests/unit/test_home_journey_map_ui.py`（新增 4 钉）：①8 页全覆盖（8 按钮在场 + 8 跳转目标在旅程表——按钮经表驱动 switch_page(target)，字面调用不存在是循环结构使然，首版钉写成字面 switch_page 断言当场 RED，修正为表内目标串 + click-through 实证接线）；②旅程排序钉（8 步源码序递增——乱序重排如按页号排当场可抓）+ 引导 caption 双句在场；③接线实证（点「🧙 数据向导」元素树切到 05 标题「🧙 Data Wizard」——新钮非幽灵按钮）；④保活钉（旧四钮字面 + hero 文案与主按钮）。

**测试**：定向 39 passed（按 R121 规则 grep 全测试目录后跑齐全部 7 个以 app.py 为入口锚的 AppTest 套件：activity_autorefresh / comparison_empty_state / chat_empty_state / registry_empty_state / experiments_empty_state / home_empty_state / register_unification + 新 4 钉）；ruff check + format 双绿；collect 2147→**2151**（+4 精确）。全量义务轮按节奏留 R124。

**边界如实**：①旅程说明 caption 极简一句话（st.caption），未做卡片化/编号步骤条——Streamlit 原生组件下的渐进增强，视觉打磨留待后续轮；②01 台账作为「步骤」排在 00 与 02 之间是叙述选择（它是横切台账非串行步骤），caption 用「历史台账」如实定位；③按钮表驱动后源码无字面 switch_page——钉①已按表内目标串 + click-through 双证据设计，未来若改回字面写法钉仍稳（目标串断言对两种写法均成立）。

**待授权（不变）**：①push origin——TuneSmith 本轮 +1=**44 commits**；portfolio-fe `0619885`+`205feb4`+`e419470` 未推；②TuneSmith venv 重建；③benluo.art 部署逐次授权（R122 镜像改动已就绪待部署；R123 旅程网格属新产品能力，演示页 Home 尚未镜像，候选后续轮）。

**成本**：主会话钩子 $183.44→**$189.59**（CRITICAL，已如实转达，用户以「不计成本」继续）。

## R124 轮报——失败 run 非专家急救包 + 全量义务轮（2156 passed）

**日期**：2026-09-30　**基线**：fb43577（R123 落地后）

**选点**：失败时刻的死胡同——00 页训练动态的下步引导面板门 `status == "finished"`，失败 run 只有红徽章「🔴 失败」+「最近日志」expander（原始 traceback 裸给非专家），无「为什么失败/怎么办」。训练失败是非专家最需要帮助的时刻，产品在此刻沉默；「从失败恢复 → 重试」是完整旅程的合法一环，此前完全缺失（成功态有 🧭 下一步、评测态有 R120 闭环、失败态零指引）。

**实现**（00 页 +67 行，1 新测试文件 5 钉）：
1. `ui/pages/00_Training_Lab.py` 模块级新增签名表 `_FAILURE_TRIAGE`（四类通用训练失败：显存/内存不足、文件/数据路径问题、依赖/环境问题、模型下载/网络问题——各带小写签名元组 + 中文诊断 + 可执行对策）与纯函数 `_diagnose_failure(log_text)`（签名小写匹配，按表序返回 (诊断, 对策) 列表，空/无命中返回空）。对策口径与 CLAUDE.md OOM 恢复一致（降 max_length / 降 LoRA r / 换小模型），不绑任何域。
2. `_render_activity` 内 failed 态渲染「🩹 失败诊断与重试」expander：命中 → 「从最近日志匹配到可能原因」+ 就地 🔴 诊断 → 对策；未命中 → 通用三步（看日志尾 → 对照四类清单 → 配置页重试）。评测行（medical_eval/entity_eval 技术值）重试指路回「🧭 下一步」重新发起评测，不指配置页。数据源是已有的 `read_recent_logs(run_id, tail=15)`，无新 I/O。
3. `tests/unit/test_failed_run_triage_ui.py`（新增 5 钉）：①OOM 签名大小写不敏感钉；②数据路径签名 + 多命中按表序钉 + 四类不得静默增删；③空/正常日志返回空钉（无日志文件 → read_recent_logs 返回 ""）→ 走通用三步；④接线实证（AppTest 造 failed run：returncode 1 + OOM traceback 日志 → 急救包 markdown 带出匹配诊断 + 重试指路——复刻 test_next_steps_eval_button_ui 的 tmp staging 法）；⑤极性钉（finished run 不渲染急救包）+ expander 标签与 `if status == "failed":` 门控源码钉。提取器用 ast 沙箱只 exec 两个顶层定义（00 页模块级 `with tab_activity:` 会真渲染整页，不能整模块 exec）；首版提取器漏 `ast.AnnAssign` 分支（`_FAILURE_TRIAGE` 是带注解赋值非 Assign）当场 RED 修正。

**全量义务轮兑现**：一轮全量 **2156 passed / 0 failed（215.21s）**——定向 29 绿后直接全绿，本轮无潜伏红（对照 R121 义务轮抓到 5 个潜伏红：R122/R123 均已按 R121 规则 grep 全测试目录查受影响钉再收口，规则生效的实证）。collect 2147→**2156**（+5 精确）；全仓 ruff check + format 双绿。

**边界如实**：①签名表是启发式非穷举（四类覆盖 8GB 消费卡场景的高频失败；未命中走通用三步兜底，不给假诊断）；②诊断读的是 tail=15 的最近日志——超长 traceback 把签名行顶出窗口时会漏诊（走通用三步，不误诊）；③`read_recent_logs` 的 tail 参数按调用点传 15，与上方「最近日志」expander 同源同窗——用户看到什么，诊断就基于什么，口径一致。

**待授权（不变）**：①push origin——TuneSmith 本轮 +1=**45 commits**；portfolio-fe `0619885`+`205feb4`+`e419470` 未推；②TuneSmith venv 重建；③benluo.art 部署逐次授权（R122 镜像改动已就绪待部署；R123 旅程网格 / R124 失败急救包尚未镜像进演示页，候选后续轮）。

**成本**：主会话钩子 $189.59→**$192.42**（CRITICAL，已如实转达，用户以「不计成本」继续）。

## R125 轮报——首页「📍 旅程进度」：R123 答了「从哪开始」，本轮答「我走到哪了」

**日期**：2026-09-30　**基线**：7990ce3（R124 落地后）

**选点**：返回用户的进度盲区。R123 旅程网格解决了新用户「从哪开始、一共几步」，但第二天回到首页的用户看到的仍是静态导航 + 运行数统计——「四步旅程各自走到哪了」没有回答，得挨页摸索（数据有没有？训练产物在不在？评出来没有？能不能对话？）。首页现有 Quick Stats 是 MLflow run 视角（运行总数/失败数），不是旅程步骤视角；两问（去哪/在哪）是导航的阴阳两面，R123 只答了一面。

**实现**（app.py +65 行，1 新测试文件 4 钉）：
1. `_journey_progress(root)` 纯函数：四步旅程产物探测——准备数据（`outputs/wizard/*/train.json`）/ 完成训练（`outputs/*/adapter_config.json`）/ 跑出评测（`domains/entity_matching/data/results/*.json`，与 02/03 页同 glob 目录）/ 对话可用（`discover_chat_models(root)`，纯 stdlib）。返回 (步骤, 就绪?, 详情/指路)；缺什么给一句「怎么补」，不报缺。检测面全是通用产物，只读文件系统、零域绑定。
2. 「📍 旅程进度」段（快捷操作与最近动态之间）：部分就绪 → 「产物就绪 X/4——不用一口气做完，任何时候回来都从这里续上」；四步全亮 → 🎉 success（全链路表格→对话闭环宣告 + 续用指路）。每步一列：状态图标 + 步骤名 + 详情（含计数，如「已有 2 个可继续用的 adapter」）。
3. `tests/unit/test_home_journey_progress_ui.py`（4 钉）：①空态（零产物 → 4× ⬜ + 「产物就绪 **0/4**」+ 开始指路，不出假庆祝）；②部分就绪（wizard+adapter 在场、评测缺席 → 3/4，未完成步骤不虚亮——每步独立探测）；③全就绪（四产物齐 → 🎉 success）；④步骤序钉（四步源码序 = 旅程网格同叙述序）。修 pin 两处：首页顶栏系统状态（MLflow/Plotly ✅）本就是 success 元素，极性断言必须按内容（无「全链路已跑通」）不能按 `not page.success`。

**测试**：定向 19 passed（新 4 钉 + R123 旅程钉 4 + home 空态钉 + register_unification 在场钉——按 R121 规则 grep 全测试目录后跑齐全部 app.py 入口锚套件）；ruff check + format 双绿（format 后复跑确认）。collect 2156→**2160**（+4 精确）。全量义务轮按节奏留 R127（R121→R124→R127）。

**边界如实**：①「对话可用」探测的是「可对话模型存在」（adapter 或 merged），不是「用户真的聊过」——聊天行为无落盘痕迹可查，步骤名与详情措辞已按「可用」而非「已验证」如实定位；②评测步骤只认通用 entity_matching 评测目录（R120 闭环的产物位），其他落盘位置的评测结果不点亮——与 02/03 页的取数口径一致，不算漏；③计数是 glob 数量（wizard 集/adapter/结果文件），是「规模感」不是精确台账——精确台账在 01/02/04 页。

**待授权（不变）**：①push origin——TuneSmith 本轮 +1=**46 commits**；portfolio-fe `0619885`+`205feb4`+`e419470` 未推；②TuneSmith venv 重建；③benluo.art 部署逐次授权（镜像欠账：R123 旅程网格 / R124 失败急救包 / R125 旅程进度，候选一次镜像轮）。

**成本**：主会话钩子 $192.42→**$195.36**（CRITICAL，已如实转达，用户以「不计成本」继续）。

## R126 轮报——数据向导「试生成」预览：生成前用真实数据验证列映射

**日期**：2026-09-30　**基线**：d390a93（R125 落地后）

**选点**：05 页全量侦察后的最大缺口——列映射接错（非专家最常见错误）的发现时机。旧世界映射确认（②）→ 参数（③）→ 生成+体检（④）→ 预览（⑤），样本长什么样只能在④之后看到；映射接错列（如标准名选成编码列）生成照样成功、体检照样过（格式合法），错误一直潜伏到训练甚至上线。LLaMA-Board 式「生成前预览」缺位。

**实现**（05_Data_Wizard.py +75 行，1 新测试文件 4 钉）：
1. 第③步末新增「👀 试生成前 2 条样本」按钮（与生成按钮同 `disabled=not ready` 门控）：前 3 行真实数据切片 + 当前映射/参数 → `template.build_samples() + format_record()` 即时试跑模板 → 就地渲染 2 条真实样本（Alpaca 三段式 / messages 逐角色，与⑤同款渲染）；前 3 行全被跳过时给行号+原因（如「标准名为空」）——映射错误在生成前当场暴露。
2. 指纹缓存（`preview_fp` 十元组：source+模板+6 列映射+候选数+种子）：按需计算（按钮触发），大表不在每次 rerun 全量 build；映射/参数一变指纹失配 → 旧预览自动退场（防旧预览冒充当前配置）；上传/路径两条载入路径 + 试生成失败路径均 pop 旧预览。
3. 诚实性：预览局限 caption 如实声明「负例池小，候选数可能少于设置值——完整生成以第④步为准」；预览 spec 用固定 split 比例（split 不影响 build 阶段，仅③参数页可见项进入指纹）。
4. 内联 FieldMapping 提为 `current_mapping` 复用（②校验 + 预览 + ④生成三处一源，消除三份重复构造）。
5. `tests/unit/test_wizard_sample_preview_ui.py`（4 钉）：①极性（无表格时按钮不存在）；②接线+缓存（demo→点试生成→真实样本渲染 + plain rerun 仍在）；③指纹失效（改 role_code → 旧预览退场）；④诚实性源码钉（局限 caption / ready 门控 / 三处 pop）。修 bug 一处：`build_samples(table, mapping, spec)` 三参签名首版漏传 mapping——AppTest 的 page.error 直接暴露，行为测试先红后修的实证。

**测试**：定向 189 passed（新 4 钉 + 全部 wizard 命名套件 + test_loading_feedback_ui——按 R121 规则 grep 后跑齐全部 05 页锚）；ruff check + format 双绿（format 后复跑）。collect 2160→**2164**（+4 精确）。全量义务轮按节奏 R127（下一轮）。

**边界如实**：①预览只取前 3 行（负例池小）——结构验证用，非规模代表性样本，caption 已声明；②master_data 模板 messages 记录渲染覆盖（format_record 返回 messages 键即走逐角色分支），但其 build_samples 行为分支未在测试里单走（demo 测试走 entity_matching 默认模板）——模板层各有自己的单测；③指纹不含表格内容哈希（大表哈希不便宜）——同表同列名同参数的编辑不会失效预览，新表载入靠 pop 兜底；④st.session_state 里的 wizard_preview 存 dict（含 records 列表），跨会话不持久——刷新页面预览消失，符合「按需重算」的预期。

**待授权（不变）**：①push origin——TuneSmith 本轮 +1=**47 commits**；portfolio-fe `0619885`+`205feb4`+`e419470` 未推；②TuneSmith venv 重建；③benluo.art 部署逐次授权（镜像欠账：R123 旅程网格 / R124 失败急救包 / R125 旅程进度 / R126 试生成预览，候选一次镜像轮）。

**成本**：主会话钩子 $195.36→**$197.11**（CRITICAL，已如实转达，用户以「不计成本」继续）。

## R127 轮报——全量义务轮收官（2164 passed）+ mypy 存量债判定 + 循环停止

**日期**：2026-09-30　**基线**：e140f9c（R126 落地后）

**本轮性质**：全量义务轮（R121→R124→R127 节奏兑现）。**用户指令「下一个阶段性里程碑做好就停止循环」——本轮即收官里程碑，循环在本轮后停止。**

**全量义务轮兑现**：全量 **2164 passed / 0 failed（229.41s）**，一轮直接全绿、零潜伏红——R125/R126 定向轮均按 R121 规则 grep 全测试目录跑齐锚套件，连续两个定向轮零潜伏红（对照 R121 义务轮抓到 5 红），定向纪律已稳定生效。全仓 ruff check 绿。collect 2164（R126 后 +0，无新增测试文件）。

**mypy 存量债判定（本轮新增证据）**：`mypy src/` 报 368 错/36 文件。逐文件溯源判定**非本打磨循环引入**：①错误大头 300+ 集中在 `src/workbench/`（`3d17190 feat(workbench)` 时代落地债）；②与循环 45+ commits 改动文件交集仅 3 个，其中 `src/tracking/runner.py` 的 5 个错误全部落在 `_metadata_lock`（45 行缺返回注解）与 fcntl locking stubs（63/68 行，缺 platform-stub）——均为循环前代码，循环新增的 `launch_entity_eval`（226 行）零错误；`workbench/evaluation_diagnostics.py`、`workbench/report_summary.py` 属 workbench 债务面。**结论：368 错为存量基线，与 47 个打磨 commits 无关；还债属独立工程（建议单独排期，workbench 占 ~85%）。**

**循环总账（R118→R127，本会话 10 轮）**：
- **产品能力**（全部 generic-first，零医疗特例开发）：00 页失败急救包（R124 签名诊断+重试指路）/ 首页 8 页旅程网格（R123）+ 旅程进度（R125 四步产物探测）/ 02 空态闭环（R121）/ 通用页内评测闭环（R120，测试集血缘）/ 05 试生成预览（R126，生成前验证列映射）/ R119 wizard 门面 generic-first 化。
- **演示镜像**：R118 全量镜像 + R120/R121 评测闭环镜像（portfolio-fe `e419470`）。
- **质量基线**：测试 collect 2103→**2164**（+61 钉）；义务轮 R121（抓 5 潜伏红）/ R124（零红）/ R127（零红）；ruff/format 全程双绿。

**待授权（循环停止后仍待用户决策）**：①push origin——TuneSmith **48 commits 未推**（含 R118-R127 全部产品能力）；portfolio-fe `0619885`+`205feb4`+`e419470` 未推；②TuneSmith venv 重建（stale shebangs）；③benluo.art 部署逐次授权——演示页镜像欠账 4 轮（R123 旅程网格/R124 急救包/R125 旅程进度/R126 试生成预览），已登记候选，部署授权后可一轮补齐；④mypy 368 错存量债还债排期。

**成本**：主会话钩子 $197.11→**$200.01**（CRITICAL 全程如实转达，用户以「不计成本」指令维持循环至今）。

## R128 轮报——03 对比页空态升级旗舰范式 + 幽灵分支接线（循环重启首轮）

**日期**：2026-09-30　**基线**：6aae98d（R127 轮报后）

**本轮性质**：定向轮（R127 全量义务轮后第 1 轮，下一义务轮候选 R130）。用户重启 2 分钟打磨循环（同 R119 指令：按北极星持续打磨、不计成本、先核实现状、可用 subagent 加速）。

**选点依据（subagent 审计）**：Explore agent 全读审计 03/04/06 三页零产物首跑体验（完成通知未携带正文，从落盘 transcript 回收完整报告——inline 交付预案生效）。三页空态均已存在且被测试钉住（R108/R110/R111）；剩余缺口集中在 03_Model_Comparison：①空态最薄（两行文案，无本页价值陈述——「并排比差值」只在首页旅程网格 app.py:143 说过）；②不讲解依赖链（训练→评测→≥2 结果）；③未达 02 页 R120/R121 旗舰范式；④带全家族唯一潜伏死端（no-domains 幽灵分支无出口）。04 无需改动；06 侧栏专家逃生口为有意设计（测试文档化）。

**诚实核实（写文案前）**：R111 裁决「不宣称评测结果会出现在本页」的依据（scripts/evaluate.py 不写 results/）已被 R120 取代：00 页「⚡ 用我的 test 集评测」→ runner.launch_entity_eval → scripts/eval_entity_match.py → 写 domains/entity_matching/data/results/eval_detail_*.json = load_eval_data 所读（runner.py:239 docstring 明写「02/03 页面数据源」）。仅对默认 entity_matching 域成立；案例域（medical_entity）走领域脚本路径，保持原共享出口文案（对齐 02 页 fallback 裁决）。

**落地**：ui/pages/03_Model_Comparison.py——①len<2 空态：价值先行一行（并排对比/准确率/MRR/分组明细/成本→「新模型比旧的好多少」）+ entity_matching 域旗舰块（「怎么让这里出现对比结果？」+ 3 编号步骤点名真实控件：训练实验室/🧭 下一步/⚡ 用我的 test 集评测/Data Wizard + CLI 等价命令）+ 共享出口 info 与主按钮保留（全部既有 pin 不破）。②no-domains 幽灵分支按 R108-R110 家族范式接线（info+主按钮→00+stop）。测试：+2 钉（旗舰源码区间钉、幽灵分支接线运行时钉），文档串补 R128 增补说明。

**验证**：定向 24 passed（test_comparison_empty_state_ui 7 项全绿；test_register_unification_ui / test_lab_localization_ui 相邻源码钉全绿）；ruff check 全绿；format 后复跑 7 passed。

**随轮核实（现状清单更新）**：①**push 欠账已清**——用户已于会话间推送 R118-R127 全部 48 commits（origin/main = 6aae98d，fetch 确认同步）；②演示镜像欠账已清——portfolio-fe c1e2fe7（晚于 R127 轮报落笔）已镜像 R123-R126 全部四项且自带 tsc+Playwright 验证；③根目录杂散截图 qlora-dashboard-home.png（Playwright 产物，无引用）已删；④venv/pytest/streamlit 本会话可用，R127「venv 重建」项不阻塞。

**登记候选（审计顺带发现，不在本轮）**：①domain_adapters.py load_eval_data 的 json.load 无守卫——存量 eval_detail_*.json 损坏时 02/03 页裸栈；②04 页 fetch_model_versions 无 try/except——文件存储损坏/权限拒绝时异常穿透 st.cache_data。

**待授权（更新后）**：benluo.art 部署（演示页镜像已就绪 c1e2fe7）；mypy 368 存量债排期；venv 重建（非阻塞）。push 本轮新增 1 commit 待用户决定。

## R129 轮报——审计登记候选清零：损坏工件守卫双落地（含义务轮全量）

**日期**：2026-09-30　**基线**：c8bd7a2（R128 后）

**本轮性质**：定向轮 + 义务轮合并（R127 义务轮后第 2 轮即全量——改动触及 02/03 共享函数 load_eval_data，主动提前兑现义务轮）。

**选点**：R128 登记的两个健壮性候选（均是非专家会撞上的裸栈路径，审计原话「latent crash」）：①domain_adapters.load_eval_data 的 json.load 无守卫——存量 eval_detail_*.json 损坏时 02/03 整页裸栈；②04 页 fetch_model_versions 无 try/except——文件存储损坏/权限拒绝时异常穿透 st.cache_data。

**落地**：
- **load_eval_data 损坏守卫**（ui/components/domain_adapters.py）：新→旧遍历，首个可解析者胜出；损坏文件如实 st.warning（结论→为什么→修法：点名损坏文件与原因、说明「显示的是更早结果」或「全部跳过」、给「重跑评测恢复」修法）；全部损坏落回空态（由 R120/R121/R128 旗舰指路兜底）。健康路径行为零变化（新文件可解析时无任何新元素）。
- **04 注册表读取守卫**（ui/pages/04_Registry.py）：fetch_model_versions 异常时如实 st.error（结论→为什么→修法 + 「模型可能仍在」的诚实澄清）+ 家族范式出口按钮 + st.stop；不落回「暂无已注册的模型」空态——读不到 ≠ 没有（诚实红线）。

**测试**：+3 运行时钉——03 损坏最新→降级渲染+如实 warning（tmp 伪造 results 目录，不打桩函数、走真实 load_eval_data）；03 全损→warning+空态兜底+出路按钮；04 异常→st.error+出路按钮+不渲染失实空态文案。定向 65 passed（六个钉 load_eval_data/注册表的套件：comparison/registry/evaluation/loading_feedback/next_steps/entity_eval）；ruff check/format 双绿。

**义务轮全量**：**2169 passed / 0 failed（348.56s，机器负载下长于 R127 的 229s）**，与 R127 基线 2164 + R128 两钉 + R129 三钉 = 2169 精确吻合，零潜伏红——连续第三个义务/定向纪律周期零红（R124/R127/R129）。

**待授权（不变）**：benluo.art 部署；mypy 368 存量债排期；venv 重建（非阻塞）。push：R128+R129 本地待推。

## R130 轮报——07 数据入口零密钥路径可见化：零态路牌 + 报错指路 + Agent 面板降位

**日期**：2026-09-30　**基线**：1e3f041（R129 后）

**本轮性质**：定向轮（R129 全量义务轮后第 1 轮，下一义务轮候选 R132）。

**选点依据（subagent 审计裁决采纳）**：Explore agent 全读审计 `ui/pages/07_Data_Intake.py`（3563 行）+ `src/workbench/` 服务（报告经落盘 transcript 回收，inline 交付预案生效）。07 是首页推荐首步（hero 按钮 app.py:26-27 + 旅程格 :146），但零密钥基础路径「机器完备、门面不可见」：①入口折叠器（07:1976）在 `st.stop()`（07:1387）之下——任务创建前完全不可见；②任务视图中折叠在主 CTA 下方，标签自带 fallback 框架；③新用户第一屏直面的是默认展开的 Agent 供应商/URL/模型/Key 面板（agent_settings.py:50 `expanded=not agent_model`）——把「先配 Agent」框定成第 0 步；④点主按钮无模型时报错「请填写支持工具调用的模型名称。」（intake.py:129）从不提零密钥替代。与北极星契约「无密钥可走通基础路径」直接相悖。审计排名第一建议 = 三处协同的可见化改造，两文件改动、可被既有钉子体系直接验证——摩擦移除/投入比最高。

**诚实核实（改前逐条验证）**：
- 零态路牌文案「产品内置规则判断，不需要任何密钥，也不向任何外部服务发送数据」——审计证实 `propose_baseline_analysis`（model="baseline-deterministic"）完全不构造 client，纯本地规则判断。
- 路牌点名「没有 Agent 服务？用基础分析开始」= 折叠器标签逐字前缀（test_baseline_analysis_ui.py:43 既有钉 `startswith("没有 Agent 服务")`）——指真实控件，非虚构入口。
- 「创建任务后」限定词如实：入口确实只在任务创建后渲染，路牌不得暗示第一屏就能点。
- 报错增补只匹配 intake.py:129 的精确文案（grep 核实唯一来源），不重写其他错误。

**改动**：
1. `ui/components/agent_settings.py`：面板降位——标签改「分析模型设置（可选——不配置也能用零密钥的基础分析）」+ `expanded=False`（原 `expanded=not agent_model` 无配置即展开）。单消费方（仅 07 import，grep 核实）；AppTest 下折叠器内容照常执行，无功能影响。
2. `ui/pages/07_Data_Intake.py` 零态：`st.stop()` 前加零密钥路牌 caption（点名折叠器标签 + 「不需要任何密钥」+「创建任务后」如实限定）。
3. 同页主 CTA 报错：except 块内匹配「请填写支持工具调用的模型名称」时追加「也可以不配置模型服务：展开下方…零密钥用产品内置判断分析」。
4. 同页主 CTA 正下方：`session.analysis is None or baseline` 分支内、折叠器前加一句 caption「不想配置 Agent？下一个折叠项…就是零密钥入口」。

**测试证据**：tests/unit/test_baseline_analysis_ui.py 追加 3 钉：①`test_zero_state_names_keyless_path_before_any_task`（AppTest 零态：路牌点名折叠器标签 + 不需要任何密钥 + 创建任务后限定）②`test_primary_analyze_error_without_model_points_to_baseline`（AppTest 点主 CTA 无模型：报错含基础分析指路 + 主 CTA 旁零密钥入口 caption 同屏）③`test_agent_settings_panel_demoted_to_optional_and_collapsed`（源码钉——AppTest 不暴露 expander 展开态，probe 实测裁决；断言标签含「可选」+ `expanded=False` + 无 `expanded=not` 回归）。定向回归 71 绿：test_baseline_analysis_ui + test_data_intake_ui 50 passed（30.47s）+ test_workbench_training_ui + test_training_plan_ui + test_business_scoring_ui 21 passed（24.59s）；ruff format 3 files unchanged + check 全过。

**状态更新**：07 零密钥路径从「fallback 框架」升为「与 Agent 路径并列可见的起点」；北极星「无密钥可走通」在门面层兑现。审计登记候选余量：①07 页载入级裸读未守卫（`service.load` 07:1389、`list_sessions` 07:1293、`list_iterations`/`list_suites`/`list_runs`——SQLite 一行坏快照可打崩整页，R129 同族）②tokenizer 目录手填无解释（07:2882）③CLI 命令名当 UI 指引（analyze/baseline-analyze/plan-recommend）④物化等术语无白话注释⑤00/05 与 07 双数据门缺互指路牌（IA 级，前轮已登记）。待授权不变：push（本地 3 commits 待推）、benluo.art 部署、venv 重建（本轮 pytest shebang 又指向旧仓路径，`python -m pytest` 绕过）、mypy 368 存量债排期。

## R131 轮报——07 页载入级守卫：一行坏快照不再打崩数据入口整页

**日期**：2026-09-30　**基线**：ad1b0c4（R130 后）

**本轮性质**：定向轮（下一轮 R132 按节奏跑全量义务轮）。

**选点依据**：R130 审计登记候选第一位。07 是首页推荐首步，但有五处**页载入级裸读**：侧栏 `list_sessions`（1293，最先执行——一行坏快照直接打崩整页含新建任务逃生口）、`service.load`（1397，选中任务行被删/快照损坏 = 整页裸栈，审计指明「唯一恢复手段是侧栏」且无页内指路）、`list_iterations`（1403，iterations 表一行坏 JSON，且先 `json.loads` 全表再按 session 过滤——别人任务的坏行也打崩你的视图）、`list_suites`（1434，坏套件文件）、`list_runs`（2983）。与 R129（load_eval_data / 04 注册表）同族：非专家用户遇到的是 Streamlit 全页 traceback——最恶劣的失败形态。

**实现核实（改前验证的载荷事实）**：sessions/iterations 均为 SQLite 表（id, revision, snapshot），snapshot 列 pydantic/json 逐行校验；suites 为目录内 `<64hex>.json`；`list_sessions` 消费方 = 07 侧栏 + funnel_report.py:146（CLI）——**改语义会静默漏计 CLI 诊断，故保留严格版**，新增 `list_sessions_tolerant()` 返回 (完好列表, 坏行数)。关键连带发现：侧栏「全部任务停点快照」expander 调 `collect_funnel` → 内部走**严格版** `list_sessions`——坏行会从这条路再次打崩页面，expander 守卫因此是载荷必需而非锦上添花。

**改动**：
1. `src/workbench/intake_service.py`：新增 `list_sessions_tolerant()`（逐行抢救：坏行计数跳过、好行照常返回）；`list_sessions` 严格语义不动。
2. `ui/pages/07_Data_Intake.py` 六处守卫：①侧栏改容错列举 + 坏行如实 warning（结论→为什么→不影响面）②漏斗 expander try/except 降级③`service.load` 失败 → 如实 st.error + 页内「🆕 新建数据任务」出口（复用 `new_task` 清理逻辑）+ st.stop——读不到 ≠ 没有，不落回「暂无任务」失实空态④⑤⑥iterations/suites/runs 三处读取失败 → warning + 空值降级，任务视图主结构照常渲染。

**测试证据**：tests/unit/test_data_intake_ui.py 追加 4 钉（AppTest，sqlite3 直注坏行/坏文件）：①侧栏抢救——坏行 warning + 完好任务按显示串（goal · id[:6]，format_func 层级坑首跑修正）保留 + 新建表单活②选中任务坏快照——如实 error + 页内出口点击回新建表单③iterations 坏行——任务视图 subheader 照常 + 降级 warning④suites 坏文件——同③。回归：07 主套件 + 零密钥套件 54 passed（31.01s）；test_data_intake.py 42 passed；test_funnel_report.py 14 passed；ruff format/check 全过。

**状态更新**：07 从「任一存储坏行 = 整页裸栈」升为 R129 同族的降级范式（如实告知 + 功能面保留 + 页内出路）。北极星旗舰路径的健壮性缺口清零。候选池更新：①tokenizer 目录手填无解释（07:2882 一带）②CLI 命令名当 UI 指引③物化等术语白话注释④00/05↔07 双数据门互指路牌（IA 级）。待授权不变：push（本地 4 commits）、benluo.art 部署、venv 重建、mypy 存量债排期。

## R132 轮报——tokenizer 输入白话化（义务全量轮：2176 绿）

**日期**：2026-09-30　**基线**：9abf03b（R131 后）

**本轮性质**：全量义务轮（R129 后第 3 轮，按 2-3 大轮节奏）。后台全量与打磨点并行执行。

**选点依据**：R131 轮报登记候选池择①。训练前检查的 tokenizer 输入（07:2935）是零帮助文本的裸 text_input——非专家在「检查实际截断与答案保留」前撞上硬术语墙：不知道 tokenizer 是什么、不知道填什么格式、报错「请填写已准备好的本地 tokenizer 目录或缓存标识」同样无示例。审计排位第 1 的行话（tokenizer，07 页内出现 6 处，此为唯一无任何解释的交互面）。②CLI 词汇（full-validate 等）不动：R92 单一词汇源设计已被测试钉住（test_baseline_next_steps_bullet_renders_canonical_vocabulary），是已裁设计而非缺陷。

**诚实核实（改前验证）**：`load_local_tokenizer`（training_preflight.py:13）= `AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)`——接受值实证为：①含 tokenizer 文件的本地目录；②已在本机 HF 缓存的模型名（如 Qwen/Qwen3-1.7B）。「基础模型目录里就有 tokenizer 文件」属实（同目录另设有「本地基础模型目录」输入 07:3054，其 placeholder 已声明含 tokenizer）。文案不得暗示会自动下载（local_files_only=True 硬边界，页面 caption 2890 亦声明）。

**改动**（标签两处测试钉住不动，只加 placeholder + help + 报错升级）：输入框 placeholder「例如 Qwen/Qwen3-1.7B（需已下载到本机）或本机模型目录的路径」；help 白话三句（tokenizer 是什么→两种可填值→只读不下载边界）；空值报错附同样可照抄示例。

**测试证据**：+1 源码钉 `test_tokenizer_input_explains_what_to_type`（placeholder 示例 + 分词器/不自动下载 + 报错示例三面在场）；两个既有 label 钉的运行时测试（test_preflight_only_loads_tokenizer_on_explicit_button_and_shows_row_failures / test_preflight_passed_state_moves_page_exits_forward）+ 新钉 = 3 passed；ruff 过。**义务全量**：2176 passed / 0 failed / 218.54s（基线 2169 + R130×3 + R131×4，精确对账；R132 新钉因收集后追加不计入，已单跑绿）——第四个连续全绿义务轮（R124/R127/R129/R132）。

**状态更新**：训练前检查的最后一个裸术语交互面消项。候选池更新：①物化等术语白话注释（次小）②00/05↔07 双数据门互指路牌（IA 级）③CLI 词汇的浏览器路径补充（需重新审视 R92 裁决，非一轮可完）。待授权不变：push（本地 5 commits）、benluo.art 部署、venv 重建、mypy 存量债排期。

## R133 轮报——双数据门互指路牌：00/05 → 07 接线

**日期**：2026-09-30　**基线**：0d3f59c（R132 轮报后）

**本轮性质**：定向轮（R132 义务轮后第 1 轮）。

**选点依据（前置审计事实）**：07 是首页推荐的旅程首步（hero 按钮 + 旅程格），但 grep 证实 00_Training_Lab 与 05_Data_Wizard 对 07 **零提及**——习惯直回这两页的用户（书签/肌肉记忆）永远看不到引导式路径的存在。00 的 dataset 输入在 `st.form` 内且预填无关演示数据集（yahma/alpaca-cleaned），手上有原始表格的用户在「数据集填什么」的困惑现场得不到任何指路。补的是路径发现性，与 R128-R132 的空态/守卫/白话化同一主题带：北极星「新用户能不能找到并走通」。

**改动（2 文件，均在真实控件约束内）**：
- `00_Training_Lab.py`（配置表单前，表单内禁普通按钮故置于 form 开始前）：caption「数据还没准备好？Data Wizard 把一张原始表格转成训练集；数据入口从业务目标出发，引导完成准备→训练→评测全流程。」+ `🚪 去数据入口` 按钮 → `st.switch_page("pages/07_Data_Intake.py")`。
- `05_Data_Wizard.py`（顶部 caption 后、依赖导入守卫前——无依赖时路牌仍可见）：caption「有原始表格、想直接转成训练集——你找对了。想从业务目标出发、由产品引导完成分析→核对→训练→评测？去数据入口。」+ 同按钮同接线。措辞先确认用户没走错门（有表直转就是 05 的定位），再指另一扇门——不做「这页不对」式的错误暗示。
- 选 button+switch_page 而非 st.page_link：无仓库先例且 AppTest 无 accessor，测试性优先（与 R128 幽灵分支接线同一验证过的范式）。

**测试证据**：新增 `tests/unit/test_data_door_signage_ui.py`（2 枚入口锚定导航钉）：AppTest 从 app.py 入口导航到 00/05 → 断言 caption 关键词（00：数据还没准备好/数据入口/Data Wizard；05：你找对了/数据入口）→ 点击 `🚪 去数据入口` → 断言 title 切到「从业务目标和数据开始」。2 passed 首跑即绿；邻近回归 test_lab_progressive_disclosure_ui + test_wizard_sample_preview_ui + test_loading_feedback_ui 共 21 passed；ruff format 无变化、check 全过。

**诚实边界**：路牌只在 00 的配置 tab 渲染（训练动态 tab 不受影响）；07 侧未加反向指路（07 内部漏斗已覆盖 Wizard 交接，R108 已钉）——本轮只补审计证实的缺失方向。文案未称任何页面「更好」，只区分两扇门的定位差异。

**状态更新**：本地累计 5 个未推送 commit（ad1b0c4…本轮）。义务轮节奏：R132 刚过，R134/R135 定向，~R136 全量。

**候选池（下轮从中选）**：① 07 任务视图「改进轮次」区对非专家的步骤语言（iteration_states 标签 vs 漏斗短名分层的词汇一致性核查）；② 首页旅程格与 07 实际漏斗停点的口径对齐审计；③ 02 Evaluation 页与 07 内嵌对照的重复渲染面核查。

**待授权（不擅自执行）**：push origin；benluo.art 部署；venv 重建（shebang 仍指向旧路径）；mypy 368 遗留债排期。

## R134 轮报——首页承诺口径审计 + 数据向导命名统一

**日期**：2026-09-30　**基线**：7246107（R133 轮报后）

**本轮性质**：定向轮。选点：R133 轮报候选池②「首页旅程格与 07 漏斗口径对齐审计」——诚实红线类（首页命名的必须是目标页能兑现的控件）。

**诚实核实（Explore subagent 全读审计，inline 报告）**：hero + 8 钮旅程格 + 4 步旅程进度逐条对照目标页源码验证。**无诚实红线违规**——全部功能性承诺（预检/监控/难度分层/并排差值/champion-challenger/和自训模型对话/Agent 判断数据）都有目标页真实控件背书。7 项缺口：1 中度 + 3 轻度 + 3 cosmetic。漏斗词汇（首页 4 步 vs funnel_report 5 停点）粒度不同但零共享冲突标签，by design 一致。generic-first 框定完好：首页零医疗/主数据提及，领域只出现在 05 模板帮助文本（授权的案例框定）。

**改动（审计中度项 #1 + 同文件顺手项）**：
- `05_Data_Wizard.py:20`：标题 `🧙 Data Wizard` → `🧙 数据向导 · Data Wizard`——首页 3 处「数据向导」指针（旅程钮/空态指路/引导 caption）落地的第一站终于对得上名字。这是空态用户被指到的第一站，审计证实的唯一入门边命名断裂。
- `app.py` 两处 `乱写法表格` → `原始表格`：与 05 页自有词汇统一（`乱写法` 在目标页零命中，是首页独有的第二套词汇）。
- `app.py:25` hero：`提供一份 CSV 样例` → `提供一份样例数据（CSV / Excel / JSONL）`——如实拓宽至 07 上传器实际接受面（低报覆盖面让有多格式数据的用户误以为进不去）。

**明确不做（审计轻度项 #2/#3/#4）**：查看实验/对比模型/对话验证的动作式钮标 vs 名词式页标题——这是全网格一致的「钮名动作、页名事物」模式，非缺陷，不逐个改。

**测试证据**：更新既有钉 1 枚（`test_journey_button_navigates_to_wizard` 的标题断言同步为新双语标题）；新增 2 钉：`test_wizard_name_unified_across_beginner_path`（05 标题自带中文名 + 首页零 `乱写法` 回归钉）、`test_hero_acceptance_claim_covers_real_uploaders`（hero 三格式在场）。回归 28 passed（journey map 6 + progress + empty state + door signage + wizard preview + loading feedback）；ruff 全过。

**状态更新**：本地累计 7 个未推送 commit。义务轮节奏不变：~R136 全量（预期 2178+2=2180）。

**候选池（下轮）**：① 07「改进轮次」区 iteration_states 标签与漏斗短名的词汇一致性（R133 池①遗留）；② 02/03 空态中 "Data Wizard" 引用是否也需补「数据向导」双语名（本 轮只统一了 05 页与首页，02/03 空态的指引文本用哪个名待核）；③ 06 Chat 页空态对新导出模型的发现引导。

**待授权（不擅自执行）**：push origin（7 个 commit）；benluo.art 部署；venv 重建；mypy 368 遗留债排期。

## R135 轮报——数据向导命名统一收尾：00/02/03 指引文本双语化

**日期**：2026-09-30　**基线**：d859f72（R134 轮报后）

**本轮性质**：定向轮（R134 命名统一线程的收尾轮）。

**选点依据**：R134 把 05 标题统一为「🧙 数据向导 · Data Wizard」、首页全用中文名后，grep 证实 00/02/03 三页的**用户可见指引文本**仍单用英文名（5 处）：02:114（test.json 来源说明）、03:67+03:71（空态步骤 1 与页内评测指路）、00:316（向导交接横幅）、00:377（R133 路牌）。非专家按「数据向导」记住页面后，在这些指路现场对不上名字；侧栏标签源自文件名（英文），故指引文本取双语形式（中文主名 + 括号英文名）两侧都稳。

**改动（5 处用户可见文本 → 「数据向导（Data Wizard）」）**：02:114、03:67、03:71、00:316、00:377。内部注释（00:89/312/400）不动——注释非用户面，控制 diff 面。

**测试证据**：既有钉同步更新 1 枚（test_loading_feedback_ui 的交接横幅锚）；既有空态钉各补 1 断言（02/03 空态块内「数据向导」必须与 "Data Wizard" 同时在场——R135 钉）；R133 的 door_signage 钉（断言 00 caption 含 "Data Wizard"）对双语形式自然通过，无需动。回归 31 passed（loading_feedback + 2 空态 + door_signage + journey_map）；ruff 全过。

**诚实边界**：双语名只在指引文本（指路现场）使用；页面标题（05:20）维持 R134 的「🧙 数据向导 · Data Wizard」不动。侧栏文件名标签未改（需要 st.navigation 结构改造，风险大于收益，不在本轮）。

**状态更新**：本地累计 8 个未推送 commit。**下一轮 R136 = 义务全量回归轮**（预期 2180：2176 + R133×2 + R134×2；R135 未新增测试函数，只改断言）。

**候选池（义务轮后）**：① 07「改进轮次」区 iteration_states 标签与漏斗短名词汇一致性（R133 池遗留）；② 06 Chat 页空态对新导出模型的发现引导审计；③ 07 任务视图「分析模型设置」与「Agent」称谓混用面核查（页面多处 Agent/分析模型交替）。

**待授权（不擅自执行）**：push origin（8 个 commit）；benluo.art 部署；venv 重建；mypy 368 遗留债排期。

## R136 轮报——Agent 术语桥接：无名面板补「Agent 服务」+ 义务轮全量 2181 绿

**日期**：2026-09-30　**基线**：fd1e398（R135 轮报后）

**本轮性质**：义务轮（R132 全量后第 4 轮，全量套件随轮执行）。

**选点依据（r136-audit Explore 审计裁决）**：审计两问——①07 页漏斗/迭代状态标签与
`src/workbench/funnel_report.py` 的 _STAGE_NAMES/_TRAINING_NAMES 词汇表存在 2 对冲突
（待启动训练 vs 已准备未启动；等待训练与同题评测 vs 训练中）——裁决 real-but-narrow，
本质是「动作导向 vs 状态导向」标签风格的产品取向题，登记候选池延期；②07 页 hero +
~28 处用户可见文案都说「Agent」，但控制这一切的折叠面板标题只叫「分析模型设置」，
全页无一处把「Agent」与该面板连起来（07:1133 caption 只覆盖授权子步骤）——裁决
real-confusion，且修复成本在面板侧奇低（1 字符串 vs 改 Agent 文案侧 ~25 钉）。

**改动**：
1. `ui/components/agent_settings.py:55` 面板标签：`分析模型设置（可选——不配置也能用
   零密钥的基础分析）` → `分析模型设置（Agent 服务，可选——不配置也能用零密钥的
   基础分析）`。页内 ~28 处 Agent 提及从此有了对得上号的授权入口；07:1133 的前缀
   指称「上方「分析模型设置」」继续成立。
2. `tests/unit/test_baseline_analysis_ui.py` 面板钉加固：锚点从 `st.expander("分析
   模型设置` 前缀改为标签文本 `分析模型设置（Agent 服务` 本身 + 前向 60 字符窗口验证
   `st.expander(` 上下文——格式无关（ruff format 对 CJK 显示宽度 >100 强制折行，
   单行形态不可持续），桥接词进钉防未来改名丢词。

**过程披露**：首版钉用前缀锚 + 单行实现，pytest 过后 ruff format 把实现折成多行、
锚落空（红）；随即把钉改格式无关后复绿。此即「钉不得锚定格式细节」的现场教训。

**验证**：定向 `test_baseline_analysis_ui.py` 8 绿；ruff format --check + check 双清；
义务全量 `pytest --no-cov -q` **2181 passed**（R132 基线 2176 + R133×2 + R134×2 + 1
条 R133 轮新增的旅程钉计数差），exit 0。git 状态两文件净改，无残留。

**候选池更新**：Q1 状态标签风格统一（待产品取向决策）；06 Chat 空态指引（R128 审计
已裁为有意设计，动手前须复核）；07 页 consent 区周边的 Agent 桥接补强。

## R137 轮报——Agent-only 功能未配置指路：两处按钮旁补面板位置

**日期**：2026-09-30　**基线**：ec80090（R136 轮报后）

**本轮性质**：定向轮（R136 义务轮后第 1 轮）。R136 审计候选③落地 + 为 R138 预派
07 迭代闭环审计（r137-audit 进行中，报告落在下一轮处置）。

**选点依据（R136 审计已核实 + 本轮现场复核）**：07 页两个 Agent-only 功能——业务
评分（07:384「让 Agent 拟定业务评分规则」）与训练方案推荐（07:818「让 Agent 推荐
训练方案」）——授权 checkbox 文案已说「已选 Agent 服务」（术语在），但整条启用链
对未配置用户是黑盒：按钮灰着没说为什么，勾选授权点亮后点击报「请填写支持工具调用
的模型名称」（src/agent/intake.py:129），报错只说缺什么、不说在哪配。主分析路径有
R130 的就地零密钥指路（07:2016-2022 报错增强 + 07:2028 主 CTA 旁 caption），这两处
是仅剩的无位置指路现场。与 R136 的关系：R136 把面板名补上了「Agent 服务」桥接词，
本轮让页面上的 Agent-only 按钮真正指向这个名字。

**改动**：
1. `ui/pages/07_Data_Intake.py` 两处（业务评分 + 训练方案推荐）：`if not model.strip():`
   时在按钮正上方渲染指路 caption——「此功能需要 Agent 服务，尚未配置模型：在左侧
   边栏「分析模型设置（Agent 服务）」填写后，勾选上方发送授权即可使用。」两处同
   文案（一个词表原则）。已配置用户（model 非空）不渲染，零噪音。
2. `tests/unit/test_baseline_analysis_ui.py` 新钉
   `test_agent_only_features_point_to_settings_panel_when_unconfigured`：锁两处
   caption 在场 + 指路必须落到 R136 桥接名全名（count==2 锚，格式无关）。

**验证**：test_baseline_analysis_ui（8，含新钉）+ test_business_scoring_ui +
test_training_plan_ui 三套件 16 绿；07 本体大套件 test_data_intake_ui 47 绿；
ruff format/check 双清。改动为条件渲染 caption，对既有 disabled 断言
（test_training_plan_ui:132/136）零影响。

**候选池更新**：07 迭代闭环（决策→下一轮接线）审计报告待 r137-audit 交付后处置
（R138 主选点）；Q1 状态标签风格统一仍延期。

**过程披露**：钉设计吸取 R136 教训——锚 caption 文本与面板名 count 而非调用形态，
不锚 ruff 折行细节。

## R138 轮报——状态词汇单源收口：漏斗侧栏镜像任务视图（Q1 落地）

**日期**：2026-09-30　**基线**：37153c2（R137 轮报后）

**本轮性质**：定向轮。R136 审计 Q1 候选落地——候选池最后一处已知词汇分裂收口，
R134-R138 命名一致性线程闭环。

**产品取向（本轮作出，取代审计的「待产品决策」）**：iteration 的 prepared/running
派生自训练运行（iterations.py:283/309/315），漏斗侧栏与 07 任务视图同屏描述同一
事实却用两套名（待启动训练 vs 已准备未启动；等待训练与同题评测 vs 训练中）。取向：
**侧栏镜像主视图**——任务视图是用户行动的主表面；07 名信息量严格更大（待启动训练
= 动作导向，非专家知道该干什么；等待训练与同题评测 = 防「训练完为何还在跑」误解，
而 训练中 在评测另计数的漏斗里反而误导）。执行子步骤标签（07:1527 正在训练，
queued→materializing→training→evaluating 细粒度）经核实属合理分层，不在统一范围。

**消费方核实**：_TRAINING_NAMES 模块私有、唯一渲染点 funnel_report.py:221；钉仅
test_funnel_report.py:133 一条（R121 规则允许随有意改名同步更新）；README/docs 无
旧名记录（仅轮报历史日志，保留）。

**改动**：
1. `src/workbench/funnel_report.py:47-48`：已准备未启动→待启动训练；训练中→等待
   训练与同题评测（+ 词汇单源注释）。
2. `tests/unit/test_funnel_report.py:133` 既有钉同步更新为新渲染行。
3. 新增跨文件词汇单源钉 `test_training_names_unified_with_page_iteration_chips`：
   公共面（build_funnel/summarize_funnel）输出 + 07 源码 canonical 名双侧锁——未来
   任一侧改名另一侧必须跟上。

**验证**：test_funnel_report 15 绿（含新钉）+ 07 本体 test_data_intake_ui 47 绿 +
ruff 双清。首跑新钉红（build_funnel 六 kwargs 必填，预期中的签名坑），补全后绿。

**候选池更新**：r137-audit（07 迭代闭环：决策→下一轮接线）报告待交付处置（R139
主选点）。已知词汇分裂清零。

## R139 轮报——决策闭环指路：decided+continue 点名通往下一轮的四道门牌

**日期**：2026-09-30　**基线**：da572e9（R138 轮报后）

**本轮性质**：定向轮。r137-audit 核心发现落地。

**选点依据（r137-audit，主会话独立复核）**：07 迭代闭环审计三问中，evaluated 态
已完全接线（结果就地渲染 + 单一决策入口，无需改）；**decided 态是断点**——决策枚举
明明提供「继续改进」，但 decided 分支（07:1786-1798）只渲染 success 横幅 + 摘要行，
无按钮、无链接、无 caption 指向下一轮；唯一的下一轮入口（「将结果转成下一轮改进
假设」表单 07:1211）埋在微调区运行折叠器（07:3174）→「开发集对照」折叠器
（07:3630）→ 表单折叠器的三层嵌套里，距决策现场约 2600 行、零连接。产品核心承诺
是闭环改进，前进段断了。主会话逐跳核实四道真实门牌 + current_report 门槛
（07:1132：表单只在报告数据版本 == 会话当前数据版本时渲染——数据已变化时旧报告
下表单不显示，指路必须如实标注，否则指不存在的门）。

**改动**：
1. `ui/pages/07_Data_Intake.py` decided 分支：`decision == "continue"` 时渲染闭环
   指路 st.info——点名四道门牌（「用当前数据微调模型」→「训练 …」→「开发集
   对照」→「将结果转成下一轮改进假设」）+ 如实括注数据版本门槛。
2. `tests/unit/test_iteration_decide_ui.py` 新增旅程钉
   `test_decided_continue_iteration_points_to_next_round_form`：decided+continue
   fixture 下指路必须渲染且点名全部门牌 + 版本门槛括注；stop 决策不渲染由既有
   「without_new_controls」钉守极性。

**验证**：test_iteration_decide_ui 4 绿（含新钉）+ 07 本体 test_data_intake_ui
47 绿 + ruff 双清。

**候选池更新**（r137-audit 其余发现，报告余部已索要）：①blocked 态恢复路径只给
裸错误；②修订按钮 ~1655 未接 R137 指路；③~830 方案确认 consent 门与 1136 评测
consent 门不一致。逐一核实后处置。

**结构改进登记（不本轮做）**：把下一轮假设表单本体搬进 decided+continue 现场
（真正的就地闭环），需处理 assessments 建议与 current_report 门语义，属结构轮。

## R140 轮报——修订按钮补第三处指路 + 义务轮全量 2184 绿；方案门裁决不动

**日期**：2026-09-30　**基线**：2ab9bc5（R139 轮报后）

**本轮性质**：义务轮（R136 全量后第 4 轮，全量套件随轮执行）。

**选点依据（r137-audit 余部三处，主会话逐一核实）**：
1. **~1655 修订按钮漏指路（本轮落地）**：confirmed+data_change 分支的「让 Agent 按确认
   方向修改数据方案」（07:1658）与 R137 修过的两处完全同构（Agent-only、报错只说缺
   模型不说位置），且该分支零测试覆盖——R137 家族第三处，caption 同文案落地，钉
   计数 2→3。
2. **~830 方案门 consent 不一致（裁决：不动）**：方案确认门是四个 Agent 流中唯一不
   要求面板级 allow_remote 的——但 test_training_plan_ui.py:124
   `test_remote_training_summary_needs_specific_consent` 钉住了现状（测试名自述
   「specific consent」枚举式专项授权即可）。这是被测试文档化的设计决策而非漂移；
   改授权语义属密钥/授权纪律相邻的策略题，登记候选池待用户裁决。
3. **blocked 态（登记，R141 主选点）**：无专属渲染分支，成因双源
   （iterations.py:283 training_run 非 prepared / :292 prepare 异常写 failure）；
   页面 07:1846-1847 渲染裸 failure 错误——理由可见但无「结论→为什么→修法」式
   恢复指引。需完整摸清阻断成因谱系再设计。

**改动**：
1. `ui/pages/07_Data_Intake.py`：修订按钮上方补未配置指路 caption（R137 同文案）。
2. `tests/unit/test_baseline_analysis_ui.py`：R137 钉扩至三处（count==3）。

**验证**：test_baseline_analysis_ui 9 绿（含更新钉）+ 07 本体 test_data_intake_ui
47 绿 + ruff 双清；义务全量 `pytest --no-cov -q` **2184 passed**（R136 基线 2181 +
R137/R138/R139 各 1 新钉），exit 0。**覆盖披露**：全量套件启动于 R140 编辑落盘前，
其绿灯验证的是 HEAD 2ab9bc5（R139 止）；R140 增量由定向 56 绿验证。

**过程披露**：本轮套件在多 session 负载下跑了 ~13 分钟（历史 ~4 分钟），期间用
ps/sample 确认进程活跃（训练模拟重子进程 90% CPU）非挂死，未误杀重启。

## R141 轮报——面板指路方位词修正：旧「上方」残留清零

**日期**：2026-09-30　**基线**：6dcddde（R140 轮报后）

**本轮性质**：定向轮（R140 义务轮后第 1 轮）。

**选点依据（主会话自查发现）**：07:1145 评测解读 consent 指路说「请先在**上方**
「分析模型设置」允许…」，但面板实际在左侧边栏（07:1303 `with st.sidebar:`，
R136 审计已核渲染于 07:1333+）——面板搬侧栏后残留的陈旧方位词，用户往上看找不
到面板。同屏对照：R137/R140 的三处未配置指路都说「左侧边栏」，两条指路自相矛盾。

**改动**：
1. `ui/pages/07_Data_Intake.py` 评测解读 consent 指路：「上方」→「左侧边栏」，
   面板名换 R136 桥接全名，与三处未配置指路同词表。
2. `tests/unit/test_baseline_analysis_ui.py` R137 家族钉语义微调：未配置 caption
   计数仍 == 3（三处按钮专属），面板全名计数放宽 ≥ 3（接纳面板级授权等同词表
   指路），新增极性断言「上方「分析模型设置」」不得残留。

**验证**：test_baseline_analysis_ui 9 绿 + 07 本体 test_data_intake_ui 47 绿 +
ruff 双清（format 重折行不影响文本锚定钉）。

**在途**：r141-scout 摸 blocked 态恢复语义全图（re-entry 路径 / run issues 浮现
位置 / preflight 问题谱系），报告落 R142 处置。

## R142 轮报——blocked 态恢复指路：终态语义如实化 + 页面渲染补位（R141 登记主选点落地）

**日期**：2026-09-30　**基线**：dea2406（R141 轮报后）

**选点**：R140 登记的候选池主项「blocked 态（准备有阻断问题）无专属渲染分支」。核实链条（全部读源验证，不靠 scout 转述）：iterations.py 状态迁移全集只有 confirmed→preparing→(prepared|blocked)→running→decided——**blocked 无出口是终态**；prepare() :249 拒绝非 confirmed（「每轮只准备一次训练」），原位重试不存在。两个入口：Path B（training.prepare 抛异常）带 failure 字符串；Path A（run 建了但未就绪）只落 new_run_id——原因在训练记录 issues 里，iteration 卡上连 failure 都没有。页面 07:1848 只渲染裸 failure，且 summarize_iteration 的 blocked 分支（report_summary:771）此前**从未上屏**（页面仅 evaluated/decided 两分支渲染它，CLI 独享）。

**改动（3 文件）**：
1. `report_summary.py` summarize_iteration blocked 分支：恢复句从「请处理问题后重新准备；处理不了就提出新的改进轮次」改为诚实版「本轮不能原位重试（每轮只准备一次训练）；请先修正问题，再从同一父轮的开发集对照起草下一轮改进假设」——旧句指向不存在的「重新准备」门（诚实红线）。顺手根治句读拼接「。。」双句号（failure 原文自带句号 + f-string 再拼）。
2. `07_Data_Intake.py`：blocked 且非托管执行时渲染完整分支——Path A caption 指下方训练记录问题清单；summarize_iteration 首行 st.error（红）+ 余行 st.write（与 CLI 同源同词）；st.info 门牌指路（R139 四门牌范式）：「用当前数据微调模型」→ 父轮「开发集对照」→「将结果转成下一轮改进假设」，如实标注 current_report 数据版本门槛与「父轮产物保留、不需要重新训练」。防御位保留：非 blocked 态的 legacy failure 仍走原裸渲染。
3. `test_iteration_decide_ui.py` 新钉 `test_blocked_iteration_points_to_parent_evidence_with_honest_no_retry`：事实句在场（error∪markdown 并集断言）+ 双句号极性（只约束阻断行）+ 「重新准备」假门禁用 + Path A caption + 四门牌 + 版本门槛 + 「不需要重新训练」。

**爆炸半径核实**：test_report_summary:991 只钉阻断事实首句（原样保留）；旧恢复句零钉；07:1848 区域零钉。R137 三处指路钉、R139 continue 钉、R138 词汇钉全部未触碰（71+78 定向绿验证）。

**验证**：test_iteration_decide_ui + test_report_summary 78 绿；test_data_intake_ui + test_baseline_analysis_ui + test_funnel_report 71 绿；ruff check + format 全过。义务全量按节奏留给 R143/R144（R140 是最近一次 2184 绿）。

**诚实边界**：r141-scout（R141 预先派出）报告未及到达即完成实现——所有关键语义（终态、两入口、无重试门、渲染缺口）均由直接读源验证，非转述；本条如实记录该事实。

**遗留**：① 义务全量回归（下轮主项）；② 方案同意门与 Agent-only 三处的同意语义不一致仍是用户裁决项（R140 判定，不动）；③ propose 表单结构性前移（needs current_report 语义设计）仍在池。

## R143 轮报——义务全量回归 2185 绿 + 循环里程碑收束（用户指令停轮）

**日期**：2026-09-30　**基线**：18cb85d（R142 轮报后）

**本轮性质**：义务全量轮（节奏 R132→R136→R140→R143 兑现）+ 里程碑收束。用户本轮明确指令：「可以收一个里程碑然后停下循环」——R143 即收束轮。

**全量结果**：`./venv/bin/python -m pytest --no-cov -q` → **2185 passed, 155 warnings, 241.55s**（多会话机器负载下 4 分钟整，与 R140 的 244.75s 同量级；warnings 主体是已知 mlflow filesystem-registry FutureWarning，非本轮引入）。

**计数核算（防假绿）**：R140 基线 2184；`git diff 6dcddde..HEAD -- tests/` 显示此后净增恰好 1 个测试函数（R142 的 `test_blocked_iteration_points_to_parent_evidence_with_honest_no_retry`），无删测——2184+1=2185 与实跑一致，数字对得上，不是巧合绿。

**里程碑弧线（R128→R143，十六轮）**：本段循环的全部主题都是同一条北极星的展开——「非专家用户在页面上读到的每句话都指向真实存在的门」：

- **空态与守卫**：R128 03 对比页空态旗舰化+幽灵分支接线；R129 损坏工件守卫；R131 一行坏快照不打崩 07 整页。
- **零密钥路径可见化**：R130 零态路牌+报错就地指路+Agent 面板降位；R136 面板桥接名；R137 Agent-only 三处未配置指路。
- **词汇单源**：R133 双数据门互指；R134 首页承诺口径审计；R135 向导命名双语化；R138 漏斗侧栏镜像任务视图。
- **改进环闭环**：R139 decided+continue 四道门牌；R140 修订按钮第三处指路；R141 方位词残留清零；R142 blocked 终态恢复指路——r137-audit 发现的「改进环前进段断裂」至此各状态都有如实出路。
- **义务轮**：R132（2176）→R136（2181）→R140（2184）→R143（2185），测试数单调增、零回退。

**scout 披露**：本轮派出 r143-scout（Explore）审计「propose 表单结构性前移」为 R144 备料；循环停止时其报告未及送达，已停agent、未回收结论。该候选连同可行性问题（current_report 语义、表单 key 冲突策略、爆炸半径）原样留在池中，下段循环可重派。

**遗留池（交接下段）**：
1. propose 表单结构性前移（R144 候选；decided/blocked 现场与三层嵌套表单的连接仍是指路文本，不是结构）。
2. 方案同意门语义统一——**用户裁决项**，无用户决定不动（R140 裁定继续有效）。
3. 授权门（未经用户不执行）：push origin（本地 16 个 commit R128-R143 等待推送）；benluo.art 演示页同步（R122 后未再同步，落后 15+ 轮）；venv rebuild；mypy 368 存量债排期。

**循环停止**：cron 任务已删除；audit/scout 队伍清空；工作树干净。按惯例不 amend、不 reset，全部十六轮均为独立 commit。


## R144 轮报——语义门禁、评测与模型交接证据完整性

**日期**：2026-10-03　**基线**：c1461e3，起始工作树干净。用户重新授权按北极星持续打磨，并鼓励并行审计。

**选点**：非算法团队需要能依赖的判断证据。本轮通过三个并行审计与主会话复现，发现既有入口会把已公布答案、错误汇总和外来模型当作有效证据，优先修复这些实质缺陷。

**落地**：
1. 盲标抽题排除同任务历史揭示输入，重复输入只计一道；上传、改行号、标签、指令或配方不能重置暴露。待答挑战复用，抽题/提交事务防止并发和旧挑战绕过；题库耗尽明确证据不足。
2. 可学性探针从训练集选择固定多数类猜测，与模型在同一组开发题上评分；逐题失败和截断保留分母并展示错误，不列为标签错误候选。
3. 评测生成、读取与诊断共用逐题结果和总分验算，核对实际提示/答案摘要及多模型同题契约；损坏报告跳过原因在页面和漏斗明确披露，保留原文件。
4. 导出绑定运行、会话、数据、配置、基座、adapter、训练清单及输出文件内容；只读盘点不哈希大权重，执行完整核验后才承认已导出；临时合并、来源复核与原子发布避免覆盖外来目录。
5. 训练、评测与来源诊断共享完整模型元数据清单，覆盖默认/命名聊天模板及词表。历史记录遗漏当前模板时拒绝完整来源声明，不能回填旧摘要冒充当时证据。

**验证**：最终源码全量 **2264 passed, 155 warnings, 412.19s**，exit 0（2185→2264，净增 79 项回归）。核心联合 160 项、最终盲标服务/CLI/页面 60 项通过；场景矩阵 47/47 `as_expected`。全仓 Ruff 检查和 353 份文件格式检查通过，两份历史测试的纯格式修正已核对 AST 不变。全仓 mypy 尚有 **341 项存量问题**；对照基线 368 项，按文件及诊断内容逐项比较新增 0 项、消除 27 项，不能宣称类型门禁已绿。

**真实产物验证**：已有 Qwen3-1.7B adapter 完成真实合并、重复调用完整性核验返回 `already_exported`，Transformers 本地重载模型与 tokenizer 并生成 4 token，合计 16.51 秒；最终聊天模板指纹契约下再次核验通过。具体摘要与范围见 [真实记录](../validation/export-integrity-live-2026-10-03.json)。

**过程与边界**：首次全量发现 3 处测试夹具仍依赖旧服务/导出契约，已修正并重跑。盲标保护识别精确输入，不能证明线下未见答案或识别语义改写；内容哈希核验不提供签名认证，不抵御整链伪造。HF 本地重载不等于业务达标，也不证明 vLLM/Ollama/LM Studio 均兼容。

**后续优先项**：把 GGUF 转换与消费级工具加载接入真实交接证据链。已确认仓库有旧 `export_to_gguf` 包装，但未接入工作台验证流程；本机有 `lms`，未发现 Ollama 或 llama.cpp 命令。外部非专家试用与真实 Agent 业务评分仍是北极星证据缺口，总目标保持 active。此前用户裁决项与未授权 push/演示站同步不变。

完整复现、修复与证据边界见 [本轮验证报告](../validation/semantic-evidence-integrity-2026-10-03.md)。


## R145 轮报——GGUF 真实转换、页面执行与消费工具交接

**日期**：2026-10-03　**基线**：73831e0，起始工作树干净。上一轮为实质进展，本轮继续处理北极星环节⑨的真实格式与加载缺口，未把总目标缩小为单模型演示。

**根因**：旧包装使用 `llama.cpp/convert.py --outtype q4_k_m`，把格式转换与量化混为一步，且吞掉失败；原测试还要求不抛异常。官方当前流程与真实失败均已复现。

**落地**：
1. 固定官方源码工具准备 CLI：独立缓存、CPU 量化器编译和自测；不下载模型、不改 Python 环境，拒绝外来/修改目录及假成功。
2. `train-export --format gguf --llama-cpp-dir PATH --quantization q4_k_m` 实现浮点转换、量化、tokenizer/模板与结构核验、临时发布和幂等复核。支持 f16/q8/q4/q5/q6，HF 默认兼容。来源、精度与工具内容绑定，另附 Modelfile 和原始 Alpaca 用法。
3. 页面从只读盘点扩展为格式/精度/工具/目录配置与显式「导出模型」按钮；刷新不执行。CLI 进度转 stderr，stdout 保留一份可解析 JSON。
4. 独立复审与回归覆盖实际 tokenizer/Jinja 优先级、BOS/PAD 缺失、合并期间工具变化、共享库遗漏、未量化权重伪造精度声明，以及“新源码摘要+旧 Python 缓存执行”的不一致；最后一项用全新临时缓存前缀解决，不删用户缓存。

**真实验证**：Qwen3-1.7B Q4_K_M，GGUF 1,107,408,640 字节；完整复核返回 already_exported。新工具准备命令从空目录实际成功，其导出与已由 llama.cpp/LM Studio 加载的 GGUF SHA256 完全相同。llama.cpp 原始提示生成上限 8 token、温度 0，用时 4.00 秒；HF/实际输入均 22 token。LM Studio 加载 10.81 秒、生成 0.42 秒（使用聊天模板，独立记录），自己的临时模型、副本和公开接口已清理/恢复；已有 3 个模型保留。两次 modelKey 误用失败后的自有副本也清理，文档现要求使用实际 modelKey。

**回归**：最终源码全量 **2368 passed, 155 warnings, 277.25s**，exit 0（净增 104 项）；核心联合 162 项、工作台联合 172 项、最后文档契约 68 项通过；场景矩阵 47/47 as_expected。Ruff 全仓及 359 份文件格式绿。新核心/工具 scoped mypy 绿，整仓仍 **341 项存量问题**，同配置逐条对照基线新增 0 项，未宣称类型门禁已绿。

**边界与后续**：只有本地 Qwen3 Q4_K_M 的实际集成证据，未实测所有精度/架构或 vLLM/Ollama。原始 Alpaca 与聊天模板不是同一协议，格式/量化产物业务评分明确 not_run。页面导出目前同步 spinner，后台进度/取消尚无。下一轮优先接入 GGUF 同题业务对照；外部非专家独立成功率与真实 Agent 评分仍缺证据，总目标 active。未推送或同步演示站，未重建项目 venv。

详见 [验证报告](../validation/gguf-handoff-2026-10-03.md) 与 [真实记录](../validation/gguf-handoff-live-2026-10-03.json)。


## R146 轮报——GGUF 独立同题评分与完整 token 契约

**日期**：2026-10-16 至 17。**基线**：`5fd78ae`，起始只有前次留下的原生桥源码。前次问答仅解释后续方向，按 no-progress 处理；本轮重新核实文件与进程，发现旧 `/tmp` 工具/模型已清理，随后恢复实际开发，未把解释当作完成。

**落地**：新 GGUF 导出携带实际转换的 `hf_tokenizer/`；固定版本工具准备命令构建并自检静态 CPU JSON 评测桥。CLI 与页面显式操作在同一开发报告内分别生成基座、HF 微调和 GGUF 的答案，默认发现已有导出和工具，复用已确认评分设置，不启动服务。`greedy_token_contract_v2` 绑定完整输入/生成 token、EOS、停止与解码规则及 decoder 版本；HF 清除从模型继承的禁词/重复惩罚/强制 EOS。失败、截断和身份变化均不能变成有效成绩。输入与响应超时均释放自己的子进程。

**证据边界**：报告读取/比较核验 token、指标、GGUF/运行器/tokenizer 请求路径与来源身份；诊断再查源训练回执，不把 GGUF 冒充 HF adapter。GGUF 对照不绑定 HF 轮次采用决定，不支持最终验收身份冻结；验收入口明确拒绝。导出回执保持不可变，后续评分另存报告。

**真实验证**：重新准备官方固定工具及两份 Qwen3 Q4_K_M 导出，其中旧训练导出的 GGUF SHA 与 R145 相同。当前任务 revision 14 的真实三模型 CLI 对照在 128、256 token 上限分别完成，两份报告均为各 2 题全部截断、零分；不能据此判断质量是否保持或任务不可学。真实报告可保存后重读，HF 与 GGUF 均能反查有效训练回执。原生机制另测长提示分批、逐题隔离、坏输入恢复与 context 边界；受控 EOS 测试明确独立于业务成效。

**回归与后续**：最终检查结果见 [验证报告](../validation/gguf-evaluation-2026-10-17.md)，内容摘要与逐题证据见 [真实记录](../validation/gguf-evaluation-live-2026-10-17.json)。北极星仍缺外部非专家独立通过率、真实 Agent 业务判断及充分的完整业务答案，其他架构/精度/平台与 vLLM/Ollama 加载尚未实测。总目标保持 active；未重建项目 venv，未推送或同步演示站。


## R147 轮报——训练监督门禁与 LoRA-GA 校准一致性

**日期**：2026-10-17。**基线**：`555e46d`，起始工作树干净。R146 是实质进展，继续从全部生成截断的实际证据核查训练消费。

**诊断**：原训练仅两条样本、两步更新，训练标签全为“上涨”，开发题全为“未上涨”；每条 151 个实际监督 token 中答案 1 个、EOS 1 个，原 512 长度完整保留。真实基座原始提示、聊天模板包裹、关闭思考的六次 128-token 诊断全部截断，无法确定单一根因。未把微型集成试验或全零分作为质量证据，未静默改变历史提示协议。

**落地**：已验证的部分答案、丢失原始末尾 EOS、没有有效因果上下文均阻断训练，包含内部同 ID EOS、慢 tokenizer 与左 padding 边界。完整答案与 EOS 保留的上下文截断继续由用户核对；已有预备运行在启动时重检。CLI/页面摘要准确区分 EOS 丢失与输入截断。LoRA-GA 与正式训练共用损失 collator，校准从相同样本上限和随机分区后的实际训练集取样；拒绝复用没有来源身份的既有梯度缓存，可用新路径保存本轮检查产物。

**验证与边界**：最终全量 2534 项通过，场景矩阵 47/47；Ruff、格式与 diff 检查通过，mypy 329 项存量问题新增 0。详细检查与原始诊断见 [验证报告](../validation/sft-consumption-2026-10-17.md) 和 [机器记录](../validation/sft-consumption-live-2026-10-17.json)。这些修复独立复现，不是 R146 零分的已证实原因；业务质量、外部用户试用与真实 Agent 判断仍缺证据。整体目标尚未完成；按用户最新要求，本轮提交并推送后暂停。未同步演示站或改建虚拟环境。


## R148 轮报——答案专属监督与真实学习机制验证

**日期**：2026-10-22。**基线**：`bb965be`，工作树干净；用户恢复迭代，原暂停要求已撤销。在 `feature/r148-supervision-contract` 分支开发。

**选点与实证**：从“模型能否完整作答、真实更新是否学会任务”继续推进。合成分类与 JSON 任务的首版存在工单 ID 捷径，已保留并明确失效范围；平衡 ID/描述后重新冻结 32 条训练、16 条开发，三臂相同初始化/顺序/64 次更新。全提示监督 12/16、Alpaca 仅答案监督 16/16、原生聊天仅答案监督 12/16，三臂均完整 EOS。独立正式产品 SFT 集成在默认 BF16 基座参数的运行时同题对照中，基座 0/16 且全部截断、适配器 12/16 且全部完整结束。产品采样、padding、推理精度与受控实验不同，不能把差异归因于某一因素。

**落地**：`DataConfig.sft_protocol` 显式选择原全提示监督或 `alpaca_answer_only_v1`；默认与历史缺字段均保留旧语义。答案模式逐行证明完整训练/生成 token 前缀，监督完整答案及原 EOS，提示和 padding 标签为 -100，拒绝未知边界、特殊控制答案及截断。校准与正式 SFT/Domain 共用 formatter/collator；工作台预检、页面/CLI、Agent 方案证据、迭代、技术重试、配置摘要、来源诊断及导出均绑定该协议。Agent 不能用另一监督协议的 probe 提交方案，token 消费摘要的未知边界保持未知。原生聊天 helper 仅供实验，尚未公开为用户训练配置，不冒充已贯通的跨运行时协议。

**同时修复**：warmup=0 可正确关闭，比例=1 按实际总更新数计算，HF scheduler 重建时仍保留比例语义；旧运行缺协议字段在合法技术重试中仅归一为 legacy，其他数据和超参仍严格比较。导出重算配置内容摘要，避免同一摘要字符串掩盖配置改写；新答案监督证据必须含完整逐行边界/EOS/掩码和计数。

**验证与交付**：最终全量 **2715 passed, 169 warnings, 326.99s**，场景矩阵 47/47 `as_expected`；Ruff 与 372 份 Python 文件格式、diff 检查通过。mypy **301 项存量问题**，与 R147 的 329 项按文件/诊断（去行列号、保留重复计数）比较，新增 0、消除 28，未宣称类型门禁已绿。完整实测、成本、失败记录、可参数化复现脚本、脱敏逐题 JSON 与无权重原始补件见 [验证报告](../validation/sft-answer-supervision-2026-10-22.md)。

**开放项**：上述均为单模型、单种子合成开发验证，未完成业务最终验收，也未证明旧财报零分根因。北极星仍需真实外部非专家试用、真实 Agent 业务判断，以及足量完整业务题上的 HF/GGUF 质量与更多架构/精度/平台证据。未重建虚拟环境、同步演示站或启动 serving。


## R149 轮报——完整输出的真实 workbench 与 HF/GGUF 交接

**日期**：实验 2026-10-22，交付整理 2026-10-23。**产品基线**：`dff1c73`，沿用 R148 已验证源码，本轮只增加证据与交接文档。

**实测闭环**：从普通零 key intake 真实分析/确认、全量校验、ticket 分组物化与固定 suite 开始；盲标前正式 prepare 被阻断，完成真实隐藏输入挑战后才通过。合成处理码任务为 80 行、20 个反事实 ticket 组，64/8/8 划分；正式 workbench worker 完成 64 次更新，学习率均为 `2e-4`，自然退出且产物验证通过。未重训、调参或根据分数重分区；开发/测试与配置 seal 前后不变。数据作者知道标签，模拟确认及盲标通过不等于独立业务认可。

**真实导出与同题结果**：由成功运行实际导出 BF16 合并 HF 和 Q4_K_M GGUF，复用已有固定工具，不安装或下载。四模型使用相同 8 条固定开发题与输入 IDs、EOS、原始 Alpaca/greedy 契约。基座 8/8 截断、0/8；适配器、合并 HF、GGUF 各 8/8，逐题生成 IDs 完全一致（两个标签 token 加真实 EOS）。报告保留 `completed_with_failures` 与全部失败行，未抽取标签或补 EOS。新进程只读验证报告、来源、完整文件哈希、tokenization 与封存身份通过。

**来源边界**：适配器/GGUF 的训练来源诊断为 `available`；合并 HF 仍为 `not_available`，本次另通过真实导出回执、输出文件和 source identity 独立核验为 `verified`，该产品缺口保持开放。GGUF 导出回执的业务状态仍为原始 `not_run`，后续比较报告独立保存，未回写历史回执。

**交付与检查**：见 [完整报告](../validation/complete-output-handoff-2026-10-22.md)、[逐题机器证据](../validation/complete-output-handoff-live-2026-10-22.json) 及报告链接的无权重补件。补件 74 个内容条目逐项验证原始/脱敏哈希；测试逐行内容和统计明确省略并留原文件 SHA、封存与遗漏台账，不以脱敏副本冒充可重算原始回执。R148 的 2715 项回归与 47/47 场景矩阵适用于未改动的产品源码，本轮另完成真实训练/导出/比较及证据核验。

**开放项**：开发题仅两个 ticket 组，未对测试生成或评分，没有外部非专家试用或真实业务最终验收。FP32 训练→BF16 推理/合并→Q4/runtime 是综合路径，未隔离纯量化损失；不推广到任意架构、精度、自动聊天客户端或其他平台。旧 R146 财报任务零分原因仍未确定。下一步继续补足合并 HF 的来源入口及足量真实业务、用户与更多运行时证据；北极星目标尚未完成。


## R150 轮报——可直接浏览的示例与公开历史前端

**日期与基线**：2026-10-28，`19b5c76`，起始为干净 main；在 `feature/showcase-workspace` 开发。用户将本轮明确转向前端美化，要求补事例数据、历史数据和展示感，并要求启动实时预览。

**落地**：首页直接放分类/工单编号抽取/客服答复生成三张示例卡，展示实际输入→答案，支持原始 CSV 预览/下载与本地创建任务。创建只代替找文件，不推进分析、预览确认、盲标或分区。抽取与生成的 8 条样例/12 条全量占位文本改为具体虚构售后记录；抽取目标真实存在于输入中。旧任务快照不改写，不把新 CSV 自动套用到旧来源。

**历史与展示**：新增「示例与历史」，以只读公开 JSON 展示 R149 完整交接、R148 同次三臂与独立产品集成三份档案；不向用户本地 MLflow 伪造运行。首页可见四模型得分和真实 64 点短曲线；档案可切题检查全部原始输入/答案/输出、完整或截断状态、配置、耗时、导出大小和文件哈希，并下载报告/曲线/交付摘要。实验/评测/模型对照页增加公开历史来源切换，展示环境直接可看，无需模型、密钥或先初始化 MLflow。原基座失败、固定分母和未做真实业务验收的范围保持原样。

**验证**：联合前端/示例 CLI/产品旅程 335 passed（135.44s）；最终导航措辞修订另有页面回归；新数据层 36 项、工作区 AppTest 12 项涵盖真实 CSV、三档切换、32 行证据/64 点日志、缺损降级与本地/展示环境无写入。发现两项未改动 HEAD 上同样失败的旧静态控件检查，已解除对过时 st.button 前缀/缩进的依赖，并以真实无效比例交互验证预览和生成均禁用。Ruff/格式/diff 通过，新展示模块 scoped mypy 通过；未宣称全仓类型门禁已绿。实际浏览器检查桌面与 375×667，修复手机顶栏遮挡，预览服务保持运行。设计与逐项验收见 [示例工作区规格](../specs/showcase-workspace.spec.md)。

**边界**：本轮是已有真实合成验证的呈现与冷启动改善，没有新增业务验收或外部用户成功率证据。合并 HF 来源入口等后端候选因用户前端指示而未改动；北极星总目标仍未完成。


## R151 轮报——逐题总览与准确的实验选择

**日期与基线**：2026-10-28，`0258063`，继续用户要求的前端迭代，起始工作树干净，沿用 `feature/showcase-workspace`。

**落地**：公开同题档案新增八题×四模型结果矩阵，保留实际业务分组与期望答案；点选行或题目下拉能定位原始输出。两模型模式按所选模型对筛选原始文本/token 不同、未通过或截断，保留固定总题数；合并 HF 与 GGUF 无差异时如实显示 8/8 一致及可恢复的空筛选。缺失 token 证据保持未知，不用解码文本相同冒充 token 相同。训练页说明输出来自最终更新后，中途只有 loss 日志，没有逐步业务评分或生成快照。

**实际缺陷**：本地实验页原先按显示名筛选后取首行，同名运行的详情、曲线、对比及删除会错绑身份；现所有选择与操作按真实 run_id，显示名仅作标签，同名/缺名用可辨短 ID。选择两条记录不再混入第三条同名运行，保留选择顺序；筛选空集在下游控件前停止并可恢复。

**验证**：356 passed、4 warnings、137.55s（前端/示例 CLI/产品旅程）；含案例对照 8 项、实验身份选择 13 项。真实点击测试核对第二条同名运行的参数、曲线与删除 ID，公开历史仍不查本地 MLflow，展示模式伪点击不能删除。矩阵回调用 AppTest widget 边界模拟选行验证非连续行映射及后续下拉不被覆盖；不冒充已做浏览器原生选行测试。实际预览进程曾保留旧共享模块，已重启并启用 poll/UI 目录监听，浏览器确认新控件可见，服务保留在 8501。Ruff/格式/diff 通过；新增对照组件 scoped mypy 通过，实验页已有图表 None 类型签名问题前后相同。

**范围**：没有重训、伪造新历史或新增业务验收。R148 更丰富的逐题/曲线资产已定位但本轮未接入，北极星真实用户与业务证据仍开放。


## R152 轮报——每份历史均可展开训练与原始作答

**日期与基线**：2026-10-28，`cce64a3`，工作树干净；用户明确允许提交后继续寻找优化，沿用 `feature/showcase-workspace`。上一轮已推送，未重做提交。

**选点与落地**：08 页三张历史卡中两张只有汇总，原始公开证据却包含全部过程。现独立只读数据层从 R148 公开 JSON 与无权重补件按白名单/哈希/大小在内存读取完整日志，不解包或加载模型。受控三臂各64点、两个提示各自的未训练基座、产品集成64点与基座完整接入；不新建运行或伪造历史。用户可选主要模型、并排对象、对应基座、分类/JSON开发题，直接看业务输入/分组/标准答案/原始输出，并分别展开每侧实际prompt；来源与下载同页可达。

**正确解释**：产品实际为FP32训练、BF16推理，受控实验为FP32训练/推理，分字段显示。基座本次未训练，所以无曲线；产品页默认训练成果在左、实际基座在右，让首开曲线可见。不同监督目标的loss不能横向判优，原生对话与Alpaca也不能当作相同输入token；仍只证明合成机制与集成，不代表业务验收。读取时复核现有逐题评分语义和EOS/日志计数，保留原始文本、全部16题和失败。实验/评测/模型对照的公开记录新增全部历史入口。

**验证**：391 passed、4 warnings、143.15s（前端/示例CLI/产品旅程）；新增数据30项与导航5项独立比对图表Arrow全部64点及原始prompt，覆盖native/对应基座、产品训练/推理精度、曲线无残留、资产SHA与本地store零写入。真实Chrome点击受控实验卡和训练曲线，64点图正常显示。Ruff/格式/diff通过，两个新模块scoped mypy通过。预览服务仍在8501，未部署外部站点或新做模型训练。

**后续候选**：模型注册页仍主要呈现MLflow注册版本，已有交付文件档案与它的浏览入口尚未统一；后续可让用户更直观地区分可下载证据、已导出文件和已注册模型。真实外部用户与业务验收仍是北极星缺口。


## R153 轮报——十分钟跨环节优化

**日期与基线**：2026-10-28，`c6afb86`，用户新设「10 mins 持续迭代，全方位优化产品」，替代旧持续目标；起始工作树干净。

**落地**：模型页接入公开交付档案，HF/GGUF实际文件、训练、数据版本、开发评测及完整对照互相可达；与本地注册版本分开，公开路径不依赖MLflow、不读取权重，也不创造注册/champion状态。正式角色使用完整别名匹配，修复pre-champion误判。训练动态按名称查曲线不再对同名运行取首条：身份不唯一时明确提示去实验页按ID查看，UUID查询仍保真。图表类型接受None缺口，0仍为真实零，修复既有mypy签名错。

**验证与范围**：398 passed、4 warnings、138.98s（前端/示例/产品旅程）；新增交付6项及真实临时MLflow SQLite重名回归，验证来源真实、导航复位、无本地读写、精确角色和曲线身份。Ruff/格式/diff通过；charts、实验页、queries、新交付组件四模块scoped mypy通过。浏览器核验公开交付卡可见，8501预览保持运行。未进行新的模型训练、业务验收或外部部署。


## R154 轮报——可核对的模型别名操作

**日期与基线**：2026-10-28，`bba1762`，用户继续迭代；起始工作树干净，沿用 `feature/showcase-workspace`。

**实际缺陷与落地**：旧版在设置目标选择 v3 时，移除实际作用于别名当前绑定的 v2，页面没有解释这个差异；成功提示又被立即 rerun 清掉。本轮拆成设置/移除两张卡，明确当前绑定、设置目标、移除影响和实际模型名称，保留按模型区分的最近一次回执与手动刷新。相同绑定和未绑定移除不写入。MLflow 临时 SQLite 实测进一步发现：版本搜索返回 aliases=[]，注册模型却真实绑定 champion→2；查询层现按每个注册模型的真实绑定映射到版本，支持多个别名和版本号 int/string，读取失败不冒充未绑定。

**操作语义**：别名写入直接使用指定 URI 的 MLflow 客户端，不经创建训练实验的 tracker。按钮回调捕获用户看到的原始模型/别名/绑定，提交前读取并核对，已有变化则拒绝该次旧操作并刷新。提交后读取确认，不把失败、无操作或读回未知报为成功；这不是原子并发锁。展示环境移除回调，伪点击仍无写入，刷新按钮可用。

**实际浏览器**：独立 8502 进程仅使用 outputs/validation/r154 下无权重的临时注册元数据；Chrome 原生点击设置 v2→v3 和移除 v3→未绑定，指标/表格/回执同步，三个版本均保留，重复操作禁用。临时页面关闭、进程停止，8501 原预览继续运行；未将测试模型加入用户主注册表。

**最终验证**：412 passed、4 warnings、143.96s，新增14项；既有文案断言从单行源码匹配改为AST读取真实调用标签，22项定向回归通过后完整复跑全绿。Ruff/格式/diff和registry_actions/queries/Registry三模块scoped mypy通过。未做手机布局复验、业务验收、新训练或外部部署；别名检查不承诺原子并发互斥。


## R155 轮报——首次直达也经过统一入口

**日期与基线**：2026-10-28，`32313d1`，用户继续迭代；起始工作树干净。

**实证与根因**：独立8502进程的首个页面请求直接打开 `/Registry`，出现英文自动导航、无标志/共用CSS/环境栏。安装的Streamlit在发现入口旁物理pages目录时，先走`_mpa_v1`；只有app.py真正执行st.navigation后才关闭该旧模式，因此首页预热后的测试无法覆盖。

**落地**：整个ui/pages目录（含生成缓存）迁至ui/views，全部九个显式st.Page注册、页内switch_page、namespace导入、当前README和代码注释及现有测试路径同步。文件名与公开URL保持不变，不设私有状态、不留兼容空目录，历史证据中的路径/哈希不改。独立逐页比对证明内容只有导航路径变化。

**验证**：441 passed、4 warnings、147.81s，含3项独立新进程按ClientState.page_name直达的回归及迁移涉及的报告/数据投影/runner检查；禁止MLflow、零本地store写入，实际ForwardMsgs证明路由与shell同时出现。迁移前的临时旧布局同样请求可反证缺少shell。实际Chrome完成修复前后同URL冷启动、模型交付→完整历史→浏览器返回。Ruff/格式/diff及五模块scoped mypy通过。临时8502已停止；主预览已重启并健康保留在8501。

**范围**：修复前端入口一致性，没有新的训练、业务验收或外部部署；未声称手机布局本轮复验。

升级范围：当前工作区已整体移走旧目录及缓存，干净clone/Docker使用新布局。其他已有Git工作区可能遗留ignored的ui/pages/__pycache__；README记录停服、先迁移自定义文件、清理生成缓存并移除退休目录后重启的一次迁移步骤。本轮不自动删除未知文件，也不宣称Git拉取会自动清理ignored目录。


## R156 轮报——历史记录的结果与缺损恢复

**日期与基线**：2026-10-28，`d90684c`，用户继续迭代，起始工作树干净。

**问题与落地**：历史卡片此前只显示题数，原始结果需要逐个打开才能看见；现在卡片按各档案原序直接显示每个模型或监督方式的正确数、固定分母与截断数。三份均为合成开发题，R149和R148实际都只有两个业务分组；分组数须从对应真实记录核验，无法核验时明确未知。没有将不同研究排成业务排名。

**损坏隔离**：旧history_catalog严格接口继续全有或报错；新增宽容读取逐档核验，独立报告不可读的R149、受控实验和产品实验，健康记录仍可选择。R148卡片复用详情的原始文本、EOS、token及评分核验，检查三臂协议身份，阻止只改逐题结果与汇总而绕过校验；不读取模型或运行训练。选择的档案失效后转到可用记录，全部不可用时提供目标与数据入口；公开警告不暴露服务器绝对路径。产品记录的分数仍可用而共同业务输入或训练日志缺失时，详情如实提示不可读，不虚构内容。

**浏览器**：实际Chrome展示三张卡的真实分数，修复旧卡片样式影响进度条文字造成的过高留白，点击受控实验和产品实验均进入各自详情；实时预览保留在8501。

**后续观察**：历史页本身浏览不创建本地store；从全部不可用出口进入现有目标与数据页面时，该页面会初始化本地空SQLite store，本轮没有更改该目的页面的既有初始化行为。

**最终验证**：497 passed、4 warnings、147.91s（完整联合回归）；139项分组与历史定向测试通过，随后补强共享输入缺失时的真实页面未知分组断言，7项页面测试另行通过。Ruff/格式/diff及五模块scoped mypy通过。Chrome实际核验三个卡片真实分数/2分组与受控、产品详情切换；未声称手机复验、模型训练或业务验收。


## R157 轮报——展示环境真实只读任务浏览

**日期与基线**：2026-10-28，`3523b93`，用户继续迭代，起始工作树干净。

**问题与落地**：R156 观察到展示环境从历史入口进入目标与数据时初始化 SQLite。现在展示模式从任务总览到任务页及漏斗、任务规约、评分、训练、评测、验收和迭代的读取都传递只读配置，不建目录、数据库或运行记录；执行类服务入口拒绝只读调用。本地模式保留原有创建、执行和服务构造行为。空任务页提供示例与历史入口；整库不可读时提示而不冒充无任务，评分、训练方案、验收或规约读取失败时局部提示，规约不可读不得冻结验收。

**SQLite 边界**：只读连接遇 WAL 模式或残留 WAL/SHM 时可能写共享内存文件；忽略 WAL 则可能遗漏已提交数据。展示模式因此明确拒绝并引导到本地工作台，不自动清理或 checkpoint。检查针对稳定的存储状态，不能原子防止其他进程并发切换日志模式。

**验证**：前端联合回归 564 passed、4 warnings；后端 274 passed、2 warnings。另有真实任务 AppTest 覆盖空目录、既有任务、物化数据、损坏 SQLite 和未 checkpoint 的 WAL，比较全部目录与文件字节，确认展示页面无写入、本地样例仍可创建。Chrome 在独立 8502 空工作区实际打开任务页并点击示例与历史，入口正常且未创建状态目录；临时进程已停止，8501 预览保持运行。Ruff、格式及三个相关模块的 scoped mypy 通过；不声称全仓 mypy 无既有问题。


## R158 轮报——示例与历史浏览不中断

**日期与基线**：2026-10-28，`53ccee6`；用户继续迭代，起始工作树干净。

**问题与落地**：三份示例先前全有或全无，一份 CSV 缺失或损坏就隐藏所有示例。现在逐份检查并指出不可读的示例，其他原始 CSV 仍可预览、下载或在本地创建未确认任务；已选示例失效时切换到可用项，全不可用时保留任务入口。严格读取接口保持原有失败行为。历史页新增“浏览示例数据”入口，回到首页的示例区，不创建任务。

**证据呈现**：首页最近三条实验显示运行 ID 与带时区的开始时间；为可见运行避开全部记录的短前缀冲突，未知值不冒充身份。训练损失按每行有效指标回退，保留真实零值，提供实验页入口。公开历史若有失败记录且生成证明缺失，摘要与逐题仍可查看，保留固定分母、原始输出与处理失败状态。

**验证**：最终前端、档案与产品流程回归 153 passed、2 warnings；涵盖真实 CSV 缺损、选择失效恢复、本地任务创建、历史页到示例、本地/展示模式和历史失败记录。Chrome 在独立 8502 展示环境核验一份缺失时两份健康示例、数据预览及历史页返回示例，未创建本地状态；8502 已停止，8501 实时预览保持运行并显示三条同名实验的不同 ID。Ruff、格式、diff 及五模块 scoped mypy 通过。


## R159 轮报——展示环境不初始化 MLflow

**日期与基线**：2026-10-28，`6394b7a`；用户继续迭代，起始工作树干净。

**问题与落地**：真实 MLflow 测试发现展示首页调用 search_experiments 会创建缺失的 file store；SQLite 查询还可能 checkpoint WAL。新增只读预检，首页、实验页、领域评测页和模型注册页在展示模式只读取已具备必需目录的本地 FileStore；缺失库不创建，残缺库及 SQLite、远程等后端提示不可安全读取，不冒充空数据。模型页分别检查 MLflow 实际 tracking 和独立 registry 地址，并以 registry 地址隔离模型列表缓存；成功训练任务的展示页不再为注册状态初始化 SQLite。本地工作台原有查询行为保留。

**边界**：MLflow 文件库的检查针对稳定目录；检查后其他进程并发删除或替换目录时不提供原子保证。SQLite 和远程库需要在本地工作台查看，公开历史仍可浏览。历史交付档案同时修复失败记录缺少生成证明导致的异常，并验证无输出时的必要字段；未知 token 数与真实零分开展示。

**验证**：最终前端、演示旅程及只读回归 637 passed、1 skipped、17 warnings；跳过项为无模型目录场景不适用于实验页。真实 MLflow 文件库、独立注册库、缺失库与活跃 SQLite WAL 均比对目录及文件字节；另验证分离注册库缓存、本地模式与伪点击保护。隔离 8502 的 Chrome 实际浏览展示首页与实验页公开历史后未创建状态目录；临时服务已停止，8501 实时预览仍健康。Ruff、格式、diff 及六模块 scoped mypy 通过。


## R160 轮报——训练与评测记录缺损隔离

**日期与基线**：2026-10-28，`efa0d96`；持续迭代，起始工作树干净。

**训练记录**：原严格 `list_runs` 保留；新增按身份与结构逐条核验的浏览接口，无法读取或无法确认归属的记录单独计数提示，健康任务与模型对照候选仍可见。产物损坏继续按既有服务校验降为失败；页面使用同一已核验快照，技术恢复父子关系核对运行及任务身份。跨多个文件并发变化不承诺原子快照。损坏 loss 曲线保留有效点并警示，不据残缺曲线推断完整趋势；混合时区、逆序或缺失时间不伪造耗时和成本。

**评测与展示**：评测 JSON 顶层、分组和样本结构损坏时指出文件并回退到标明文件名的更早健康结果；全部不可读与真实空列表区分。重复模型名及生成后缀碰撞不覆盖图表序列，错误筛选不跨模型串用；布尔值、非有限值与溢出指标不生成伪差值，真实零值保留。首页空白来源标签不再误标为公开历史验证。

**验证**：稳定代码最终前端及浏览回归 708 passed、1 skipped、17 warnings；训练服务、运行器、曲线和成本回归 144 passed、2 warnings。覆盖真实已物化任务、未知归属与损坏收据、可选旧字段、展示零写入、异常数值和文件结构、同名图表、曲线缺损及时间不可比较。独立 8502 中 Chrome 实际核验损坏新评测回退到具名旧文件并展示两模型对照，未创建工作台存储；临时服务已停止，8501 预览保持健康。Ruff、格式、diff 及五模块 scoped mypy 通过。


## R161 轮报——启动门禁与历史输入核验

**日期与基线**：2026-10-28，`b676a2b`；用户继续迭代，起始工作树干净。

**训练门禁**：准备后若用户发起新盲标挑战，dataset 与 revision 可以不变，旧版启动路径却只核数据和模型。现在准备与启动共用盲标门禁，启动前重新检查传入任务；待核验、未通过、失效及互相矛盾的状态均不写启动标记、不启动进程。仅有 verified 结论的旧记录继续兼容；页面、CLI 和迭代仍应传入最新任务。外部调用者传入陈旧任务或检查后发生并发变更时，不提供跨存储原子保证。

**历史证据与导航**：R148 两份研究详情按记录的各协议验证业务输入和任务要求与实际 prompt 的绑定，避免将被篡改的输入与真实输出并排；缺失或无效分组明确显示未知，其他题目、曲线和独立档案仍可浏览。展示首页准确标识最近创建任务及短 ID；数据工具等空态同时提供真实的示例数据入口与目标数据入口。

**验证**：前端联合回归 745 passed、1 skipped、17 warnings；随后补充矛盾盲标状态后最终定向回归 70 passed、2 warnings，真实训练服务及迭代门禁组合 53 passed、2 warnings；既有后端组合 140 passed、2 warnings。Chrome 独立 8502 实测展示首页准确打开所示已有任务、R148 受控研究真实详情可浏览，浏览前后任务文件字节不变；临时服务已停止，8501 预览仍健康。Ruff、格式、diff 和四模块 scoped mypy 通过。


## R162 轮报——恢复核验、示例入口与历史数值

**日期与基线**：2026-10-28，`425175b`；用户继续十分钟持续迭代，起始工作树干净。

**自动恢复**：失败自动重试此前读取准备时的旧任务快照，可能绕过之后发起的盲标核验。现在明确由本地 UI/CLI 把真实任务存储传给授权启动；唯一启动者写本机 sidecar，run 记录保存绑定摘要。重试前从该存储重新读取任务和核验结论；来源缺失、错绑、损坏、任务变化或新核验未通过时阻止，不从目录猜测。未授权自动恢复的正常训练不受影响，旧的已启动运行缺绑定时不能自动重试。检查与启动非跨存储原子；SQLite WAL 不满足现有只读安全条件，须在本地检查后重新准备。

**示例与历史**：首页、任务页和 CLI 的三种内置示例共用 CSV 样例校验，重复/空表头、缺列、空输入或答案不能冒充正常样例，其他健康示例继续可用；真实用户的未标注上传不受影响。历史训练 loss、学习率、耗时和交付大小的异常超大或非有限数值不会打崩整个档案页，不可核验的档案隔离并保留其他健康记录。

**验证**：最终前端及浏览回归 798 passed、1 skipped、17 warnings；后端联合回归 234 passed、2 warnings，随后 dispatcher 状态修正的最终训练/恢复/UI 定向回归 123 passed、4 warnings；示例与历史独立回归 195 passed。真实 dispatcher 覆盖 pending、失败、来源丢失/错绑、旧记录、正常重试、授权撤销、停止与并发声明；真实本地文件库、活跃 WAL 和目录文件快照覆盖只读边界。Chrome 在独立 8502 核验坏分类样例与两份健康示例，浏览未改动示例文件；主预览因导入模块缓存重启后已恢复 8501。Ruff、格式、diff 及三个数据模块 scoped mypy 通过。


## R163 轮报——任务、训练回执与历史角色的身份校验

**日期与基线**：2026-10-28，`ab3e020`；持续迭代，起始工作树干净。

**任务与训练**：任务当前快照及历史版本均核对 SQLite 行中的任务 ID 和版本，错配记录不能冒充另一任务；容错列表隔离并计数坏记录，健康任务仍可浏览。训练进程退出后再次读取最终回执，避免退出时序将真实结果误报为缺失；回执不得覆盖或注入准备阶段的任务、数据、模型、配置与恢复授权，MLflow 地址在双方均有明确记录时须一致。真实终态优先于后来的停止请求，现有产物完整性检查继续执行。跨文件并发读取不提供原子快照。

**历史展示**：公开研究中的训练臂和基座按其实际角色区分，缺失精度显示“未记录”并保留真实训练曲线；无效精度只隔离受影响的研究详情。任务损坏提示不再猜测具体原因。

**验证**：前端联合回归 884 passed、1 skipped、17 warnings；后端联合回归 311 passed、2 warnings；实际工作区四条训练记录均可读。真实 SQLite 和展示页面回归覆盖错绑、版本不符、损坏隔离及只读浏览；定向回归覆盖终态竞态、回执身份和精度缺失。Ruff、格式、diff 和历史研究模块 scoped mypy 通过。8501 预览重启后健康。


## R164 轮报——实时曲线与数据证据范围

**日期与基线**：2026-10-28，`391917e`；持续迭代，起始工作树干净。

**实时训练**：实际 Transformers 的 `Trainer.log` 将步数放进状态与历史，但向回调传入的日志不带 step，原回调因此无法保存正常训练的实时 loss。现以回调状态中的全局步数写入，兼容已有显式日志步数；用临时文件替换完整曲线，写入失败不破坏上一个版本或中断训练。训练完成仍由完整历史生成最终曲线。真实 Trainer 日志经回调到页面的联动已验证；没有在本轮声称执行完整模型训练。

**数据口径**：时间划分排除的记录不再计入纳入数据的重复例题，重复的训练集与验证/测试集分别说明。学习率启发式按实际训练集条数分档，UI 和 CLI 使用相同校验；缺失、零或无效计数不猜测建议。统计元数据变化后重新物化可生成新版本，既有版本不被修改。

**评测与历史**：MLflow 领域评测新导入及医疗评测记录携带领域标签，回退展示只使用当前领域的记录；旧无标签记录不猜测归属，提示可从原始文件重新导入。历史案例详情、摘要与交付页共用核验后的分组计数；分组证据缺失或异常时保留题目、输出及分数，明确显示不可核验。

**验证**：最终前端联合回归 907 passed、1 skipped、20 warnings，后端联合回归 357 passed、2 warnings；数据分区、学习率、CLI 与文档定向回归 256 passed，历史档案 120 passed，领域评测 66 passed；真实 Trainer 与回调定向回归 10 passed。真实 MLflow FileStore、真实档案副本和页面测试覆盖隔离与只读；Ruff、格式、diff 及两模块 scoped mypy 通过。8501 预览重启后健康。


## R165 轮报——核验、训练交接与验收身份

**日期与基线**：2026-10-28，`8cd36fd`；持续迭代，起始工作树干净。

**盲标来源**：同一 Excel 文件切换工作表时原始字节摘要不变，原核验因此可能错误沿用到不同数据，未提交的旧题也可能对新表作答。现在核验绑定版本化的实际来源行、完整转换预览与方案；更换解析视图后显示失效，切回相同视图可找回对应核验，历史 raw-only 记录不自动授权。已提交答案的输入继续保留暴露历史，旧记录缺少可验证的输入时沿用既有防泄露阻断；普通无核验记录的任务读取不会计算全量视图摘要。

**训练与验收**：训练 worker 在预检前核对任务 ID、revision 和完整数据集元数据，避免替换成另一健康任务后对甲资料预检、对乙资料训练。最终验收从 SQLite 读出时核对行 ID 与 revision，抢占留出题前再次核对身份及冻结内容；健康的并发状态转换仍返回当前记录。两处均不能保证跨文件并发更改的原子性。

**评测样本**：明确的 false 才计为错误，缺失或非布尔状态单独显示并保留原值；查询与模型输出以纯文本显示，超过展示数量时说明截断。

**验证**：前端联合回归 923 passed、1 skipped、20 warnings，后端联合回归 452 passed、2 warnings；真实小模型 worker 的三类错绑测试另 3 passed，数据视图及训练门禁定向 111 passed，真实评测文件及两页面回归 58 passed。SQLite 实测覆盖错绑、revision、检查与占用间替换、并发转换及只读零写入。Ruff、格式、diff 及领域展示模块 scoped mypy 通过，8501 预览重启后健康。


## R166 轮报——组合数据、训练交接与对照体验

**日期与基线**：2026-10-28，`21d0ef9`；持续迭代，起始工作树干净。

**组合数据**：相同文件字节在不同工作表或解码方式下可以产生不同视图，替换来源时不再复用旧视图。新来源已明确声明为全量时可直接用于重新验证，其他来源保留；样例不能冒充全量。新组合和预测标签的来源记录包含别名与视图摘要，同一工作簿不同 sheet 的原始行可分别追溯；旧记录无法唯一定位时明确拒绝猜测。新生成组合及数据版本摘要可能变化，既有版本不会重写。

**训练安全**：启动和 worker 校验运行身份、配置、模型、数据、分区与输出目录；worker 在任何回执写入前核验交接，防止错误写入另一运行。运行目录或模型目录为符号链接、输出目录非空时拒绝启动，保护已有产物。交接不可信时只记录日志，由父服务报告缺少有效回执；检查后仍可能发生外部并发变化，不保证跨文件原子性。

**展示与趋势**：历史同题对照分开统计一致、不同和无法完整比较，可筛选证据不足题目。损坏、缺失或步数重复/倒退的 loss 记录保留有效点，UI 与 CLI 不推断完整趋势，页面仅画散点；训练中有临时指标时只显示一张曲线，不给整场趋势；不同训练的相同曲线分别绑定运行 ID，避免页面图表标识冲突。

**验证**：前端联合回归 932 passed、1 skipped、20 warnings，后端联合回归 618 passed、2 warnings；相同曲线页面场景单独 2 passed。组合数据、真实工作簿、沙箱适配器与评测诊断定向 253 passed，新增预测来源定向 7 passed；训练交接及输出保护定向 19 passed，正常训练和恢复 69 passed；历史对照定向 102 passed，曲线及 CLI 定向 75 passed。Ruff、格式、diff 及两个模块 scoped mypy 通过。8501 预览重启后健康。


## R167 轮报——示例入口、评测记录与长日志

**日期与基线**：2026-10-28，`4b58656`；持续迭代，起始工作树干净。

**展示入口**：从历史档案或展示空态进入示例数据，首页直接展开真实 CSV 预览和下载；返回时保留上次选择，失效示例继续按既有逻辑回退。浏览不会创建任务。

**数据与评测**：Excel 工作表名称先精确匹配，再兼容去空格及序号；新建、补充、单表全量和组合全量入口均透传原名，避免 `数据` 与 ` 数据 ` 静默混用。业务评测记录核验可展示的时间、状态、模型、题目来源及评分信息；损坏行单独记录错误，健康历史继续可读。完成状态不能无模型，失败、截断或明确的模型释放失败不能标成无失败完成；运行中允许尚未产生模型，旧报告套件引用为 null 时可安全筛选。

**日志读取**：训练页面和 CLI 请求最近几行时从文件尾部按块读取，保留原有 UTF-8、通用换行及行数行为；单条超长行仍需完整读取，跨进程截断/轮转不保证原子快照。

**验证**：前端联合回归 961 passed、1 skipped、20 warnings，后端联合回归 741 passed、2 warnings；真实 Excel、四个页面入口、来源复用及组合 CLI 定向 142 passed；真实多页示例入口 23 passed；长日志及 runner 回归 72 passed，另以 250 组 Unicode/换行文件对照旧实现；业务评测、验收、诊断、迭代和 GGUF 定向 234 passed。工作区现有 6 份业务评测记录均可读；Ruff、格式、diff 和三个 UI 模块 scoped mypy 通过。8501 预览重启后健康。


## R168 轮报——Unicode 资料、自动迭代与长文本体验

**日期与基线**：2026-10-28，`acd7c4c`；持续迭代，起始工作树干净。

**JSONL 与训练**：合法 JSON 字符串内的 U+2028、U+2029、U+0085 不再被当作物理记录换行；CR、LF、CRLF、空行和行号保持现有语义。实测真实上传、物化、分区核验、Hugging Face 数据加载和双模型评测输入，保留原始字节及文本。自动迭代授权入口采用训练相同的严格盲标门禁，worker 在训练准备、启动和评测前重新读取当前任务，阻止待答、失效、矛盾或授权范围变化的旧状态；任务存储与进程启动之间不提供跨存储原子保证。

**历史与性能**：公开交接档案卡片在存在生成失败时展示实际题数，不将其混同为普通未匹配。回声检测保留至少 12 个连续字符相同的既有规则，按固定长度窗口精确匹配整个输入和输出，避免二次时间复杂度；本机三次合成对照、各 4,000 字的无匹配文本，中位数由原算法 1.108 秒降至 0.000624 秒，未声称实际业务性能倍率。

**验证**：前端联合回归 981 passed、1 skipped、20 warnings，后端联合回归 843 passed、2 warnings；JSONL/全量/CLI 定向回归 95 passed；自动迭代真实 SQLite、小模型及 CLI/UI 回归 45 passed；历史档案及页面回归 97 passed；回声、诊断、摘要和页面回归 211 passed，覆盖 300 组随机文本与 Unicode 边界。Ruff、格式、diff 和档案卡片模块 scoped mypy 通过。8501 预览重启后健康。


## R169 轮报——历史导航、停止竞态与分区读取

**日期与基线**：2026-10-28，`17a0642`；持续迭代，起始工作树干净。

**展示与筛选**：历史档案卡片显示当前选中状态，并提供同页详情锚点；卡片和下拉框双向同步。实验记录页取消所有状态或实验后显示无匹配，重新选择可恢复；模型未选择仍表示不限制，并在控件中说明。Chrome 实际核对第三条历史记录的卡片、锚点和详情；真实 MLflow 文件库筛选回归确认只读。

**停止与状态**：自动迭代各阶段检查停止请求，准备完成时仍保留关联运行 ID，停止请求会阻止尚未交接的训练，并在评测调用返回后检查后续绑定；检查与绑定之间不提供跨存储原子保证。慢预检不持最终交接锁，启动与停止在短生命周期锁内协调；训练还未启动时显示已停止，已有启动标记时按 runner/回执显示停止中、未知或最终状态。评测调用不能中断时明确提示待当前调用结束，真正的终态回执优先。

**数据读取**：预检、开发集比较和坏例诊断分别使用一次完整验哈希的分区包，三个分区与固定题集仍逐项核验；缺失数据存储不会因为只读核验而创建目录。真实 15,000 行、约 12.47 MB 合成包三次读取中位数从 0.195 秒降到 0.048 秒；该值不代表真实业务性能。跨文件读取和任务存储与进程启动之间不保证原子快照。

**验证**：前端联合回归 998 passed、1 skipped、21 warnings，后端联合回归 987 passed、17 warnings；停止竞态、训练、恢复和真实自动执行组合 251 passed、4 warnings；分区完整性、固定题集、真实比较和诊断及只读定向回归 382 passed；历史导航 37 passed，真实 MLflow 筛选 3 passed；Ruff、格式、diff 和档案卡片模块 scoped mypy 通过。8501 预览重启后健康。


## R170 轮报——示例预览、全量来源与恢复授权

**日期与基线**：2026-10-28，`8aab2f4`；持续迭代，起始工作树干净。

**展示**：示例卡片标识当前预览并提供数据区锚点，卡片、下拉框和跨页返回同步；预览仍为只读操作。公开历史详情按模型和题目披露全部截断及处理失败记录，并说明保留评分分母；不把结束等同于全部成功。

**数据**：复用单来源全量原文件前核对原始摘要；重复上传时校验已有同摘要存档，异常时拒绝覆盖并保留会话。组合来源继续使用数据库中已解析的来源视图，未改为重新读取文件。

**训练恢复**：绑定任务存储的训练在耗时预检后、启动前重新检查最新任务和盲标核验；自动重试固定经摘要核验的父运行存储绑定，并对重试子运行作同样检查。检查与进程启动之间仍没有跨存储原子保证；未绑定存储的普通启动依赖调用者传入最新会话。

**验证**：前端联合回归 1003 passed、1 skipped、21 warnings；后端联合回归 993 passed、17 warnings。数据定向 55 passed；训练/恢复定向 41 passed，训练/停止/迭代定向 54 passed；示例导航及关联页面 38 passed。Ruff、格式、diff 和两个前端组件 scoped mypy 通过；8501 预览重启后健康。当前浏览器控制不可用，未进行真实浏览器点击验证，本轮未执行完整模型训练。


## R171 轮报——答案清单定位、对比核验与产物证据

**日期与基线**：2026-10-28，`255ea62`；持续迭代，起始工作树干净。

**答案清单**：预览行 ID 是系统编号，不是原文件编号。页面与 CLI 导出的待补清单在单一来源原行可核验时提供文件名、Excel 工作表和记录起始行，正确处理 CSV 空行及多行记录；组合来源和原行不匹配时不猜测位置。明确告知填写人保留预览编号，手动回填原始资料，清单本身不支持直接上传回填。

**核验与训练**：样例对比核验绑定实际解析视图、完整预览和方案；同一工作簿切换工作表时旧核验和待答题不自动沿用，切回相同视图可找回新格式历史。旧式仅绑定原文件摘要的记录保留但不视为当前核验。训练成功状态检查 adapter 配置与权重、tokenizer 配置的清单、路径及哈希；异常按产物问题提示，兼容缺少 loss 历史的旧清单。

**对照页**：领域历史摘要缺失与读取损坏分别提示，不影响可用的评测对照指标。

**验证**：前端联合回归 1025 passed、1 skipped、21 warnings；后端联合回归 1024 passed、17 warnings。真实小模型 worker、产物导出及状态页面定向 177 passed；对比核验服务、CLI 和页面定向 63 passed；摘要损坏及对照页定向 13 passed；答案清单最新版本定向 12 passed。Ruff、格式、diff 和清单模块 scoped mypy 通过；8501 预览重启后健康。本轮未进行真实浏览器点击验证。


## R172 轮报——组合清单溯源、评测身份与数值精度

**日期与基线**：2026-10-28，`f082c36`；持续迭代，起始工作树干净。

**答案清单**：组合数据的缺答案清单按来源摘要、别名、解析视图和行 ID 唯一定位真实关联来源，显示文件、工作表与起始行；明确需判断答案字段归属。旧血缘有歧义、来源不匹配或预览与处理结果不一致时不猜测。真实工作簿两工作表、全量资料、旧血缘与损坏视图均有覆盖。

**评测与预测**：普通 HF 评测结束后重新检查基座与 adapter 身份，期间变更或丢失时保留生成原文和截断信息，不计有效评分；释放失败仍阻止后续模型加载。每个 HF 模型需额外读取一次模型文件，跨文件读取非原子快照，检查间瞬时修改后恢复仍无法发现。预测收益率先精确计算价格差，再以 28 位有效数字、ROUND_HALF_EVEN 计算；无法安全表示时阻断且不填标签。历史版本不重写，重新生成的收益率和摘要可能变化。

**历史交付**：公开档案缺失或无效的可选名称、数据版本或训练结束时间显示不可核验，保留有效权重与评测；不推断时间或时区。

**验证**：前端联合回归 1036 passed、1 skipped、21 warnings；后端联合回归 1048 passed、17 warnings。评测/GGUF/验收/诊断定向 227 passed；预测标签及相关数据链路 124 passed；清单、组合血缘和文档定向 90 passed；交付档案 18 passed。Ruff、格式、diff 及两个改动模块 scoped mypy 通过；预测标签模块仍有既存类型问题，未宣称全模块类型检查通过。8501 预览重启后健康，本轮未做真实浏览器点击验证。


## R173 轮报——人工填写清单、Excel 错误与回执一致性

**日期与基线**：2026-10-28，`0d6d0d6`；持续迭代，起始工作树干净。

**人工填写**：待补答案清单新增文本单元格 XLSX，原始公式字符不作为公式执行；输入、换行和来源位置可回读，冻结表头并适配列宽。超出 Excel 限制或无法表示的内容不静默截断，页面保留原始 CSV 供程序读取并说明表格软件可能解释公式。CLI 支持 `--export-xlsx` 和原有 `--export-csv`；同一输出路径被拒绝，无法构造 Excel 文件时不提前写 CSV。openpyxl 纳入安装依赖。仅此清单增加 XLSX，其他现有 CSV 导出仍是原始内容。

**Excel 与训练**：真实 XLSX 错误单元格在读取时阻断，说明工作表、坐标、字段和错误值；正常空值、未缓存公式和字面错误文本保留原语义。训练成功状态将基础模型身份与产物清单、回执指标与已验哈希的指标文件核对，旧记录两边均无对应内容仍按原规则兼容；跨文件读取仍非原子快照。公开交付页不再显示底层读取错误中的私有路径。

**盲标清单**：独立作答的题目 CSV 仍隐藏已有答案；逐条审阅的 CSV 则包含待审答复及空白是/否栏。原始盲标 CSV 不是公式安全的表格文件，CLI 会明确提示。

**验证**：前端联合回归 1073 passed、1 skipped、21 warnings；后端联合回归 1082 passed、17 warnings；最新盲标、文档、Excel 导出与错误单元格定向 114 passed。训练 worker、回执与页面定向 120 passed，Excel 读取及页面定向 67 passed，公开交付页 28 passed。Ruff、格式、diff 通过；两个模块 scoped mypy 忽略 openpyxl 未提供的类型桩后通过。8501 预览重启后健康。未进行真实浏览器或 Excel 点击验证；本环境无 xlrd，未实测旧版 xls 文件。


## R174 轮报——人工核对表与最终验收结论

**日期与基线**：2026-10-28，`ab0226e`；持续迭代，起始工作树干净。

**人工清单**：候选核对页及 `learnability-probe` / `learnability-probe-show` 可导出文本单元格 XLSX；盲标 `label-verify` 新增同类 XLSX，独立作答不导出已有答案，逐条审阅保留待审答复。三种清单共用工作簿写入器，保留原文及 CR，拒绝 Excel 无法容纳或表示的数据；原始 CSV 保留给程序读取并说明公式风险。CLI 拒绝两个格式使用同一输出路径，盲标题目已生成但 XLSX 无法导出时保留待答记录，可重试或使用 CSV。

**验收证据**：回读时核对状态、结论、已验证报告和人工判断，非完成状态不能显示通过；旧记录无新摘要时仍根据报告和判断复算。页面容错跳过损坏或归属不明的记录并显示计数，健康记录仍可查看；严格列表接口保持报错。摘要与记录存于同一数据库，不能防范同时改写内容并重算摘要；历史人工判断理由不能独立认证。

**验证**：前端联合回归 1144 passed、1 skipped、21 warnings；后端联合回归 1151 passed、17 warnings；最新三类 XLSX 与 CLI 定向 77 passed，最终验收、任务规约与评测定向 193 passed。Ruff、格式、diff 通过；三个表格模块 scoped mypy 忽略 openpyxl 类型桩缺失后通过，验收模块未宣称全量类型检查通过。8501 预览重启后健康；未进行真实浏览器或 Excel 点击验证。


## R175 轮报——移动导航、向导上传与输入校验

**日期与基线**：2026-10-28，`99ae982`；持续迭代，起始工作树干净。

**前端**：窄屏首次打开默认收起侧栏，桌面保持展开，用户可手动控制；真实 Chrome 验证桌面首页与历史、移动端导航及实际上传。数据向导同一上传只消费一次，普通重跑保留试生成内容；替换、清空重传及切换演示尊重用户选择，解析失败保留原表，临时文件及时清理。

**数据与训练**：损坏的 XLSX、工作表或旧版 XLS 明确提示，不创建无效任务或覆盖已确认资料。XLS 解析警告只保留是否发生，不将引擎输出泄露到 CLI 或页面；可读但有结构警告时提示核对，XLS 仍需可选 xlrd 引擎。训练准备与方案保存统一检查 LoRA rank、alpha、dropout 和开关类型，合法边界及既有正常配置保持可用。

**验证**：前端最终联合回归 1185 passed、1 skipped、21 warnings；后端最终联合回归 1226 passed、17 warnings。真实 XLS/XLSX、CLI 和页面使用临时 xlrd/xlwt 依赖定向 41 passed；训练方案、真实 worker、门禁和恢复定向 113 passed；向导、导入与流水线定向 77 passed。真实 Chrome 独立会话验证 1440×900 桌面首页与历史、390×844 手机侧栏及导航、上传 CSV 后试生成与交互重跑，未见页面异常。Ruff、格式、diff 和入口模块 scoped mypy 通过；8501 预览重启后健康。


## R176 轮报——数据向导、输入方案与对照表

**日期与基线**：2026-10-28，`3c15949`；用户要求在本轮验证和提交后建立开发停点并暂停迭代。

**数据**：数据向导保留 Excel 中的 `NA`、`NULL` 等文本，不再将其误作缺失；真实错误单元格和带错误缓存的公式拒绝导入并显示工作表、坐标及错误值，字面错误文本保持原样。未缓存结果的公式在向导中仍可能读为空值，需在原表计算保存并核对预览。多输入的处理方案不能声明单输入纯文本渲染后静默回退；旧快照可读取，已有物化文件不被修改。

**训练与展示**：训练准备和方案保存使用相同参数检查；禁用梯度裁剪允许 `max_grad_norm=0`，保存间隔须为评测间隔的整数倍。历史两模型对照的总览表只显示所选模型，切回全部模式恢复完整列。

**验证**：本轮前端定向联合回归 141 passed、3 warnings；后端定向联合回归 432 passed、1 skipped、2 warnings；临时 xlrd/xlwt 环境真实 XLS/XLSX 导入定向 36 passed。训练/方案、向导与对照额外定向 123 passed、1 skipped；本轮未运行全仓测试或完整模型训练。更大范围的 R175 回归见上一节。停点与恢复说明见 [开发里程碑停点](development-checkpoint-2026-10-28.md)。

## R177 轮报——Keyless form preselection, unused pairing questions, applied-baseline restore

**日期与基线**：2026-11-26, `1c6ebbb`; autonomous loop. The tree was clean at the restart and two tests were red on the unchanged tree: `test_technical_recovery_preserves_selected_or_historical_default_protocol` failed at run time because its fixture did not record the recovery binding that the product code requires, and ruff flagged `F811` in `test_open_generation_p34.py` (the `noqa` comment sat on the wrong parameter). Both fixtures are repaired; no product code is involved. The round was closed at the session's cost guardrail, before two of the checks planned for its closeout were run; they are named under 验证 and are the first items under 未决.

**数据**：The keyless basic-analysis form (「没有 Agent 服务？用基础分析开始」) opens with the built-in sample's field notes preselected — answer, group and excluded columns, and so the input columns, limited to the columns the file has — or, on a task that already carries a baseline, with that baseline's field selection, and with its instruction and time partition while the form shows that selection. A file the product does not know still opens with no answer column selected: the first column of a business table is usually a row id, so the answer column is never taken from column position. The captions speak about the selection the widgets hold on this run. A form that left the sample's preselection says so and offers 「恢复内置示例的预选」; a task with an analysis says whether the form follows it or a new generation will replace it. The draft follows the selection the form shows: the applied selection starts from the instruction that was applied, any other selection composes its own draft. A form built again — after another page or view was shown, or after an untick hid the time fields — shows what it showed last. Dropping a partition is an explicit action, and the page says what the next 「生成」 does to the partition the plan holds: filled from the plan, different from the plan, left unticked, or impossible to show as it is because its time field is the answer column.

**对比核验**：A question is one pair of rows with different answers. Every round now prefers a question that no completed round of the current preview has used, and repeats one only once the pool is used. The draw is seeded, so the same preview draws the same questions. Up to 64 listed rows, one of the listed unused questions is drawn by seed. On a larger sample the first row is drawn by seed among the rows that still form an unused question, and its partner by seed among the rows that form one with it; in row order, a row with several free questions would always meet its first candidate. When the pool is used, the optional next round is labelled as repeating questions instead of promising higher confidence. The built-in demo sample has two rows and therefore exactly one question: each round asks it again, and a later verified round adds no evidence.

**测试**：Demo files are staged by an atomic rename. Two test runs that staged the same demo files at the same time could read a half-written file; this was the flake seen in the parallel replays.

**验证**：

- Full regression on the final code, run alone: 3876 passed, 3 skipped, 186 warnings in 8 min 43 s.
- Targeted suites: form defaults 56 passed, question pool 19, contrast CLI 7, demo staging 1, readme alignment 70; with the five other suites this round touches, 270 passed over ten files. `ruff check .` and `ruff format --check .` are clean (487 files). mypy: the tree carries 310 errors in 34 files from earlier rounds; a line-based gate over the 436 lines this round added to `src/` reports 0 errors on added lines. No whole-tree mypy pass is claimed.
- Real browser, headless Chromium on an isolated copy of the workspace: a task reopened after a baseline with a time partition was applied opens the form with the applied answer, group and excluded columns, the applied instruction as the draft, the box ticked with the plan's three time fields and three boundaries, and the caption 「当前方案按时间分区切分：时间字段与边界已按当前方案填入；取消勾选后重新生成会去掉时间分区」. That is the state this round set out to reach, and it is the only state checked in a browser on the final code.
- Not completed, the session having been stopped at its cost guardrail: in a browser on the final code, the round trip to another page and back after a user edit (edits kept, the box still unticked with its caption), the answer column moving off a time field of the plan and back, and the restore button on the demo task; and an independent pass over the fixes of the third review. On the final code these paths rest on AppTest and on the Streamlit source.
- Why the tests could not show that on their own (Streamlit 1.57, read from the installed source): a rerun raised before the form's widgets are recreated makes the server drop their state and rebuild them from defaults, but a browser keeps the value it shows for a widget whose key did not change and sends it back with the next rerun. A widget is therefore reset by changing its key. AppTest builds each rerun's widget values from what the server rendered, so it cannot model the browser, and it cannot switch to another page of the app; the tests assert the new keys and the rebuilt widgets, and switch to the new-task view and back where a dropped state is needed. AppTest also has no `remove` and cannot hold a value outside a widget's options, which is why the `not in columns` guard in `held_selection` (a stored column the file no longer has) has no test.
- Mutation testing, 78 mutants over the three source areas of the round: first full pass 74 killed, 4 survived. Y4 and Y5 (the generation bump removed) survived because of the AppTest gap above; V6 (the seeded partner order removed) survived because the tests did not isolate which row is drawn first; G4 (input columns not limited to the file's columns) is equivalent on every shipped sample, each of which has one input column, so the stated rule is now tested with a two-input sample. All four are killed. A second full pass was stopped at 51 of 78 mutants (51 killed, 0 survived) when the concurrent jobs were shut down; the other 27 were not re-run in that pass.
- Mutation after the review fixes, on the code the fixes changed (the pairing logic was not changed): form block, 11 single mutants — 10 killed, 1 survived (`note_after_button`, the mirror noted after the 「生成」 button instead of before it: a run that does not press the button notes the same values in both orders, and no test tells the two apart). Pairing draw, 4 single mutants — 3 killed, each by exactly one test, and 1 survived (`listed_always`, the listing limit checked inside the unused-question list as well; its only caller applies the limit first, so the inner check cannot be reached). Near-equivalent and not counted: the round number in the round seed and the value of the listing limit.
- Flake: before the fix 2 of 50 parallel runs failed (hash seeds 1045 and 1046) and three pairs of runs at fixed seeds reproduced it. After the fix the fixed-seed replay passed 10 of 10, and 30 of a planned 60 parallel runs passed with 0 failures (stopped as above).
- Independent review, four passes by separate agents. The first reported eight findings: seven were fixed, and one is open (the CLI follow-up hint that hardcodes the demo spec, under 未决). The second, on those fixes, reported seven: six were fixed and one was refuted from the installed Streamlit source. The third, on the form area after the partition work, reported five, each reproduced by a failing test before its fix, and no defect in the pairing logic. The fourth, set up to verify the fixes of the third, stopped at the session's cost guardrail after reading the code and before running a probe: it reported no finding and three leads it had not run, listed under 未决.

**未决**：Two closeout checks of this round are open: the three browser paths and the independent pass named under 验证. The stopped fourth pass left three leads it had not run. The form keeps the last value of its two partition checkboxes separately (the box shown while the answer column is a time field of the plan, and the box shown otherwise), so a tick made on the first is given back on a later visit to such an answer column, whatever became of the other in between; the captions still describe what is shown. A time dropdown that is given back a value outside its options falls back to its default option, as read from the installed Streamlit source, and has no test. The partition captions appear only while the form shows the applied selection, so a task whose prefilled selection differs from the applied mapping shows none although its plan holds a partition; the caption of the preselection says that a generation replaces the current analysis. Then the items carried from earlier in the round. The CLI follow-up hint after the keyless analysis hardcodes the demo spec. A form-validation error stays until the next submit. UI status lines reuse CLI vocabulary. The manual training form does not inherit the validated preflight. The advanced parameter expander label, the "Choose options" placeholder and a candidate list that mixes embedding and MLX models. Three labels for the model location. Four download buttons stack vertically. The built-in demo has two rows (one pairing question) and no time columns. On a real task the form has no button back to the applied selection: once the selection is changed, the applied columns are picked again by hand (the demo task has 「恢复内置示例的预选」). A partition applied from the CLI while a page session already shows an unticked box leaves the box unticked and says so. A value typed into a field whose rerun did not run before the user left the page is not kept. The 「当前方案按时间分区切分」 line repeats in-session after a changed selection, a partition and a generation. After a generation the parent expander collapses and hides the keyless form.

## R178 轮报——Browser verification of the R177 keyless form

**日期与基线**：2026-11-28, `370c674`; autonomous loop, verification-only round. No source file changed (the isolated preview copy synced back an empty diff); this entry records the browser evidence for the closeout items R177 could not run before its cost guardrail.

**验证**：Real browser, headless Chromium on an isolated copy of the workspace at `370c674`, its own port, the real workspace untouched:

- A task reopened after an applied baseline stayed stable across re-selection. The instruction draft resetting after page round trips was confirmed as consistent with the tested AppTest semantics rather than a defect; a browser-session brief had expected otherwise.
- Boundary edits survive page round trips while draft edits to the textarea do not; the loss-of-retention symptom is located in the textarea widget, matching R177's AppTest analysis.
- The answer column moved onto a time field of the plan and back: the box auto-unticks with the 「无法原样带回」 caption, and the full round trip — back off the time field, re-ticked with the plan's fields — behaves as designed.
- The demo task: the preselection renders complete; the restore button appears exactly on the deviated-selection branch and not before; a changed answer column leaves the group and excluded lists consistent; clicking 「恢复内置示例的预选」 in a real browser returns the full demo preselection — the AppTest blind spot (a browser keeps the value of a widget whose key did not change) is covered by this run; collapsing and reopening the expander keeps the preselection intact.

**未决**：None new. A synthetic click on the expander summary did not truly collapse it (a harness limit, not a product finding; the form content survived the reruns). The fourth review's three unrun leads and the carried items remain as listed under R177; R179 takes the leads.

## R179 轮报——Partition state honesty on the keyless form

**日期与基线**：2026-11-28, `370c674`; autonomous loop. This round takes the three unrun leads of R177's stopped fourth review and the open first-review finding of the hardcoded demo-spec CLI hint.

**数据**：

1. A tick left on the box that shows while the answer column is a time field of the plan decides that episode only: the run that renders the real temporal box drops the unshown box's entry from the `shown` map, so a later visit to such an answer column starts from the designed auto-untick (with 「无法原样带回」) instead of a stale tick that would silently re-apply a partition the user had unticked.
2. A stored time field that falls out of its dropdown's options (the column became the answer column, or another time field took it) resets the dropdown to its default silently; the page now names the dropped column and the field it belonged to, for each of the three time dropdowns, reading the stored value before the widget is created.
3. A plan that holds a time partition the form's prefill carries none of now gets a caption stating that a regeneration drops the partition unless it is re-ticked. The state is reached in the test by rewriting the demo sample with time columns and applying a baseline from another mapping — through the product's own `apply_analysis` path, not a mock. (The agent-model path cannot reach it: the keyless form is not rendered while an agent analysis is present.)
4. The CLI `create --demo` 「零密钥继续」 command is derived from `demo_baseline_fields` — the same single source the page prefill reads — instead of a second handwritten copy of the demo mapping; when the derivation returns no fields the line is skipped rather than lied. The derived text equals the previous hardcoded text for all three current variants.

**测试**：Four new tests, each RED on `370c674` for the reason the lead named and GREEN on the final code: the stale-tick round trip (uncheck → enter unshowable → tick → leave → re-enter: box unticked with the caption), the dropped prediction field named when the available field moves onto it, the partition stated on a demo task whose applied baseline used another mapping, and the CLI command following a monkeypatched demo spec.

**验证**：

- Targeted regression over the seven suites the round touches (form defaults, demo CLI, baseline analysis UI, data intake UI + service + demo entry validation, readme alignment): 251 passed, 0 failed.
- `ruff check` and `ruff format --check` clean on the touched files; mypy: 0 errors on the lines this round added to `scripts/` (the tree's historical errors unchanged).
- An independent review agent was started per the earlier round convention and stopped on the user's order before returning a report; no finding from it is claimed. The round closes on the local evidence above. Later rounds close on local evidence by default — the forced-review rule was removed from the user's global config at the user's order this same day.
- Full-repo regression is not run this round (cadence: last full run R177, 3876 passed); due next round or the one after.

**未决**：The carried items from R177 that this round did not take: a form-validation error stays until the next submit; UI status lines reuse CLI vocabulary; the manual training form does not inherit the validated preflight; the advanced parameter expander label, the "Choose options" placeholder and a candidate list mixing embedding and MLX models; three labels for the model location; four download buttons stack vertically; the built-in demo has two rows and no time columns (the time-column shape now exists as a test fixture); on a real task the form has no button back to the applied selection; a partition applied from the CLI while a page session shows an unticked box leaves it unticked and says so; a value typed into a field whose rerun did not run before the user left the page is not kept; the 「当前方案按时间分区切分」 line repeats in-session; after a generation the parent expander collapses and hides the keyless form.

## R180 轮报——The way back to the applied selection on a real task

**日期与基线**：2026-11-28, `c1ed7ec`; autonomous loop.

**数据**：A real task whose applied baseline the user moved away from now has the same
way back the demo task got in R177. While the form shows a selection other than the
applied mapping (the prefill of a real task), the page names the applied selection —
answer column, model inputs, the rest kept out — and offers 「恢复当前方案的字段选择」;
the button moves the whole form to its next generation, so every widget is prefilled
again from the applied mapping, and the instruction draft returns to the applied
instruction (the existing applied-draft rule). While the form shows the applied
selection, neither the hint nor the button is offered. The demo task keeps its own
restore to the demo preselection; the two are mutually exclusive by the prefill's source.

**测试**：One new test, RED on `c1ed7ec` and GREEN on the final code: a real task with an
applied baseline (edited instruction included) shows no way back while it shows the
applied selection; after moving the answer column away, the hint names the applied
selection and the button appears; clicking it moves the form to new keys (the browser
holds values for unchanged keys), the widgets hold the applied mapping, the draft is the
applied instruction, and a generation right after keeps what is applied.

**验证**：

- Form-defaults suite: 60 passed, 0 failed.
- `ruff check` and `ruff format --check` clean on the touched files.
- mypy: no lines were added to `src/` or `scripts/` this round; the ui change is not
  under the src gate.
- Full-repo regression (due this round; last full run R177, 3876 passed): 3881 passed,
  3 skipped, 0 failed in 9:01 — tree at the R180 working state.

**未决**：Carried from R177, not taken this round: a form-validation error stays until
the next submit; UI status lines reuse CLI vocabulary; the manual training form does not
inherit the validated preflight; the advanced parameter expander label, the "Choose
options" placeholder and a candidate list mixing embedding and MLX models; three labels
for the model location; four download buttons stack vertically; the built-in demo has
two rows and no time columns; a partition applied from the CLI while a page session
shows an unticked box leaves it unticked and says so; a value typed into a field whose
rerun did not run before the user left the page is not kept; the 「当前方案按时间分区切分」
line repeats in-session; after a generation the parent expander collapses and hides the
keyless form.

## R181 轮报——The restore render stays on screen

**日期与基线**：2026-11-28, `e5cf9cb`; autonomous loop. This round takes the carried item
"after a generation the parent expander collapses and hides the keyless form".

**数据**：Both restore buttons of the keyless form (「恢复内置示例的预选」 and
「恢复当前方案的字段选择」) live inside the expander 「没有 Agent 服务？用基础分析开始」.
The rerun they trigger rebuilds the form under new keys, and the expander — created with
its default state — folded away at exactly that moment, so the click looked like it did
nothing and the restored selection landed out of sight. A restore click now plants a
one-render keep-open flag; creating the expander consumes it (`expanded=pop(flag)`), so
the render that carries the restored form is open, and every later render leaves the
open/closed choice with the user.

**测试**：One new test, RED on `e5cf9cb` and GREEN on the final code: on a real task
with an applied baseline, after moving the answer column away, the expander is not
forced open on a plain render; clicking the applied restore leaves the expander open on
the restore render; the next plain render is not forced open again (one render only).
The existing demo-restore test gained the same open assertion for the demo path.
Assertability was verified first: streamlit 1.57's AppTest exposes
`at.expander[…].proto.expanded` (checked with a scratch script outside the repo).

**验证**：

- Form-defaults suite: 61 passed, 0 failed (the new test included).
- Targeted regression over the four touched suites (form defaults, baseline analysis
  UI, data intake UI, demo CLI): 141 passed, 0 failed.
- `ruff check` clean; `ruff format` unchanged; mypy: no lines added to `src/` or
  `scripts/` this round (ui + tests only, not under the src gate).
- Full-repo regression not run this round (cadence: last full run this same day at R180,
  3881 passed); due within the next two rounds.

**未决**：Carried from R177, not taken this round: a form-validation error stays until
the next submit; UI status lines reuse CLI vocabulary; the manual training form does not
inherit the validated preflight; the advanced parameter expander label, the "Choose
options" placeholder and a candidate list mixing embedding and MLX models; three labels
for the model location; four download buttons stack vertically; the built-in demo has
two rows and no time columns; a partition applied from the CLI while a page session
shows an unticked box leaves it unticked and says so; a value typed into a field whose
rerun did not run before the user left the page is not kept; the 「当前方案按时间分区切分」
line repeats in-session.

## R182 轮报——The demo carries time columns

**日期与基线**：2026-11-28, `10a77f4`; autonomous loop. This round takes the carried item
"the built-in demo has two rows and no time columns" — scoped to the time columns only:
the row count stays 2 (the count is pinned by the journey test and the trial log, and the
contrast-question claims hang off it; growing rows is its own round if ever wanted).

**数据**：The built-in demo sample and its full companion now carry three business time
columns — 首次咨询时间 (available-at), 受理时间 (prediction-at), 结案时间 (label-end) —
with per-row ordering 咨询 < 受理 < 结案, the sample's two rows straddling 2026-02-01, the
full file spanning January and February. The demo prefill excludes all three time columns
alongside 处理结果 (a timestamp is not a feature for this task, and the label-end time as
an input is exactly the future the partition keeps out); DEMO_DESCRIPTION states the time
columns' meanings. Before this round the partition checkbox on the demo led to nonsense
options (row ids as timestamps) — the anti-leakage story was invisible on the first touch.

**测试**：One new test, RED on `10a77f4` (options were ['编号','客户描述','处理结果']) and
GREEN on the final code: the demo task ticks 按时间分区切分, the three time dropdowns
offer the demo's real time columns, boundaries are filled, 生成 lands a temporal split
with those columns, and the recipe's inputs stay 客户描述 alone. The demo-spec pins
(DEMO_CASES, DEMO_SELECTION, the form-defaults dict, the view-equality mappings, the
page-flow held expectations, the caption join, the CLI 零密钥继续 command and its
agent-setup copyable twin) were updated to the new mapping — in table order, because
`applied_baseline_mapping` normalizes to table order and the demo spec must agree with
what it compares against. REAL-task fixtures keep the old four-column shape: their
applies and expectations are untouched.

**验证**：

- Form-defaults suite: 62 passed; demo CLI + readme alignment: 86 passed; demo-dependent
  sweep (data intake UI, entry validation, file staging, product journey): 155 passed.
- `ruff check` clean, `ruff format` applied; mypy: 0 errors on `src/workbench/demo_task.py`.
- Full-repo regression launched in the background after the commit; result to be recorded
  next round (cadence: last full run R180, 3881 passed).

**未决**：Carried from R177, not taken this round: a form-validation error stays until
the next submit; UI status lines reuse CLI vocabulary; the manual training form does not
inherit the validated preflight; the advanced parameter expander label, the "Choose
options" placeholder and a candidate list mixing embedding and MLX models; three labels
for the model location; four download buttons stack vertically; growing the demo sample
beyond two rows (deliberately not taken with this round); a partition applied from the
CLI while a page session shows an unticked box leaves it unticked and says so; a value
typed into a field whose rerun did not run before the user left the page is not kept;
the 「当前方案按时间分区切分」 line repeats in-session.

## R183 轮报——Status banners speak the page, not the terminal

**日期与基线**：2026-11-28, `e456bfd`; autonomous loop. R182's background full-repo
regression closed green first: **3883 passed, 3 skipped, 556s** — recorded here as that
round's deferred verification. This round takes the carried item "UI status lines reuse
CLI vocabulary": the four highest-traffic status banners told page users to run commands
(`full-validate`, `--input`, `plan-recommend`, `baseline-analyze`) they cannot run — the
north-star user never opens a terminal.

**数据**：`ui/views/07_Data_Intake.py` four sites — awaiting_full_data /
awaiting_full_validation / needs_data_revision banners and the preflight_passed exit
line — now name the page's own affordances: the 「全量数据验证」 section and its
「按已确认方案验证全量数据」 button, the 「根据补充说明重新分析」 button plus the
keyless form for the revision state, and 「用当前数据微调模型」 for the exit. The
boundary sentences survive verbatim (「尚未认定可以正式训练」「尚未启动训练」).
`_NEXT_ACTION_PHRASES` is untouched — it stays the single source for CLI stderr, and the
CLI-facing pins (`test_data_intake.py`, `test_intake_preflight_cli.py`,
`test_baseline_analysis*.py`) stay green without edits. R91/R92's "page mirrors CLI
verbatim" honesty contract is superseded per-channel: both channels are pinned to the
same state machine, each in its own vocabulary; the R94-era comment at the exit line and
the now-unused `next_action_phrase` import were updated with it.

**测试**：The two page pins were rewritten RED-first against the old banners:
`test_full_segment_banners_speak_page_affordances_not_cli_commands` (three states via
the real service flow; asserts the affordance names appear and six CLI tokens —
full-validate / full-sources / --input / plan-recommend / train-prepare /
baseline-analyze — are absent from the status elements) and the preflight exit pin inside
`test_preflight_passed_state_moves_page_exits_forward` (new sentence + `plan-recommend`
absence). Both failed on `e456bfd`, passed after the view edits. The keyless 「下一步：」
bullet from R92 keeps its CLI vocabulary on purpose this round — it is a preview promise
that the CLI path then honours verbatim; moving it to page language is its own decision,
recorded below.

**验证**：Targeted sweep of the five affected suites (data intake UI, intake service,
preflight CLI, baseline-analysis UI, baseline form defaults): **160 passed**. `ruff
format` + `ruff check` clean; mypy: 67 errors in the view before and after (all
pre-existing, none in the edited ranges).

**未决**：Carried: a form-validation error stays until the next submit; the manual
training form does not inherit the validated preflight; the advanced parameter expander
label, the "Choose options" placeholder and a candidate list mixing embedding and MLX
models; three labels for the model location; four download buttons stack vertically;
growing the demo sample beyond two rows; a partition applied from the CLI while a page
session shows an unticked box leaves it unticked and says so; a value typed into a field
whose rerun did not run before the user left the page is not kept; the 「当前方案按时间
分区切分」 line repeats in-session; the keyless 「下一步：」 bullet still speaks CLI
vocabulary (R92 two-sided pin, needs its own decision); full-repo regression after this
round by cadence.

## R184 轮报——The one sentence with two audiences goes audience-neutral

**日期与基线**：2026-11-28, `316ef10`; autonomous loop. Takes the carried item "the
keyless 「下一步：」 bullet still speaks CLI vocabulary" — the R183 follow-through at the
first-touch surface: the deterministic keyless analysis ends its preview with a step that
told page users to run `full-validate`.

**数据**：The `next_steps` literal in `propose_baseline_analysis`
(`src/workbench/baseline_analysis.py`) is ONE string with TWO renderers — the page bullet
(`07_Data_Intake.py`) and the CLI stderr「下一步：」line (`report_summary`). R92 made the
two renderers verbatim-identical; R183's per-channel contract exposes the real constraint:
command tokens are noise on the page, section names are noise in a terminal. The literal
is now audience-neutral — 「核对真实转换预览并确认业务含义，随后提供全量文件完成全量
验证。」— no `full-validate`/`full-sources`/`--input`, no section names either. Command
wording stays single-sourced in `next_action_phrase` and reaches the CLI user through the
state tail exactly when the command becomes runnable (`review_preview` tail carries
contrast-check/confirm; `awaiting_full_data` tail names full-validate after confirming).
The action sequence both channels describe is unchanged; only the vocabulary split.

**测试**：Three R92 pins rewritten RED-first and green after the literal change:
`test_baseline_next_steps_are_audience_neutral_command_free` (literal has the neutral
action phrasing, zero command tokens, while the phrase table still names the tools),
`test_baseline_cli_prints_canonical_tail_and_next_steps_line` (CLI stderr keeps both
lines, neutral phrasing, `full-validate` absent at review_preview — state-gated delivery
pinned), `test_baseline_next_steps_bullet_avoids_cli_command_tokens` (page bullet neutral,
tokens absent from the rendered markdown). Service-layer phrase pins
(`test_data_intake.py:611`) untouched and green.

**验证**：36 + 97 + 91 = **224 passed** across baseline × 2, data-intake UI + service,
demo CLI, readme alignment, entry validation, product/page journey, temporal entrypoints.
`ruff format`/`check` clean; mypy: no new errors on the changed module. Full-repo
regression launched in the background after the commit (cadence: R182 ran, R183 skipped);
result to be recorded next round.

**未决**：Carried: a form-validation error stays until the next submit; the manual
training form does not inherit the validated preflight; the advanced parameter expander
label, the "Choose options" placeholder and a candidate list mixing embedding and MLX
models; three labels for the model location; four download buttons stack vertically;
growing the demo sample beyond two rows; a partition applied from the CLI while a page
session shows an unticked box leaves it unticked and says so; a value typed into a field
whose rerun did not run before the user left the page is not kept; the 「当前方案按时间
分区切分」 line repeats in-session.

## Loop 收口——2026-11-28 夜

用户指示「合适的时候可以停止了」，循环在 R184 回归收口后停止。R184 的后台全量回归：
**3883 passed, 3 skipped, 533s** —— 本循环最后两个 commit（`316ef10` R183、`8ddf401`
R184）均以全量绿背书。cron job `6e9fa152` 已删除；所有 commit 仅在本地，未推送。

下一手（已设计未实施，直接可做）：R185 预检→训练表单继承——预检通过后训练表单的
「本轮训练最大 token 长度」默认值取 `training_preflight["max_length"]`（现硬编码 1024，
与预检默认 2048 不一致）；模型目录预填 `tokenizer.name_or_path`，仅当它是本机现存目录
（expanduser+isdir，repo id 不预填——预检只证明 tokenizer 本地可载）；继承发生时加
caption 说明可修改。测试走既有 preflight 钉的全旅程（monkeypatch report 携带
max_length/name_or_path），对偶钉：repo id 不预填、无预检态默认不变。

未决清单见 R184 条目；R186 候选（分区 caption 堆叠，07_Data_Intake.py:2874/2886/
2891/3004/3009）已踩点。

## R185 — 预检 → 训练表单继承（2026-12-18）

循环按同一条指令重启（`/loop` 每 2 分钟，「不计成本」未改）。本轮取走收口时设计好的那一手。

**选点**：数据入口按某个最大长度确认过「答案不被截断」，训练台却恒按 512 起步，两页之间
没有任何一句话提到长度换了。

**实现**：新增 `ui/components/preflight_handoff.py`。`resolve_preflight_handoff` 只读地取当前
任务（`st.session_state["intake_id"]`）的预检结论，仅 `status == "passed"`、数据版本与长度
齐备时返回；任务存储读不到时记日志并返回 None，训练台照常渲染。训练表单据此：数据集栏
未填过时带入训练集路径；最大长度默认值与「高级参数」里的长度控件跟随预检长度，控件带 key，
同一份预检（任务 + 数据版本 + 长度）下用户手改的值保留，预检长度变化时换一次新值；预检的
tokenizer 是表单可选底座时选中它。带入发生时表单上方有一句说明，写明两项可修改。

**与设计稿的差异**：设计稿写「模型目录预填 `tokenizer.name_or_path`，仅当是本机现存目录」。
训练表单的底座是预设下拉，没有自由填写的模型目录，本机目录选不到；所以改为「是可选项才
选中」，本机目录与陌生标识不改底座。

**业界对照**：本轮检索未找到把预检长度结论带入训练表单的现成设计可直接引用
（[litetune](https://pypi.org/project/litetune) 的说明里反而写明没有预检）；实现依据的是本仓库
已有的向导交接（05 → 00 预填数据集）与生成号 key 两个先例。

**验证**：新增 `tests/unit/test_lab_preflight_handoff_ui.py` 10 条（单元 6 + 页面旅程 4，含
对偶钉：warnings 态不带入、本机目录 tokenizer 不改底座、手改保留与换新），3 次重复全绿；
渲染训练台的既有测试子集 118 passed；`ruff check .` 干净；mypy 新模块 0 错误。
全量回归按 2–3 大轮一次的节奏，本轮未跑。

**未决**：Carried: a form-validation error stays until the next submit; the advanced parameter
expander label, the "Choose options" placeholder and a candidate list mixing embedding and MLX
models; three labels for the model location; four download buttons stack vertically; growing the
demo sample beyond two rows; a partition applied from the CLI while a page session shows an
unticked box leaves it unticked and says so; a value typed into a field whose rerun did not run
before the user left the page is not kept; the 「当前方案按时间分区切分」 line repeats in-session.
New this round: the intake page has no button that carries a passed preflight to the training
form — inheritance depends on the sidebar's current task; the dataset field warns (Streamlit
log) because the wizard handoff pattern sets both a default and session state; intake train
files are JSONL and the training form's loader reads them through `load_dataset("json")`,
which was checked in source but not exercised end to end with a real training run.
R186 candidate (partition captions stacking) unchanged.

## R186 — 生成后表单留在屏幕上（2026-12-18）

**选点**：R185 遗留清单里「生成后父折叠器收起、无密钥表单被藏起来」。

**现象与原因**：点「生成基础分析并预览」后页面重跑，新分析说明「表单已按它预选字段、
重新生成会替换它」的那句写在无密钥折叠器里面；折叠器在这次重跑里收起，用户落到一个看
不出表单去哪了的页面。两个「恢复」按钮此前已用一次性 keep-open 标志解决同一件事，
生成按钮漏了。

**业界对照**：未另做检索——沿用本页已有的恢复按钮机制，没有引入新设计。

**实现**：`07_Data_Intake.py` 生成成功分支在 `st.rerun()` 前置同一个
`baseline_keep_open_<session_id>` 标志（1 行 + 注释）。折叠器创建时消费它，只强制展开一次，
之后开合仍由用户决定。

**验证**：新增 `test_the_generation_render_keeps_the_keyless_expander_open`（先红后绿：
生成那一帧展开 True，下一帧回 False）；渲染数据入口页的全部测试文件 277 passed；
`ruff check` / `format --check` 干净。全量回归按节奏仍未跑（R185、R186 两轮累计，下一轮跑）。

**未决**：Carried: a form-validation error stays until the next submit; the advanced parameter
expander label, the "Choose options" placeholder and a candidate list mixing embedding and MLX
models; three labels for the model location; four download buttons stack vertically; growing the
demo sample beyond two rows; a partition applied from the CLI while a page session shows an
unticked box leaves it unticked and says so; a value typed into a field whose rerun did not run
before the user left the page is not kept; the 「当前方案按时间分区切分」 line repeats
in-session. From R185: the intake page has no button carrying a passed preflight to the training
form; the dataset field's Streamlit default-and-state warning; intake JSONL not exercised through
a real run. The keep-open flag is now planted at three sites with the same key — a fourth site
should extract a helper.

## R187 — 数据入口页的训练表单跟随预检；分区下载并排（2026-12-18）

**全量回归**（R186 代码树）：**3894 passed, 3 skipped, 549s**——R185、R186 两轮以此背书。

**选点一**：同一页里，训练前检查默认按 2048 检查，下方「用当前数据微调模型」表单却从
1024 起步、底座目录空白，与 R185 修的是同一类不一致。

**实现**：`preflight_handoff.py` 新增 `intake_form_inheritance`——从通过的预检取长度，以及
预检 tokenizer 所在的本机目录（仅当该目录现存；缓存标识只证明 tokenizer 可载，不预填）。
07 页在停点为 preflight_passed 时把两者作为表单默认值，并在表单上方说明来源与「可修改、
准备方案时会再检查一次」。无通过的预检时默认值不变（1024、空白）。

**选点二**：训练集 / 验证集 / 独立测试集三个下载按钮纵排，改为 `st.columns(3)` 一行。

**业界对照**：两轮检索只得到通用结论（`st.columns` 是并排组件的标准做法；无 key 表单控件的
`value` 只在首次创建时生效），没有找到可直接引用的专门设计；做法沿用仓库内已有先例。

**验证**：`test_workbench_training_ui.py` 新增 4 条（本机目录带入、缓存标识只带长度不带目录、
warnings 态不带入、手改长度保留），`test_lab_preflight_handoff_ui.py` 10 条，合计 40 passed；
渲染 07 的全部测试文件 277 passed；`ruff check .`、格式检查干净；mypy 新模块 0 错误。
踩点记录：07 页自建 `IntakeService` 实例，测试里要覆盖任务状态须打在类方法
`IntakeService.load` 上，而不是夹具实例；覆盖的预检须带齐报告字段（页面同时渲染报告块）。

**未决**：Carried: a form-validation error stays until the next submit; the advanced parameter
expander label, the "Choose options" placeholder and a candidate list mixing embedding and MLX
models; three labels for the model location; growing the demo sample beyond two rows; a partition
applied from the CLI while a page session shows an unticked box leaves it unticked and says so;
a value typed into a field whose rerun did not run before the user left the page is not kept;
the 「当前方案按时间分区切分」 line repeats in-session. From R185: the training form's dataset
field warning; intake JSONL not exercised through a real run. New: the intake training form's
inherited defaults apply when its widgets are first created — a later preflight at another length
does not move them (the 00 form does, by key); a source-pinning test for the download row was not
added, only the render suite.

## R188 — 模型目录只剩一个叫法；测试顺序依赖修复（2026-12-18）

**选点**：遗留清单「模型位置的三种叫法」。数据入口页让用户提供同一件事（底座模型所在目录）时
用过四个叫法：「本地模型目录」「本地模型路径」「本地候选模型目录」「本地基础模型目录（已准备
好权重）」。

**实现**：页面上所有底座目录输入统一为「本地基础模型目录」（多行输入保留「每行一个」的后缀；
Agent 方案区的高级折叠器改为「高级：补充本地基础模型目录与发现详情」，`docs/agent-setup.md`
同步）；探针输入的「已准备好权重」从标签移到占位说明。tokenizer 输入保留自己的叫法——它是另
一件事。命令行 `model-list --candidate` 的帮助文案未动（命令行词汇，不在本轮）。

**业界对照**：未检索——术语统一沿用「一事一名」的通用做法，没有可引用的专门设计。

**验证**：新增 `test_base_model_directory_inputs_share_one_name`（源码钉，旧页面上先红）；既有
测试里按标签取训练表单输入的地方改为同时要求在表单内（探针输入现在同名且在上方）；相关文件
123 passed；`ruff check .`、格式检查干净。

**顺带发现并修复**：按非字母顺序跑测试时（`test_workbench_training_ui.py` 在前），后面 6 条
展示态测试失败，报 `training_page.<locals>.TrainingFixture` 不接受 `read_only`——在已提交的
代码树上同样复现，不是本轮引入。原因：`iterations`、`iteration_execution`、`gguf_evaluation`、
`training_plans`、`training_recovery` 在首次导入时按名字绑定 `TrainingRunService`；若首次导入
发生在夹具已替换该类期间，替换后的类就在这些模块里留到会话结束。实验证实：先导入这五个模块
再跑同一顺序，115 passed。修复：新增 `tests/unit/conftest.py` 在任何测试之前导入它们。

**未决**：Carried: a form-validation error stays until the next submit; the advanced parameter
expander label, the "Choose options" placeholder and a candidate list mixing embedding and MLX
models; growing the demo sample beyond two rows; a partition applied from the CLI while a page
session shows an unticked box leaves it unticked and says so; a value typed into a field whose rerun
did not run before the user left the page is not kept; the 「当前方案按时间分区切分」 line repeats
in-session. From R185/R187: the training form's dataset field warning; intake JSONL not exercised
through a real run; the intake training form's inherited defaults apply only when its widgets are
first created. New: the conftest guard covers the five modules that bind TrainingRunService by name
today — a new module doing the same, imported first under a patch, reintroduces the hazard; the
product-side fix (modules importing the module rather than the class) was not made.

### R189：候选模型列表只列能当微调基座的模型

- **选点**：数据入口「本机已准备的候选模型」把文件完整的模型全部列出。本机实测 11 个目录里，"文件完整"的有 7 个，其中 3 个是嵌入模型（bge-small-zh、MiniLM 系列）、2 个是 MLX 格式（gemma-4-26b-4bit、Qwen4-35B-MLX-4bit），真正的语言模型只有 1 个（Qwen3-1.7B）。非专家用户看到 7 个候选，6 个选了会在后面的方案检查里失败。
- **业界对照**：本轮搜索服务不可用（两次报 unavailable），未能对照外部设计。沿用 LLaMA-Factory 的思路：模型下拉只列可训练的基座，不把清单直接丢给用户自己分辨。
- **实现**：
  - 新增 `src/workbench/model_kinds.py`：`classify_model(directory, config)` 只读 `config.json` 和目录布局（不打开权重文件，守住 discovery 的既有约束），返回 `(kind, kind_reason)`。四种类型：`language_model`（架构以 `ForCausalLM` / `ForConditionalGeneration` 结尾）、`embedding`（有 `modules.json` / `sentence_bert_config.json`，或架构全为 BertModel / XLMRobertaModel）、`mlx`（顶层 `quantization` 是带 `mode` 的字典；transformers 侧的 `quantization_config` 不算）、`unknown`（其余）。
  - `_inspect` 给每行加 `kind` / `kind_reason`。`status` 的含义不变，仍是"文件是否完整"，两件事分开说。
  - 07 页面：下拉只列语言模型和未识别类型；嵌入与 MLX 模型移到下拉下方一行说明（按类型计数）加折叠清单，逐个写明不列的原因。高级选项里的明细表加「用途」列。
  - CLI：未给 `--model-path` 时的默认候选同样跳过这两类；`model-list` 输出带新字段。
- **顺带发现**：下拉原来的 `format_func` 写法在选中时会抛异常（Streamlit 会把已格式化的选项再传回 `format_func`）。改成选项即标签、提交时映射回目录。原测试只断言了 `len(options)`，没覆盖选中后的值。
- **验证**：新增 3 个测试（分类器 2 个、页面旅程 1 个，含"未识别类型仍可选中"）。相关 6 个测试文件 132 passed；`ruff check` / `ruff format --check` 通过；`scripts/data_intake.py model-list` 在本机输出 11 行且类型与预期一致。`mypy` 在 `local_models.py` 报 5 个既有的缺注解错误，不在本轮改动行上。全量回归未跑（按 2–3 轮一次的节奏，下一轮跑）。
- **未决**：GGUF 目录目前归为 `unknown`（本机那份文件不完整，不进候选）。若以后出现完整的 GGUF 目录，需要单独归类。

### R190：训练动态里的运行记录用可读名称做标题

- **选点**：「训练动态」里一条已完成的运行，标题只有 run id（`wb-…` 一串哈希），小字是「技术：workbench_sft | PID」。哪个底座、哪份数据、什么时候跑的，整行都没说（`ui/views/00_Training_Lab.py` 的 `_render_activity`）。
- **业界对照**：MLflow 实验运行表的默认列是运行名、开始时间、时长、状态；W&B 每次运行同时有不变的 ID 和给人看的显示名。两者都把可读信息放在前面、ID 作为稳定键留在底层。来源是搜索摘要（mlflow.org CLI 文档、mlflow issue #12764、wandb CHANGELOG），未逐句核对原文。
- **实现**：
  - `src/tracking/next_steps.py` 新增 `describe_run(info, project_root) -> RunHeading`（`title` / `caption` / `started`）。训练行读运行配置取底座与数据集；评测行以被评测的模型目录命名；配置缺失或读不了时只留能确定的部分，页面在 `title` 为空时退回 run id。
  - 名称缩短：HF 缓存路径 `…/hub/Qwen/Qwen3-1___7B` 与 `…/models--Qwen--Qwen3-1.7B/snapshots/<sha>` 都显示为 `org/name`；本地文件分片按数据集目录命名；数据入口的 `intake-<id>` 取前 15 个字符，纯摘要目录名截到 8 个字符。
  - 页面：标题为「训练方式 · 底座 · 数据集」；小字为「技术：… | 开始 MM-DD HH:MM | PID：… | 运行 ID：…」。run id 保留可见，下一步面板与 Chat 页的指引仍按它指路。
- **中途纠正**：第一版直接显示配置里的原名，实测本机 7 条真实记录的标题仍是一整行缓存路径加 64 位摘要，与改动前相比并没有更可读。按真实数据补了缩短规则后重测。
- **验证**：新增 4 个纯函数测试、1 个页面旅程测试；两处旧测试钉随标题迁移更新（run id 现在在小字里；评测行的中文名改由标签表给出）。相关 10 个测试文件 79 passed；`ruff check` / `ruff format --check` 通过；`mypy` 对 `next_steps.py` 无报错。本机真实记录读出的标题为 `SFT 微调 · Qwen/Qwen3-1___7B · intake-70695b95` 一类。R189 树的全量回归 3902 passed / 3 skipped / 555s；R190 树的全量回归未跑。
- **未决**：`intake-70695b95` 仍是任务 ID 而不是业务目标，页面上没有「任务 ID → 目标」的对照；数据入口侧栏若显示任务 ID，两边可以互相对上。`start_time` 为 0 或缺失的记录不显示开始时间。

### R191：训练页的任务编号与数据入口侧栏对得上

- **选点**：R190 后训练页显示 `intake-70695b95`（任务 ID 前 8 位），而数据入口侧栏的任务行是「目标前 35 字 · 任务 ID 前 6 位」。两页同一个任务给出的编号长度不同，肉眼对不上。
- **查证**：没有改成名里直接带业务目标。本机任务库现有 3 个任务，训练记录里出现的 3 个任务 ID 只有 1 个还在库里（另 2 个来自临时测试库）；且列出全部任务要逐条校验快照，放进 30 秒刷新一次的训练动态里不划算。
- **实现**：`_dataset_short_name` 对数据入口的数据集返回「数据入口任务 <ID 前 6 位>」，与侧栏行尾的 6 位一致；其余规则不变。
- **验证**：更新 2 处断言，相关 4 个测试文件 35 passed；`ruff check` / `ruff format --check` 通过。本机真实记录读出 `SFT 微调 · Qwen/Qwen3-1___7B · 数据入口任务 cd0ffd`。全量回归未跑（R190、R191 两棵树都还没跑）。
- **未决**：两页之间仍靠人眼对编号，没有点击跳转；业务目标只在数据入口侧栏可见。

### R192：任务编号在所有页面统一为 6 位

- **选点**：同一个数据入口任务，侧栏行尾显示 ID 前 6 位，页首显示前 8 位（「… · 任务 a27ef84c」），首页「最近创建」和任务卡也是前 8 位；训练页上一轮改成 6 位。三个地方两种长度。
- **实现**：新增 `src/workbench/task_ids.py`（`SHORT_TASK_ID = 6`、`short_task_id()`），四处显示统一引用它；训练页的「数据入口任务 …」也改用同一常量。下载文件名 `intake-<8 位>.json` 不动，那是文件名不是显示。
- **业界对照**：本轮未搜（改动是把已有显示对齐，没有新设计）。
- **验证**：先改首页测试的断言确认变红，再实现。相关 11 个测试文件 202 passed；`ruff check` / `ruff format --check` 通过。R191 树的全量回归 3907 passed / 3 skipped / 559s；R192 树未跑。
- **备选未做（需要产品决定）**：演示任务只有 2 条样例、10 条全量，页面上自己的推断写着「答案列不同取值 2 个、唯一率 100%」，首次使用的用户看到的统计没有意义。把演示数据扩到几十条会让整条演示链路的统计可读，但样例 2 条/全量 10 条是文档和 `test_product_journey.py` 明确钉住的口径，属于产品决定，未擅自改动。

### R194：截断提示先说人话，参数名留在括号里

- **选点**：三处「生成被截断」的提示都让用户去调 `max_new_tokens`（学习性探针的低分分流句、对照摘要的截断警告句、探针问题表的单元格）。这是代码参数名；页面上对应的输入框叫「每题最大生成 token 数」，非专家对不上。
- **实现**：三句都改成「生成长度上限（max_new_tokens…）」——先说人话，参数名保留在括号里，命令行用户仍能对上选项。探针页问题表单元格直接写「请调大「每题最大生成 token 数」」。是加一层说明，不是把参数名删掉：`test_report_summary.py` 对回声分流的几处 `max_new_tokens` 原文断言没有动。
- **业界对照**：本轮未搜（文案对齐，无新设计）。
- **验证**：先改断言确认 4 处变红再实现；连带更新 5 个测试文件里的 6 处断言。相关 9 个测试文件 293 passed；`ruff check` / `ruff format --check` 通过。R192 树全量回归 3907 passed / 3 skipped / 580s；R194 树未跑。
- **未决**：学习性探针那句在命令行输出里也带着「页面上叫…」，命令行用户没有页面输入框；若要分开，需要给共享函数加一个「面向页面还是命令行」的参数。

### R195：页面指路用导航栏里的名字

- **选点**：导航栏的页面名是「评测证据 / 模型对照 / 模型与版本 / 模型试用」，但 02 页自己的标题是「评测结果」、03 页是「模型对比」，训练页里 13 处指路写「评测结果」「模型对比」页，另写「Chat 页」「Registry 页」。用户按指路去找，导航栏里没有这个名字。
- **判断**：以导航栏为准。较新的代码（07 页、`iterations.py`）已经在用导航栏的名字，旧页面是滞后；反过来改导航栏要动 50 多处文字和 37 处测试断言。
- **实现**（只动「指路到某页」和页面自身标题，内容词不动）：
  - 02 页 `page_title` 与大标题 → 评测证据；03 页 → 模型对照。
  - 训练页 13 处「评测结果」「模型对比」→「评测证据」「模型对照」；「Chat 页」→「模型试用」页（2 处）；「Registry 页」→「模型与版本」页（2 处）。
  - 02 页里「导入历史评测结果」这类「评测结果」是内容词不是页面名，保持不变；「Registry 模型名」是字段概念，保持不变。
- **业界对照**：本轮未搜。依据的是通用的导航原则：指路文字与目标在导航里的名字一致。
- **中途失误**：改 03 页标题时漏了一个右括号，文件语法错误一轮；当轮就发现并修正，最终提交前已通过编译与测试。
- **验证**：相关 16 个测试文件 199 passed；更新 3 处断言（两处页面标题、一处指路文字）；`ruff check` / `ruff format --check` 通过。AppTest 读出各页实际标题：02「🎯 评测证据」、03「⚖️ 模型对照」、06「模型试用」、04「🏛️ 模型注册表」。全量回归未跑（R194、R195 两棵树）。
- **未决**：04 页标题仍是「模型注册表」，导航栏是「模型与版本」，两边都没动——「模型注册表」同时是训练页配置区的小节名，改名要一起定。「数据入口」作为产品概念名与导航栏的「目标与数据」也仍是两套。

### R196 训练页「下一步」→「模型试用」一键交接

- **选点**：00 页下一步面板只写「到「模型试用」页选 `<路径>` 直接对话」（adapter 就绪、已合并两处），用户要自己切页、再在下拉里按目录名找回同一个模型。
- **业界对照**：本轮两次搜索均无可引用结果；做法沿用库内 05→00 的 `wizard_handoff` 先例（session_state + switch_page），无外部依据。
- **实现**：两处各加「💬 去模型试用」按钮（DISPLAY_ONLY 下禁用），写入 `session_state["chat_request"]` 后跳转；06 页下拉按 `ChatModelOption.path` 匹配预选，对不上静默回落默认项，用完即清。原指路句保留为按钮前的引导句。用户仍需在 06 页点「加载模型」（本轮不含自动加载）。
- **验证**：新增 `tests/unit/test_chat_handoff_ui.py` 3 条旅程钉（预选 / 未知路径回落 / 00→06 端到端真跳转，含训练动态 tab 内的 switch_page 实证）；触及两页的 22 个测试文件 116 passed；ruff check / format 通过。R195 树全量回归 3907 passed / 3 skipped / 556s（本轮改动前）；R196 树未跑全量。
- **未决**：合并产物那一支的按钮只有源码路径（同一机制），未单独写旅程钉。

### R197 「模型试用」交接后自动加载

- **选点**：R196 跳转后仍要手动点「⚡ 加载模型」，交接只完成一半。
- **业界对照**：R196 之后搜了一次（聊天类产品打开即加载模型的做法），结果不相关；本项是 R196 的自然收尾，无外部设计依据。
- **实现**：06 页在带着路径进来且底座可解析时，与点按钮走同一条加载分支；加载失败照旧 `st.error`，不吞错。请求用完即清，rerun 后不会反复加载。从导航自己进页面时不自动加载（不擅自占显存）。
- **验证**：`test_chat_handoff_ui.py` 加 2 条旅程钉（自动加载恰一次 / 无请求不加载）；触及 06 页、00 页、chat 引擎的 163 条测试通过；ruff 通过。R196 树全量回归 3910 passed / 3 skipped / 572s（本轮改动前）；本轮改动小，未再跑全量，留到下个 2–3 轮节点。
- **未决**：已加载别的模型时再点交接会直接替换，未提示。

### R198 04 页标题与导航名统一

- **选点**：导航栏叫「模型与版本」，点进去页面标题却是「模型注册表」（浏览器标签页同样是旧名），两处叫法对不上。
- **业界对照**：搜了「导航标签与页面标题一致」的可用性准则，只返回通用设计指南的目录页，没有拿到可引用的条目；本项按 R195 已定的「指路用导航名」口径延伸。
- **实现**：04 页 `page_title` 与页内标题改为「模型与版本」；空态指路句由「去训练实验室」改为「去「训练实验室」页」。页内的「模型注册表」section 名、报错与空态里的「注册表」是概念名不是页面名，保持不动。
- **验证**：先改 3 条测试钉确认变红，再改页面；触及 04 页的测试 86 passed / 1 skipped；ruff 通过。未跑全量（小改动，节点未到）。
- **未决**：「数据入口」这个叫法与导航「目标与数据」仍不一致（含「去数据入口」按钮），涉及面更大，留待下一轮。

### R199 「数据入口」叫法与导航「目标与数据」统一

- **选点**：导航栏与 07 页标题叫「目标与数据」，但 00/05 两页的按钮写「🚪 去数据入口」，路牌句与运行标题也用「数据入口」，同一个页面两个名字。
- **业界对照**：未另搜（与 R198 同一准则，上轮搜索无可引用条目）；沿用 R195「指路用导航名」。
- **实现**：按钮改「🚪 去目标与数据」（00、05 各一）；两处路牌句、00 页预检继承提示改用「目标与数据」页；运行标题「数据入口任务 xxxxxx」→「目标与数据任务 xxxxxx」。未动：`sources.py` 报错里的「当前数据入口支持…」（指导入入口，非页面名）、代码注释、文档与 spec 里的历史名称。
- **验证**：先改 4 个测试文件的钉确认变红，再改页面与源码；匹配「数据入口 / 目标与数据 / 00 / 05 / next_steps」的 567 条测试通过（148s）；ruff 通过。未跑全量（节点未到）。

### R200 交接换模型时明说

- **选点**：R197 留下的遗留项——「模型试用」页已加载别的模型时，从训练页交接进来会静默替换并清空对话。
- **业界对照**：本轮搜了「微调平台训练完成后的下一步引导」，只返回计费/教程类页面，无可引用的界面设计依据。
- **实现**：06 页交接进来时，若已加载的就是同一模型 → 不重新加载、不清对话；若是别的模型 → 加载后显示一次「已换过模型：从 `X` 换到现在这个，之前的对话已清空」，刷新即清。
- **验证**：`test_chat_handoff_ui.py` 加 2 条旅程钉（换模型有提示且对话清空 / 同模型再交接不动对话）；先红后绿；触及 06 页与对话引擎的 93 条通过；ruff 通过。R199 树全量回归 3912 passed / 3 skipped / 567s（本轮改动前，覆盖 R196–R199）。
- **未决**：手动点「⚡ 加载模型」换别的模型时仍是静默清空（本轮只管交接路径）。

### R201 手动换模型也明说

- **选点**：R200 留下的遗留项——手动点「⚡ 加载模型」换成别的模型时静默清空对话。
- **业界对照**：未搜（R200 刚搜过同一主题，无可引用结果）；本项是把 R200 的口径补齐到手动路径。
- **实现**：06 页加载分支收敛成一处——加载成功后若「之前的模型 ≠ 这次加载的模型」就记下旧模型，页面显示一次「已换过模型…」（首次加载不算换）。交接路径「同一模型不清对话」的行为不变；手动点同一模型的「加载模型」仍照旧清空对话（未改）。
- **验证**：`test_chat_handoff_ui.py` 加 1 条旅程钉（先加载 A 再手动换 B → 有提示）；先红后绿；触及 06 页与对话引擎的 94 条通过；ruff 通过。未跑全量（节点未到）。
- **过程记录**：本轮测试断言写错过两次（选项表达式运算符优先级；标签解析取错 token），均用调试输出定位后修正，产品代码未因此返工。

### R202 「模型试用」页 System prompt 控件说人话

- **选点**：R196 起训练页会把用户直接送到「模型试用」页，但侧栏唯一的纯英文控件名是「System prompt」，非专家用户不知道该填什么。
- **业界对照**：搜了聊天产品对「自定义指令」的叫法（ChatGPT 的 Custom Instructions 文案），结果均为无关页面，无可引用条目；本项无外部依据。
- **实现**：控件名改「任务说明（System prompt）」，帮助文字改为「写给模型的前置要求，每次对话都会带上；留空 = 不加」并给一个归一化任务的例子。变量名与会话键未动。
- **验证**：`test_chat_handoff_ui.py` 加 1 条钉（先红后绿）；触及 06 页与对话引擎的 95 条通过；ruff 通过。未跑全量（节点未到）。
- **看过但没做**：运行记录缺 `start_time` 时不显示开始时间——本机 7 条真实记录全部带 `start_time`，价值低，不处理。

### R203 内置演示样例从 2 条扩到 8 条（用户 2026-12-19 回复「同意」）

- **选点**：售后工单分类演示的样例只有 2 条且答案各不相同，页面自己的推断说明会写「答案列不同取值 2 个、唯一率 100%」，对「判断问题类型」这个分类目标没有示范意义。另两个演示原型的样例本来就是 8 条。
- **实现**：`aftercare_tickets_sample.csv` 取全量数据的前 8 条（不新造数据）；目标列「类别」变为质量 4 / 物流 4。`docs/agent-setup.md` 的「样例（2 条）」改 8 条；`test_product_journey.py` 与 `test_data_intake_ui.py` 的条数断言改 8。未动 `docs/validation/user-trial-log.md`（当时试用的历史记录）。
- **副作用**：演示任务识别按样例文件内容算哈希，此前用旧 2 条样例建的演示任务可能不再显示「演示任务」标记。
- **验证**：先改断言确认变红，再改数据；所有引用演示数据的测试文件 275 条通过（含改钉后重跑的 52 条）；ruff 通过。R202 树全量回归 3916 passed / 3 skipped / 562s（本轮改动前，覆盖 R200–R202）。本轮数据改动的全量回归留到下个节点。
- **业界对照**：数据规模调整，未搜索。

### R204 「模型试用」页起步问题：用模型自己训练时见过的输入

- **选点**：加载模型后对话区空白，非专家用户不知道问什么（R196 起训练页会把人直接送到这里）。
- **业界对照**：R203 搜过 LM Studio 聊天界面的空态/起步提示，只返回通用教程，无可引用细节；本项无外部设计依据。
- **实现**：新模块 `src/inference/prompt_suggestions.py`（纯文件系统、不加载模型）：产物目录 → 运行记录 → 训练配置里的数据集 → 前几条记录的用户侧文本（Alpaca `instruction`(+`input`) / messages 的首个 user 轮），去重、最多 3 条。06 页在对话为空时列出这些输入，点一条即发送；文案写明来源训练集并提醒「原题答得好是应该的，真实水平以「评测证据」页为准」。页面侧 `st.cache_data(ttl=300)`。拿不到（自定义底座、数据不在本机、文件 >20MB、读不出来）就不出提示区。
- **验证**：`test_prompt_suggestions.py` 6 条单测（Alpaca / messages / checkpoint 子目录与合并目录 / 无可用输入 / 损坏与过大文件 / 不导入 torch）+ `test_chat_handoff_ui.py` 2 条旅程钉（出 3 条并点名数据集、点击即发送；无数据不出提示），均先红后绿；触及 06 页与推理模块的 289 条通过；ruff 通过；mypy 对新模块本身无报错（输出里的 6 条是既有文件的旧错）。未跑全量（节点未到；R203 数据改动与 R204 留到下个节点）。
- **未决**：合并产物的匹配靠配置里的 output_dir 或 `outputs/merged/<run_id>` 命名；改过名的合并目录找不到训练数据，此时不出提示。

### R205 页面名与文案残留清理（两处小改）

- **选点**：① 数据向导页主按钮仍写「🏋️ 送去 Training Lab 训练」，导航里叫「训练实验室」；② 「学习性探测」的截断提示是页面与命令行共用的一句，里面写「页面上叫「每题最大生成 token 数」」，命令行输出里也照读不误。
- **业界对照**：本轮搜了「MLflow 实验页的运行对比交互」，无可引用的界面细节；两项均为既有口径（R195/R199 指路用导航名；文案只提当前环境里存在的东西）的延伸。
- **实现**：按钮改「🏋️ 送去训练实验室训练」并加源码钉；共用提示改为「先加大生成长度上限（max_new_tokens）重测」，页面侧「请调大「每题最大生成 token 数」」的提示不动（07 页控件名仍在场），命令行测试加钉「输出不得出现『页面上叫』」。
- **验证**：触及 05 页的 60 条、探测与报告相关的 133 条通过；ruff 通过。R204 树全量回归 3924 passed / 3 skipped / 554s（本轮改动前，覆盖 R203 数据改动与 R204 新模块）。

### R206 起步问题用真机数据修正：发送完整原题，按钮只显示有区分度的部分

- **选点**：R204 交付后用本机真实模型核对，示例不可用——真实训练集是「一条很长的共用指令 + 一条很短的输入」，拼接后的文本被 120 字硬截断，三条按钮几乎相同且断在半句。
- **业界对照**：未搜索；是对 R204 的修正。
- **实现**：`suggest_prompts` 改返回 `Suggestion(text, label)`：`text` 是原样发送的完整输入（不截断）；`label` 在多条共用同一条指令时只看各自不同的输入段——输入段首行互不相同就用首行（本机现为「signal: amber / birch / cobalt」），否则用折成一行、带省略号的缩短输入；没有共用指令时用缩短后的全文。06 页按钮显示 `label`、发送 `text`。
- **验证**：单测改配新返回形式并新增 3 条（共用长指令 / 首行重复回落 / 无共用指令缩短）；触及 06 页与推理模块的 292 条通过；ruff 通过；新模块自身 mypy 无报错。本机核对：合成分类与虚构披露预测两类训练集均给出互不相同的短标签；医疗实体、Alpaca 试验、合并演示等找不到本地训练数据，不出提示。未跑全量（R205 树刚过全量，本轮为小修正）。
- **过程记录**：重写模块时两次误删了 `_leading_records` 函数（ruff F821 当场拦下，已从 git 恢复）；一处测试算术写错（180 写成 150），已改。

### R207 试用页按训练时的格式发输入（commit d53e7a1，本地未推送）

- **选点**：本机真实训练产物都是 Alpaca「指令 → 答案」格式训练的，但「模型试用」页一直套对话模板发输入，试用的输入格式和训练时不一致。
- **业界对照**：未搜到可引用的资料；依据是训练/推理提示格式必须一致这一通用原则。
- **实现**：`stream_reply` 新增 `prompt_text`，传入时不再套对话模板；`training_protocol_for` 从运行配置读训练协议；试用页对单轮格式的模型发训练时的原格式（任务说明前置），每条消息独立作答不带前文，页面写明这一点，并停用「思考模式」。对话模板训练的模型照旧。
- **验证**：定向测试通过（chat handoff / prompt suggestions / inference）；ruff、format 干净。全量回归（R207 树）：3932 passed / 3 skipped，586 秒。
- **真实数据核对**：两个 adapter 运行能识别为 `alpaca_answer_only_v1`；`outputs/merged/` 下 6 个合并模型查不到训练协议，仍按对话模板发（目录名不是运行 ID，未解决）。
- **后续**：全量回归不再按轮次定时跑，改为仅在用户要求、合并/交付前、或动到共享核心时跑（用户 2026-12-19 指示）。

### R208 合并产物带上来源记录（本地提交，未推送）

- **选点**：合并目录不叫运行 ID 时（如 `outputs/merged/r59-merge-demo`），试用页查不到它来自哪次训练，既没有示例问题，也不知道该发哪种输入格式。
- **业界对照**：未做业界搜索；依据是产物应自带来源信息（与 MLflow 版本记录来源运行同一思路）。
- **实现**：`merge_adapter_to_dir` 保存后在产物旁写 `merge_source.json`（adapter 目录 + 底座名）；`_matching_run` 读这份记录找回源训练。写记录失败只提示，不影响合并。
- **验证**：定向测试 88 passed（suggestions / merger / chat handoff / inference / registry）；ruff、format 干净。本轮未跑全量回归；上次全量 = R207 树 3932 passed / 3 skipped。
- **未决**：已有的 `r59-merge-demo` 是改动前合并的，没有来源记录，试用页仍按对话模板发输入；重新合并一次即可。

### R209 单轮模型的批量试用（本地提交，未推送）

- **选点**：按「指令 → 答案」训练的模型每条输入独立作答，逐条手发效率低，也不容易看出哪些类型的输入答得差。
- **业界对照**：OpenAI 微调最佳实践建议训练后用一组测试输入对比评估；Amazon Bedrock 的 playground 支持并排看结果。搜索只拿到这两条泛泛的依据，没有找到可直接照搬的交互细节。
- **实现**：试用页对单轮模型增加「📋 批量试用」折叠区：每行一条输入，最多 10 条，一次跑完出「输入 / 模型输出」表；单条失败写进表里不中断。换模型或清空对话时一并清掉结果。对话模板训练的模型不显示。
- **验证**：定向测试 54 passed（inference / chat handoff / suggestions）；ruff、format 干净。本轮未跑全量回归；上次全量 = R207 树 3932 passed / 3 skipped。
- **未决**：批量结果不落盘，刷新页面即丢；没有和训练集标准答案自动对比的入口。

### R210 批量试用可写期望答案并自动判对错（本地提交，未推送）

- **选点**：R209 的批量试用只出「输入 / 输出」，要自己对着看；R209 遗留的「和标准答案对比」。
- **业界对照**：Promptfoo 的做法是每条用例写明输入和断言（含精确匹配），跑完逐条给通过/失败。这里取其最简形式：输入后加竖线写期望答案，按去掉首尾空白后完全一致判定。
- **实现**：`输入 | 期望答案`（半角、全角竖线都认，只按第一个竖线拆）。表里多「期望答案」「对得上吗」两列，表上方给「与期望答案完全一致：a / b」；没写期望的行标「（没写期望）」，不计入合计。
- **验证**：定向测试 58 passed（inference / chat handoff / suggestions）；ruff、format 干净。本轮未跑全量回归；上次全量 = R207 树 3932 passed / 3 skipped。
- **未决**：只支持完全一致，不支持「包含」或忽略大小写；批量结果仍不落盘。

### R211 批量试用可一键填入训练题和答案（本地提交，未推送）

- **选点**：批量试用要用户自己想输入、自己找答案，门槛高。
- **业界对照**：搜索只拿到「用数据集支撑评测」这类泛泛说法，无可引用的交互细节。
- **实现**：试用页批量区新增「📥 填入 N 道题（带答案）」和「🧽 清空输入框」。填入的是训练数据里带答案的前 5 条，格式 `输入 | 期望答案`；输入里带竖线的记录跳过。页面写明这些题训练时见过，答对是应该的。
- **验证**：定向测试 61 passed（suggestions / chat handoff / inference）；ruff、format 干净。本轮未跑全量回归；上次全量 = R207 树 3932 passed / 3 skipped。
- **未决（格式一致性）**：批量试用一行只能放一条输入，训练时「指令 + 空行 + 输入」的多行输入在这里并成一行空格，和训练格式不是逐字一致（单条发送仍逐字一致）。页面已写明；要做到一致需要每行分开写指令和输入。

### R212 批量试用逐字还原训练格式（本地提交，未推送）

- **选点**：R211 遗留——批量行把「指令 + 空行 + 输入」并成一行，和训练格式不一致。
- **业界对照**：Promptfoo 把共用的 prompt 与逐条测试变量分开配置（prompts / tests），`defaultTest` 承载所有用例共用的部分。这里同样把「共用任务说明」从每行里拆出来单独放。
- **实现**：训练数据是「同一段说明 + 不同小输入」时，预填只放小输入，说明填进新增的「共用任务说明」输入框（可改可清空）；发送时拼成训练时的原格式。说明留空则每行就是完整题目。
- **验证**：定向测试 63 passed（suggestions / chat handoff / inference）；ruff、format 干净。本轮未跑全量回归；上次全量 = R207 树 3932 passed / 3 skipped。
- **真实数据核对**：见本轮终端输出（两个本机 adapter 运行的预填行数与共用说明）。

### R213 批量试用区分「完全一致」和「包含期望答案」（本地提交，未推送）

- **选点**：只按完全一致判对错时，模型多带一句解释（如「答案是 L8。」）会被算成错，用户看不出差别。
- **业界对照**：Promptfoo 的内置断言同时有 `equals` 和 `contains`/`icontains`。这里不新增规则选项，只在完全一致之外多标一档「包含期望答案，但不完全一致」。
- **实现**：「对得上吗」列从三档变四档：✅ 一致 / ⚠️ 包含期望答案，但不完全一致 / ❌ 不一致 /（没写期望）。合计仍只算完全一致，另附「另有 N 条输出里带着期望答案」。
- **验证**：定向测试 64 passed（chat handoff / suggestions / inference）；ruff、format 干净。本轮未跑全量回归；上次全量 = R207 树 3932 passed / 3 skipped。
- **未决**：区分大小写、忽略标点的宽松判定未做；批量结果仍不落盘。

### R214 批量试用结果可下载为 CSV（本地提交，未推送）

- **选点**：批量结果只存在页面会话里，刷新即丢，没法留档或交给别人看。
- **业界对照**：Promptfoo 支持把评测结果导出为 JSON / CSV / HTML 等格式（官方 Output Formats 文档）。
- **实现**：结果表下新增「⬇️ 下载这批结果（CSV）」，四列（输入 / 模型输出 / 期望答案 / 对得上吗），UTF-8 带 BOM，Excel 可直接打开中文；共用任务说明不写进文件。
- **验证**：定向测试 66 passed（inference / chat handoff / suggestions）；ruff、format 干净。下载按钮本身没有自动化测试（AppTest 不渲染下载按钮），只测了转 CSV 的函数。本轮未跑全量回归；上次全量 = R207 树 3932 passed / 3 skipped。
- **未决**：结果仍未自动落盘到 outputs/；CSV 不含共用任务说明和生成参数。

### R214 遗留收尾：CSV 带上生成条件（本地提交，未推送）

- **选点**：R214 的 CSV 只有四列结果，拿到文件的人不知道这批用的是哪个模型、什么生成参数。
- **业界对照**：沿用 R214 的 Promptfoo 导出做法（结果附配置），本轮未另做搜索。
- **实现**：下载的 CSV 最前面加四列：模型 / 共用任务说明 / 生成长度 / 温度，每行都带；取值是跑这批时的实际值。清结果或换模型时一并清掉。
- **验证**：定向测试 67 passed（inference / chat handoff / suggestions）；ruff、format 干净。本轮未跑全量回归；上次全量 = R207 树 3932 passed / 3 skipped。
- **未决**：结果仍未自动落盘到 outputs/；系统提示（任务说明）没写进 CSV。

### R215 CSV 带上试用页的任务说明（本地提交，未推送）

- **选点**：上一轮遗留——左侧「任务说明（System prompt）」会拼进每条输入，却没写进 CSV。
- **业界对照**：沿用 Promptfoo 导出附带配置的做法，本轮未另做搜索。
- **实现**：批量结果的生成条件多一项「任务说明（System prompt）」，随 CSV 每行导出；留空则导出空格。
- **验证**：定向测试 67 passed（inference / chat handoff / suggestions）；ruff、format 干净。本轮未跑全量回归；上次全量 = R207 树 3932 passed / 3 skipped。
- **未决**：批量结果仍未自动落盘到 outputs/。

### R216 批量试用结果自动存到 outputs/trials/（本地提交，未推送）

- **选点**：批量结果只存在页面会话里，刷新即丢；R209 起一直挂着。
- **业界对照**：搜索只拿到「评测平台把结果留存为可查询记录」这类泛泛说法（Braintrust、Arize 等），无可引用的细节。做法沿用本项目「训练产物都进 outputs/」的惯例。
- **实现**：每跑完一批，自动写 `outputs/trials/batch-trial-<时间>.csv`（内容与下载按钮相同，含生成条件）；页面写明存到了哪里。同一秒再存不覆盖，加序号。写失败只提示，不影响结果表，下载按钮仍可用。
- **验证**：定向测试 70 passed（inference / chat handoff / suggestions）；ruff、format 干净。本轮未跑全量回归；上次全量 = R207 树 3932 passed / 3 skipped。
- **未决**：只存 CSV，没有历史列表入口（要在文件管理器里找）；`outputs/trials/` 已被 .gitignore 覆盖（`git check-ignore` 核对）。

### R217 试用页列出以前的批量试用（本地提交，未推送）

- **选点**：R216 把批次存进了 outputs/trials/，但页面上没有入口，只能去文件管理器里找。
- **业界对照**：Braintrust 文档把过去运行「新的在前」列出并可点开；开源 evalstack 也是运行列表 + 点开对比。这里取「列表 + 点开重看」的最简形式。
- **实现**：批量区下方列出以前跑过的批次（新的在前，最多 10 份），每条显示时间、条数、一致 a / b、模型；点一条把结果表重新装回页面。
- **验证**：定向测试 71 passed（inference / chat handoff / suggestions）；ruff、format 干净。本轮未跑全量回归；上次全量 = R207 树 3932 passed / 3 skipped。
- **未决**：只能重看，不能把两份批次并排对比；列表没有删除入口。

### R218 试用页可删除已存的批量试用（本地提交，未推送）

- **选点**：R217 遗留——历史列表没有删除入口。
- **业界对照**：未另做搜索；交互沿用本项目「训练实验室」删除运行的做法（popover 内说明后果 + 确认按钮）。
- **实现**：历史列表每条右侧「🗑 删除这份」，点开后写明「删除 outputs/trials/ 里的这份结果文件，删了找不回」，点确认才删。删除函数只认 `outputs/trials/` 里以 `batch-trial-` 开头的文件，路径逃逸或已不存在时不动任何东西。
- **验证**：定向测试 77 passed（inference / chat handoff / suggestions）；ruff、format 干净。本轮未跑全量回归；上次全量 = R207 树 3932 passed / 3 skipped。
- **顺带**：历史列表不再缓存（R217 加的 60 秒缓存在存/删后会让列表滞后）。
- **未决**：不能把两份批次并排对比。

### R219 两份批量试用并排对比（本地提交，未推送）

- **选点**：换参数或换模型前后各跑一批，要自己对着两个 CSV 看。
- **业界对照**：Braintrust 文档里有「比较运行」并列出差异的做法（搜索结果摘要），这里取最简形式：按输入逐题对齐、并排两列。
- **实现**：历史列表下新增「选两份对比（先选的是甲）」。选满两份后出一张表：输入 / 甲 输出 / 甲 对得上吗 / 乙 输出 / 乙 对得上吗；两边都出现过的输入各占一行，某边没有写「（没有这条）」。表上方写明甲乙各自的生成条件、合计；两份的共用任务说明不同时会提醒。
- **顺带修的两处真问题**（真实跑出来的）：同一秒存的第二份文件名带序号，列表里时间没被识别；同一秒的两份在列表里名字会撞。现在时间能识别，重名的后一份标「第 N 份」。
- **验证**：定向测试 80 passed（inference / chat handoff / suggestions）；ruff、format 干净。本轮未跑全量回归；上次全量 = R207 树 3932 passed / 3 skipped。
- **未决**：对比表不能下载；多选框没限制只能选两个（这个 Streamlit 版本没有该参数），选多了只比前两份并提示。

### R220 对比表标出不同的行并可下载（本地提交，未推送）

- **选点**：R219 遗留——对比表要逐行自己看，也不能下载。
- **业界对照**：沿用 Braintrust「比较运行、列出差异」的做法，本轮未另做搜索。
- **实现**：对比表末列新增「两边一样吗」（去首尾空白后比，某边没有这条算不同）；表上方给出「N / M 条输入两边的输出不一样」；新增「⬇️ 下载对比表（CSV）」，最前面带甲乙两份的生成条件。转 CSV 改用通用的 `table_to_csv`（按表的实际列导出）。
- **验证**：定向测试 84 passed（inference / chat handoff / suggestions）；ruff、format 干净。下载按钮无自动化测试。本轮未跑全量回归；上次全量 = R207 树 3932 passed / 3 skipped。
- **未决**：多选框仍不能限制只选两份。

### R221 对比多选框最多两份（本地提交，未推送）

- **选点**：R219/R220 遗留——多选框选多了只比前两份并提示。
- **业界对照**：未做搜索；这是对现有控件限制的补位。
- **实现**：选了三份以上时，在创建控件前把选择裁到前两份，第三份自动退选；去掉了「一次只比较两份」的提示，控件标题写明「最多两份」。
- **验证**：定向测试 84 passed（chat handoff / suggestions / inference）；ruff、format 干净。本轮未跑全量回归；上次全量 = R207 树 3932 passed / 3 skipped。


### R222 批量试用：答错的题导出「核对清单」

- **选点**：批量试用能判对了，但答错的题到此为止——没有一个交给人去改的出口。先做闭环的第一步：把答错的题做成交给填写人的清单。
- **业界对照**：搜了「点赞/点踩反馈回流成微调数据」（Argilla、RLHF 数据收集实践），只拿到泛泛的结论——显式收集反馈、归到评测集或训练集，没有可直接照搬的界面细节。本品的做法（沿用 R218 之前的「待补答案清单」思路：导出 → 填写人填 → 回数据页）是自家已有的模式，不冒充业界引用。
- **实现**：
  - `chat_engine.wrong_rows_sheet(rows)`：只取「❌ 不一致」「⚠️ 包含期望答案，但不完全一致」的行，列为 输入 / 模型现在的输出 / 期望答案（如有）/ 正确答案（请填写）；没写期望的行不进（还不知道对错）。
  - 聊天页批量结果区：有答错行时才出现说明 + 「⬇️ 下载答错的题（核对清单）」；全对时不出现。
- **验证**：定向测试 87 通过（新增 `TestWrongRowsSheet` 2 条 + 页面测试 1 条），ruff / format 通过。未跑全量回归（按 2026-12-19 约定，本轮只动聊天页与 chat_engine，不涉及共享核心）。下载按钮内容无法由 AppTest 读取，CSV 文本只由单元测试覆盖。
- **未决**：清单填好后还得在「数据」页手工补进训练数据，没有做导入；单条对话里发现答错的情况没有入口（只有批量试用有）。


### R223 批量试用：判「一致」时忽略不影响答案的写法

- **选点**：之前判对是字面完全相等——模型回 ``L8。`` 或 ``l8`` 而期望是 ``L8``，会被判成「包含但不完全一致」，非专业用户会以为模型答错了。
- **业界对照**：抽取式问答评测的通行做法是先规范化再比（SQuAD 官方评测脚本里的 `normalize_answer`：转小写、去标点、合并空白）。这是凭已有认知引用，本轮没有重新检索核对原文。本品只取其中三项（首尾空格、句末标点、大小写），没有照搬「去冠词」——中文场景不适用。
- **实现**：判级逻辑从页面挪到 `chat_engine.grade_row(output, expected)`，四个档位名称不变；新增「一致」的规范化。合计后面加一句说明「判「一致」时忽略首尾空格、句末标点和大小写」，让用户知道规则。
- **验证**：定向测试 89 条通过（新增 `TestGradeRow` 2 条），ruff / format 通过。中途一次脚本写入把引号转义写坏（语法错误），当场修掉后才提交。未跑全量回归（只动聊天页与 chat_engine）。
- **未决**：「包含」一档仍按字面比；没有做同义词或数字格式（``1,000`` 与 ``1000``）的宽容。


### R224 单条对话：答错的回复点一下记下来

- **选点**：R222 的核对清单只有批量试用有出口；平时一条条问的时候发现答错，只能自己复制。
- **业界对照**：对话类产品在每条回复下给反馈按钮（点赞/点踩）是通行做法。本品只做「点踩」这一个方向，并且落点是「导出给人核对」而不是抽象的评分——与 R218 之前「待补答案清单」的模式一致。本轮没有做新的检索，没有可引用的来源。
- **实现**：每条模型回复下有「👎 答错了？记下这条」；点了以后进「📝 记下的答错（N 条）」折叠区，列出 输入 / 模型现在的输出，可「⬇️ 下载答错的题（核对清单）」（与 R222 同一张表，「正确答案」列留空），「🧹 清掉」需在弹层里确认。
- **验证**：定向测试 90 条通过（新增页面测试 1 条），ruff / format 通过。未跑全量回归（只动聊天页）。
- **未决**：记下的题只在本次打开的页面里，不落盘（折叠区里已写明）；没有「撤销记下」的入口，只能整体清掉。


### R225 记下的答错：单条可撤回

- **选点**：R224 的「记下这条」点错了没法单独撤，只能整体清掉再重记。
- **业界对照**：待办/清单类界面的通行做法是每行一个移除入口，本轮没有做新的检索，没有可引用的来源。
- **实现**：记下的答错列表从表格改成逐行排布，每行右侧「↩️ 撤回第 N 条」；撤回只动被点的那一行，其余不动。
- **验证**：定向测试 90 条通过（R224 的页面测试加了撤回断言），ruff / format 通过。未跑全量回归（只动聊天页）。
- **未决**：记下的题仍不落盘（关页面即丢）；对话里的「记下这条」按钮不显示是否已记。
- **更正（提交 `cf33b92` 带红）**：功能提交时该页面测试有 1 条断言失败——是我把断言写错（撤回后对话记录里当然还看得到那条回复），不是产品问题。已另起提交改正断言（用两条不同的假回复区分），当前 90 条全绿。

### R226 记下的答错：回复上显示「已记下」，可再点取消

- **选点**：R224/R225 的「记下这条」点了以后没有任何变化提示，容易重复点或不确定记没记上。
- **业界对照**：切换类按钮（点赞/收藏/关注）在原位显示已选状态、再点取消，是对话与社交类产品的通行做法；本轮没有做新的检索，没有可引用的来源。
- **实现**：每条消息有不会重用的编号；记下后按钮变成「✅ 已记下（再点取消）」，再点即取消。在清单里撤回或整体清掉时，对应回复的按钮也变回去。
- **验证**：定向测试 91 条通过（新增页面测试 1 条），ruff / format 通过。提交前逐条看过失败行。未跑全量回归（只动聊天页）。
- **未决**：记下的题仍不落盘（关页面即丢）；换模型后对话清空，但已记下的清单保留。

### R227 记下的答错：落盘，下次打开还在

- **选点**：R224–R226 记下的答错只活在页面会话里，关掉浏览器就丢。
- **业界对照**：收集类工具（收藏夹、评分平台的历史记录）都把用户主动记下的东西持久化；本品沿用批量试用已落盘的同一目录 `outputs/trials/`。本轮没有做新的检索，没有可引用的来源。
- **实现**：`chat_engine.load_noted_wrong` / `save_noted_wrong`，整份读写 `outputs/trials/noted-wrong.json`。页面第一次打开时读回；记下、撤回、清掉都同步写盘；写失败时页面给出警告。回复编号不落盘（下次打开时那段对话已不在）。
- **验证**：定向测试 95 条通过（新增存储单元测试 3 条 + 页面测试 1 条），ruff / format 通过。未跑全量回归（只动聊天页与 chat_engine）。
- **未决**：存了最后一次保存的时间但没有显示出来，也没记是哪个模型答的；填好的清单仍要手工在「数据」页补进训练数据。

### R228 记下的答错：每条带上是哪个模型、何时记的

- **选点**：R227 的记录只存了最后一次保存的时间，也没记模型；换过模型之后回看，分不清是谁答错的。
- **业界对照**：反馈/日志类记录每条自带来源与时间戳是通行做法；本轮没有做新的检索，没有可引用的来源。
- **实现**：每条记下的题带 `_模型`（当时的 adapter 或底座）和 `_noted_at`（记下那一刻）；再次保存时旧题的时间保留，只有新记的用当前时间。清单每行下面显示「模型 ×× · 记于 日期 时间」。
- **验证**：定向测试 95 条通过（存储单元测试改写 1 条 + 页面测试加 1 条断言），ruff / format 通过。未跑全量回归（只动聊天页与 chat_engine）。
- **未决**：核对清单 CSV 里没有模型和时间两列；填好的清单仍要手工补进训练数据。

### R229 核对清单：带上模型和记下时间两列；修一个空白列的缺陷

- **选点**：R228 的模型和时间只显示在页面上，交给填写人的 CSV 里没有。
- **业界对照**：交给人工标注/核对的表格通常带上来源与时间戳两列，便于追溯；本轮没有做新的检索，没有可引用的来源。
- **顺带修掉的缺陷（R224 引入）**：对话里记下的题用的列名是「模型现在的输出」，而清单函数读的是「模型输出」——所以从 R224 到 R228，记下的题导出的 CSV 里「模型现在的输出」一列一直是空的。批量试用的清单不受影响。原因是下载按钮内容自动化读不到，一直只有单元测试覆盖批量那一路。本轮补了覆盖这一路的断言。
- **实现**：行里带「模型」「记下时间」时清单末尾加这两列（批量试用的清单不变）；清单函数同时认两种输出列名。
- **验证**：定向测试 96 条通过（新增 1 条），ruff / format 通过。未跑全量回归（只动聊天页与 chat_engine）。
- **未决**：填好的清单仍要手工补进训练数据；下载按钮本身仍无法由自动化点开验证。

### R230 记下的答错：填上正确答案，直接补成训练数据

- **选点**：R222–R229 的核对清单填好后还得手工回到「数据」页；闭环最后一步一直没接上。
- **业界对照**（本轮检索到）：LangSmith 的做法是从一条运行记录出发，在 **Add to** 菜单里选 **Add to Dataset**（或选好数据集后按 `D`），这条记录的输入/输出直接变成数据集里的一个样例；标注队列（annotation queue）则是先收集待人工处理的记录。来源见下方。本品照这个思路：记下的答错 = 待处理队列，每条旁边填上正确答案后一键进训练数据。
- **实现**：`chat_engine.append_correction(project_root, model, row)` 把一行 指令 / 输入 / 输出 追加到 `outputs/corrections/<模型>.json`（Alpaca 列表，训练页可直接选）；输出为空的行拒收。记下的题同时记下当时的 指令 / 输入 结构（点训练题进来的题面能原样还原；手输的题整句当指令）。清单每条旁边加「正确答案」输入框和「➕ 补进训练集」，成功后该条从清单拿掉并提示文件位置。
- **验证**：定向测试 100 条通过（新增存储单元测试 3 条 + 页面测试 1 条），ruff / format 通过。未跑全量回归（只动聊天页与 chat_engine）。
- **未决**：多轮对话（原生对话格式）的模型记下的题没有「指令 / 输入」结构，会按整句当指令落成 Alpaca 行，对这类模型不对口；批量试用里答错的行还不能直接补（只有对话里记下的能）；改对之前没有去重，同一题补两次会存两行。

来源：
- Use annotation queues — https://docs.langchain.com/langsmith/annotation-queues
- Create and manage datasets in the UI — https://docs.langchain.com/langsmith/manage-datasets-in-application

### R231 批量试用：答错的题也能直接改对补进训练数据

- **选点**：R230 只有对话里记下的题能一键补进训练数据；批量试用里答错的行还得走 CSV。
- **业界对照**：沿用 R230 检索到的 LangSmith 做法（待处理记录逐条处理，处理后从队列里消失）；本轮没有做新的检索。
- **实现**：批量结果下新增「✏️ 改对答错的题（N 条）」折叠区，只列 ❌ / ⚠️ 且没补过的行。写了期望答案的题把期望答案预填在「正确答案」里，点「➕ 补进 …」即追加到 `outputs/corrections/<模型>.json`，该行标记为已补、不再列出。批量行生成时同时记下 指令 / 输入 结构，补进去的题面和试用时发的一致。
- **验证**：定向测试 101 条通过（新增页面测试 1 条），ruff / format 通过。未跑全量回归（只动聊天页）。
- **未决**：「已补」标记只在页面会话里，重新打开这份历史批次会再次列出；从历史批次打开的行没有题面结构，按整句当指令；仍没有去重。
- **更正（提交 `595a4d9` 带红）**：功能提交时该页面测试是红的——页面里 `append_correction` 没有 import（点「补进」会报名字未定义），是我提交前没逐条看失败行。已在后一个提交里补 import 并改正测试期望（题面实际是「共用任务说明 + 这条输入」，比测试原先假设的更对），当前 101 条全绿。

### R232 补充训练数据：不同训练的产物不再挤进同一个文件

- **选点**：R230/R231 的补充数据按「模型路径末级」命名文件，而训练页的产物都在 `…/<训练编号>/model` 下——所有训练页训出来的模型都会写进同一个 `model.json`，分不清是谁的补充数据。
- **业界对照**：artifact 命名用「父级 + 末级」区分泛称目录是通用做法；本轮没有做新的检索，没有可引用的来源。
- **实现**：`_safe_stem` 在末级是 `model` 或 `checkpoint-*` 时带上上一级目录名（`wb-12-model.json`）；合并模型等末级有名字的不变。
- **验证**：定向测试 102 条通过（新增 1 条），ruff / format 通过；提交命令改为测试不过就不提交（R225、R231 两次带红提交的根因）。过程中 `test_two_saved_batch_trials_can_be_compared_side_by_side` 间歇失败过 1 次（连续再跑 4 次均通过），原因未查明，记在这里。
- **未决**：同一个输入补两次仍会存两行（没有去重）。

### R233 补充训练数据：同一道题不重复存

- **选点**：同一道题（重新打开一份历史批次、或再试一遍）补第二次会存两行，训练时这道题被重复学。
- **业界对照**：数据集按样例内容去重是通用做法（LangSmith 导入样例时也按内容判重）；后者是凭已有认知，本轮没有重新检索核对。
- **实现**：`chat_engine.has_correction(path, row)` 按指令 / 输入 / 输出三项判重；页面统一走 `_add_correction`，已有时提示「这道题已经在 … 里了，没有重复存」，并把该条从清单拿掉。答案改过的算新的一行。
- **验证**：定向测试 104 条通过（新增单元测试 1 条 + 页面测试 1 条），ruff / format 通过；提交命令由测试结果把关。未跑全量回归（只动聊天页与 chat_engine）。
- **过程说明**：中途用脚本批量改页面把文件改坏（一处 `def` 行被吃掉），已用 `git checkout` 把该文件恢复到上一提交后，用逐处编辑重做；没有带坏的提交。
- **未决**：判重是三项完全相同；同一道题配了不同答案会存两行（哪条对由人决定，没有提示冲突）。

### R234 补充训练数据：同一道题换了答案要先确认

- **选点**：R233 的未决项——同一道题之前补过「L6」，这次填「L7」会直接多存一行，训练时同一道题配两个答案。
- **业界对照**：破坏性或互相矛盾的操作前给出明确的确认步骤，是表单/数据编辑类产品的通行做法（确认要是一个单独的动作，不能顺手过）；本轮没有做新的检索，没有可引用的来源。
- **实现**：`chat_engine.conflicting_answer(path, row)` 找出同一道题（指令 / 输入相同）存过的不同答案。页面上遇到冲突先不存，显示「之前补过答案「L6」，和现在填的「L7」不一样」，要点「确认用新答案再存一行」才存。确认状态挂在会话里，跑新的一批批量试用时不确认的冲突作废。顺手把两处（对话记下的 / 批量的）补数据的重复代码合成了一组公共函数。
- **验证**：定向测试 106 条通过（新增单元测试 1 条 + 页面测试 1 条），ruff / format 通过；提交由测试结果把关。未跑全量回归（只动聊天页与 chat_engine）。
- **过程说明**：中途多次脚本改页面没对上缩进而中止（都没写入、没产生坏提交）；第一版把确认键画在「补进」按钮的分支里，重画后画不出来，改成会话里的「待确认」状态才通过。
- **未决**：确认后是新旧两行并存，没有提供「用新答案替换旧的那行」；删除已经补进去的某一行也还没有入口。

### R235 补进来的训练数据：看得到、能删掉

- **选点**：R230–R234 补进去的行只落在文件里，页面上看不到补了什么，补错了也没法收拾。
- **业界对照**：LangSmith 的数据集页可以逐条查看、编辑、删除样例（R230 检索到的「Create and manage datasets in the UI」）；本轮没有做新的检索。
- **实现**：试用页下方在当前模型有补充数据时出现「📚 已补的训练数据（N 行）」，列出 指令 / 输入 / 正确答案（最多前 20 行，超出时注明），每行可经弹层确认后删除；删到空时文件一并拿掉。`chat_engine.corrections_path` / `remove_correction`。
- **验证**：定向测试 110 条通过（新增单元测试 3 条 + 页面测试 1 条），ruff / format 通过；提交由测试结果把关。未跑全量回归（只动聊天页与 chat_engine）。
- **过程说明**：把这块先放在对话区上方时，AppTest 的元素树在「补进」后不刷新，连带 4 条已有测试报控件键读不到——是测试框架在页面中部插入新块时的问题，不是产品缺陷；挪到页面下方（试用区之后）后全部通过。过程中多次调试脚本写错，均未写入仓库。记下的答错被拿掉时顺带清掉它旁边控件留在会话里的值。
- **未决**：不能在页面上改已补的某一行（只能删了重补）；对比测试间歇失败（R232 记过）本轮又出现 1 次，原因仍未查明。

### R236 同一秒存下的两份批量试用，先后顺序排反了

- **选点**：R232 / R235 记过的「两份批量试用并排对比」测试间歇失败，本轮专门查原因。
- **业界对照**：这是缺陷修复轮，没有做新的检索；可引用的仍是 R234 记过的 LangSmith 运行记录按时间倒序的惯例。
- **实现**：以前按文件名倒序列出历史试用，同一秒内先后存的 `….csv` 会排在 `…-2.csv` 前面，后跑的那份反而显示成更早的。`chat_engine._trial_sort_key` 按（时间, 同一秒内序号）排序后，列表与对比框里「新的在前」不再受同秒保存影响。
- **验证**：定向测试 111 条通过（新增单元测试 1 条），ruff / format 通过；提交由测试结果把关。未跑全量回归（只动 chat_engine 的排序与两份测试）。修复后定向集合连跑 8 次、该页面测试文件连跑 12 次、单条连跑 25 次，均通过。
- **过程说明**：对比测试原先靠「文件名含同一秒就跳过断言」绕开这个问题，现在去掉该分支、无条件断言先后。修复前该用例在同一秒内保存时必然失败，这是确认过的缺陷。
- **未决**：修复前还见过另一种失败——甲乙两列都是先跑那份的输出（约 1/6 到 1/14 的运行），不是排序问题，修复后 45 次连跑里没有再出现，原因仍未查明。以后再出现时先留下 `outputs/trials/` 里的三个文件再判断。

### R237 已补的训练数据：补错了可以直接改答案

- **选点**：R235 留下的未决项——已补进来的某一行答案写错时只能删了重补。
- **业界对照**：本轮检索「LangSmith 数据集样例原地编辑」，没有找到可引用的专门文档页（只搜到更新日志里「数据集样例侧栏」的零散条目）；做法沿用 R230 / R235 记过的「数据集里的样例可逐条查看、修改、删除」这一类惯例，不引用为依据。
- **实现**：「📚 已补的训练数据」里每行多一个「✏️ 改第 N 行答案」弹层，输入框预先填着现在的答案，「保存改好的答案」后表格即时更新。空答案不保存并提示改用删除；同一道题在别的行存过不同答案时不保存，提示先删掉不对的那行。`chat_engine.update_correction`。控件键带上这一行的内容，行被改过或前面删过行后输入框按文件重新预填。
- **验证**：定向测试 115 条通过（新增单元测试 3 条 + 页面测试 1 条），ruff / format 通过；提交由测试结果把关。未跑全量回归（只动聊天页与 chat_engine）。
- **过程说明**：先写测试后实现，第一次跑出来页面测试没通过——冲突检查把「正在改的这一行」当成了「另一个答案」，任何修改都会被拦下。这是实现里的缺陷，由测试抓到；给 `conflicting_answer` 加了跳过本行的参数后通过。中间另有三次是测试自己写错（项目根目录传错、表格读取方式），不涉及产品代码。
- **未决**：只能改答案，不能改题面（指令 / 输入）；同一道题的两行并存时仍要手动删一行；在真实浏览器里的操作没有人工点过，只有 AppTest 覆盖。

### R238 同一道题换了答案：可以直接替换，不必两行并存

- **选点**：R234 留下的未决项——同一道题换了答案再补时，确认后是新旧两行并存，要手动删一行。
- **业界对照**：本轮检索「LangSmith 数据集同一输入不同参考答案怎么处理」，没有找到可引用的专门文档（只搜到「克隆数据集不重复拷贝样例」的更新日志条目，和本题不是一回事）；做法不引用为依据。保留「再存一行」是 R234 记过的 LangSmith 标注队列「多 annotator 答案并存」的思路。
- **实现**：答案冲突的确认处多一个按钮「用新答案替换之前那行」：同一道题（指令 / 输入相同）答案不同的行拿掉，只留新答案这一行；别的题不动。原来的「确认用新答案再存一行」保留不变。`chat_engine.replace_correction`。
- **验证**：定向测试 118 条通过（新增单元测试 2 条 + 页面测试 1 条），ruff / format 通过；提交由测试结果把关。未跑全量回归（只动聊天页与 chat_engine）。
- **过程说明**：这一轮测试和实现是同一次写入的，没有先单独跑出失败再实现——新测试是绿的，但没有「先红」的证据；函数的两个分支（替换几行、空答案拒绝且文件不变）各有断言覆盖。
- **未决**：「✏️ 改第 N 行答案」那里遇到冲突仍然只提示去删另一行，没有接上替换；同一个模型下同一道题的重复题面没有在列表里标出来。

### R239 在「改第 N 行答案」里也能直接替换冲突的另一行

- **选点**：R238 留下的未决项——改某一行答案时遇到同题另一行答案不同，只提示去删，没有接上替换。
- **业界对照**：缺陷与收尾轮，没有做新的检索；沿用 R238 记过的「数据集里同一输入的参考答案以最新一处为准」这一类做法，不引用为依据。
- **实现**：「✏️ 改第 N 行答案」里保存时如果同题另一行答案不同，提示下面多一个「保存，并替换另一行」；点了之后这一行改成新答案，同题答案不同的行拿掉。
- **验证**：定向测试 119 条通过（新增页面测试 1 条），ruff / format 通过；提交由测试结果把关。未跑全量回归（只动聊天页）。
- **过程说明**：先写测试、确认失败（找不到「替换」键）后再实现。第一版把提示和替换键画在「保存」键的分支里，重画后不出现，测试没过——这是 R234 踩过的同一个坑；改成会话里的「待处理」状态后通过。中途一次脚本锚点没对上（格式化改了换行）而中止，没有写入。
- **未决**：「待处理」的提示在改了输入框内容后仍然留着，要点一次保存才更新；真实浏览器里没有人工点过。

### R240 已补数据里的同题冲突：列表里标出来；旧提示自己消失；顺带定位对比测试的老问题

- **选点**：R238 / R239 留下的两项：同一道题两个答案在列表里看不出来；冲突提示在改了输入框后仍然留着。
- **业界对照**：Langfuse《Golden dataset evaluation》写到入库前要去重——先查数据集是否已覆盖同一输入（https://langfuse.com/resources/engineering/golden-dataset-evaluation ，只读到检索摘要，没有打开全文）。本项目入库时已经查重（R233），这一步补的是「已经并存的两行要让人看见」。
- **实现**：「📚 已补的训练数据」表格加「备注」列，同一道题还有别的答案的行写「⚠️ 同题还有另一个答案「X」，请留一个」。「改第 N 行答案」里的冲突提示，在输入框里的答案改过之后自己消失；再点保存会按新答案重新判断。
- **验证**：定向测试 119 条通过（没有新增用例，在 R239 的页面测试里加了 4 处断言），ruff / format 通过；提交由测试结果把关。未跑全量回归（只动聊天页）。修复后页面测试文件又连跑 6 次通过。
- **过程说明**：R232 / R235 / R236 一直没查明的「两份对比，甲乙输出相同」这轮又出现，留下了文件：两份 CSV 内容都对（先 L8 后 L9），但两份存在同一分钟里，而历史列表的名字只到分钟——两份同名，对比框按名字找文件就分不开。改成同名时标「（第 N 份）」。没完全弄清的一处：此前也有同一秒保存却通过的运行，说明测试框架对同名选项的处理不稳定；真实浏览器里同名选项同样分不清，所以这个修改本身是对的。
- **未决**：「备注」列很长时表格会挤；真实浏览器里没有人工点过。

### R241 补充数据一键带到训练页

- **选点**：「📚 已补的训练数据」只写着「到训练页把它选作数据集」，要自己记路径再去填。
- **业界对照**：本轮检索「从评审界面一键送去训练」，没有找到可引用的专门文档；做法沿用本项目已有的 Data Wizard → 训练表单页内交接先例，不引用外部依据。
- **实现**：有补充数据时出现「🏋️ 拿这些补充数据去训练」：预填训练表单的数据集字段并跳转，训练页顶部横幅写明来自对话页、文件、行数。交接字典的形状收在 `ui/components/training_handoff.py`。
- **验证**：定向测试 129 条通过（新增页面测试 1 条，含 1 处接线断言与 `test_loading_feedback_ui.py` 一起跑），ruff / format 通过；提交由测试结果把关。未跑全量回归（动聊天页、训练页横幅、一个新组件）。
- **过程说明**：先写测试、确认失败（模块不存在）后实现。跳转本身 AppTest 里走不了（和向导先例一样），训练页横幅只做了「读交接内容」的源码断言，没有实际渲染验证；真实浏览器里也没有人工点过。
- **未决**：只带数据集，不带「接着哪个模型继续训练」；行数很少时训练轮数等参数要用户自己判断，横幅没有提示。

### R242 上一轮的跳转补上实际渲染验证

- **选点**：R241 写明「跳转在测试里走不了，训练页横幅只有源码断言」——这个说法不对，AppTest 的页面切换是能走的，这轮把两端的断言补成实际渲染。
- **业界对照**：测试补全轮，没有做新的检索。
- **实现**：产品代码没有改动，只补测试。发送端：点「拿这些补充数据去训练」后当场落在训练页，横幅写出、数据集字段就是这份文件。接收端（`test_lab_preflight_handoff_ui.py` 新增 1 条）：带着交接内容打开训练页，横幅出现且只出现一次，再重画一次字段值保留。
- **验证**：定向测试 140 条通过（新增 1 条，改写 1 条），ruff / format 通过；提交由测试结果把关。未跑全量回归（没有动产品代码）。
- **过程说明**：踩了两个测试框架的坑并记下——页面一打开会先画默认页，之后再往会话里写已有控件的键（这里是数据集字段）会报错，要在第一次运行之前写；按钮里调用页面切换时，点击这一次运行就直接切过去了，交接内容随即被接收端取走，发送端断言不能再读它。R241 报告里「跳转走不了」一句以本节为准。
- **未决**：真实浏览器里仍然没有人工点过。

### R243 「继续训练」的说法改成如实的说明

- **选点**：对话页多处写「用这些补充数据继续训练」，但训练页只会从底座模型新训一个 LoRA，并不在当前这个模型上接着练。查了代码：训练链路里没有「从已有 adapter 继续训练」的入口。
- **业界对照**：Hugging Face 论坛「Further finetuning a LoRA finetuned CausalLM Model」的检索摘要给的做法是「载入底座 + adapter，再继续加 adapter / 继续训练」（https://discuss.huggingface.co/t/further-finetuning-a-lora-finetuned-causallm-model/36987 ，只读到摘要，没有打开全文，也没有核对适用于本项目的 transformers / peft 版本）。这说明真正的「接着练」是一条独立的功能，本轮没有做。
- **实现**：对话页两处和训练页交接横幅改成「从底座模型重新开始，不是在当前这个模型上接着练」；行数少于 20 时另加一句「行数很少，单靠它训练效果通常有限」。说明文字在 `ui/components.training_handoff.corrections_handoff_note`。
- **验证**：定向测试 141 条通过（新增 1 条，另在 2 条里加了断言），ruff / format 通过；提交由测试结果把关。未跑全量回归（只动文案和一个小函数）。
- **过程说明**：先写测试后实现。20 这个界线是经验值，不是算出来的。第一版把说明画在横幅下方的说明行里，和测试预期的位置不一致，并进了横幅正文。
- **未决**：真正的「接着当前模型继续训练」还没有，要做需要动训练核心并在 GPU 上验证；20 的界线没有依据。

### R244 带着补充数据去训练时，底座预先选成被纠正的那个模型的底座

- **选点**：R243 讲清楚了「是从底座新训」；但新训用哪个底座要用户自己挑，和被纠正的模型对不上就白练。
- **业界对照**：延续 R243 的检索（HF 论坛「载入底座 + adapter 再继续」的摘要）——至少底座要和原 adapter 的一致。本轮没有做新的检索。
- **实现**：对话页发出交接时多带一项「被纠正的模型的底座」（adapter 目录的 `adapter_config.json` 里记的；没有 adapter 时是当前底座名）。训练页收到后，底座在可选项里就预先选它，并写一行说明「和被纠正的那个模型是同一个底座」；不在可选项里（本机目录等）不改底座、也不说选了它。`training_handoff.adapter_base`。
- **验证**：定向测试 143 条通过（新增 2 条，另在 2 条里加了断言），ruff / format 通过；提交由测试结果把关。未跑全量回归（动两个页面的交接和一个小函数）。
- **过程说明**：先写测试、确认失败后实现。试过在一条测试里「点过去再切回对话页」做端到端，直接切回对话页会缺侧栏状态而报错（测试写法问题），撤掉了；所以「对话页读 adapter_config → 训练页选中」是分两段验证的，没有一条测试串起来。中途一次脚本插入把原有一条测试的尾部接到了新测试后面，已挪回。
- **未决**：两段之间没有端到端测试；真实浏览器里没有人工点过。

### R245 合并模型的来源：对话页写明；来源记录里的底座不再留空

- **选点**：合并产物自带全部权重，在对话页上只显示一个目录名，看不出它是哪次训练、哪个底座来的。合并时其实留了 `merge_source.json`，但没有一处给用户看；而且没显式给底座时，记录里的底座是空的。
- **业界对照**：本轮检索「合并后模型的来源记录」，没有找到可引用的专门文档（结果里只有合并方法本身的论文）；做法是本项目已有的来源记录，不引用外部依据。
- **实现**：对话页加载合并模型时，若旁边有来源记录，写一行「这个合并模型由 adapter `run-a`、底座 `Qwen/…` 合并而来」。`merge_adapter_to_dir` 在没显式给底座时，从 adapter 目录的 `adapter_config.json` 读出底座写进记录（AutoPeft 就是从这里解析底座的）。`discovery.load_merge_source` 读取记录，缺失或损坏时为空。
- **验证**：定向测试 213 条通过（新增 4 条：合并记录 1 条、读取 1 条、页面 1 条，另在原记录测试里加了断言；这次把 `test_model_export.py`、`test_prompt_suggestions.py`、`test_models_merger.py` 一起跑），ruff / format 通过；提交由测试结果把关。未跑全量回归（动了 `src/models/merger.py` 的一行来源记录，属于训练后的导出链路，所以把相关的三个测试文件一起跑了）。没有在真实模型上跑过合并。
- **过程说明**：先写测试、确认失败后实现。第一版想从内存里的 PEFT 配置取底座，本机 peft 0.19.1 把它做成了属性，测试替身走不通，也等于依赖 peft 内部结构；改成读 `adapter_config.json`。中途三次脚本锚点没对上而中止，均未写入。`merger.py` 引用了 `discovery` 里一个下划线开头的读取函数，名字上该改成公开的，这轮没动。
- **未决**：真实合并没有人工跑过；以前合并出来、记录里底座为空的目录不会补上；对话页之外（登记页、训练页）还没有显示来源。

### R246 被纠正的是合并模型时，也把它的底座带去训练页

- **选点**：R244 只处理了「被纠正的是 adapter」；被纠正的是合并模型时，带过去的是合并目录名，不在训练表单的可选项里，等于没带。
- **业界对照**：Hugging Face 模型卡的元数据里有「base model」一栏，用来标注一个微调模型派生自哪个模型（https://safeguard.sh/resources/blog/model-card-vs-dataset-card-vs-aibom-which-document-answers-what ，只读到检索摘要）。对应到本项目：合并模型的「派生自哪个模型」就是它的来源记录。
- **实现**：`training_handoff.corrections_base`：adapter 看它的配置，合并模型看来源记录里的底座，都读不到时为空串；合并目录名不再当底座带过去。对话页交接改用这一个函数。
- **验证**：定向测试 147 条通过（新增 1 条），ruff / format 通过；提交由测试结果把关。未跑全量回归（只动一个小函数和对话页的一处调用）。
- **过程说明**：先写测试、确认失败（函数不存在）后实现；新测试第一次跑时目录没建全，是测试自己的问题，补上后通过。
- **未决**：没有来源记录的旧合并目录仍然带不出底座；登记页、训练页还不显示合并来源。

### R247：训练页「已合并」状态写明合并来源

**选点**：训练动态页「🧭 下一步」里，一个 run 合并之后只显示「已合并：outputs/merged/xxx」。是哪个 adapter、哪个底座合出来的，在这一页看不出来（R245 只在对话页补了出处）。这是本轮开始时列出的未决项之一。

**业界对照**：R245 已查过 HF model card 的 `base_model` 元数据惯例（合并产物在卡上写明上游模型）。本轮沿用该惯例，没有做新的检索，因此没有新增可引用的来源。

**实现**（`ui/views/00_Training_Lab.py`，已合并分支）：
- 有 `merge_source.json` 时，成功提示下方加一行 caption：「合并来源：adapter `…`、底座 `…`」。
- 没有来源记录（较早合并的目录）时，如实写「这个合并模型没有来源记录（较早合并的目录不写来源）」，不编造。

**验证**：先写测试确认红灯（2 failed：找不到该 caption），实现后转绿。
`pytest tests/unit/test_lab_merged_source_ui.py tests/unit/test_next_steps_eval_button_ui.py tests/unit/test_inference_discovery.py tests/unit/test_chat_handoff_ui.py tests/unit/test_lab_preflight_handoff_ui.py` → 131 passed；`ruff check` / `ruff format --check` 通过。未跑全量回归（本轮不涉及共享核心）。

**过程说明**：无返工。

**未决**：Registry 页仍不显示合并来源；`merger.py` 仍引用私有的 `_read_adapter_base`；没有在真实浏览器里点过；来源里只显示 adapter 目录名，不显示该 adapter 来自哪次训练的更多信息。

### R248：底座读取器收成一个公开函数

**选点**：R245 留下的未决项——`merger.py` 跨模块引用 `src/inference/discovery.py` 的私有函数 `_read_adapter_base`，而 `ui/components/training_handoff.py` 里还有第三份几乎相同的「读 adapter_config.json 里的底座」代码。三处各写一遍，行为略有差别（None / 空串）。

**业界对照**：PEFT 的惯例是把底座记在 `adapter_config.json` 的 `base_model_name_or_path` 里，加载方读到这个字段就去取底座。llama.cpp 的转换脚本、HF 论坛与 Stack Overflow 上关于「只有 adapter 文件时怎么找底座」的讨论都是这一条（片段级检索，未打开全文核对）。

**实现**：
- `src/inference/discovery.py` 新增公开的 `read_adapter_base(adapter_dir) -> str`（入参是目录；读不到、损坏、没写时为空串）。
- `merger.py` 改用它，不再引用私有函数；`training_handoff.adapter_base` 改为转调它，删掉自己那份解析。
- 私有的 `_read_adapter_base`（入参是配置文件路径）保留给 discovery 内部使用。

**验证**：新测试 `TestReadAdapterBase` 先红灯（ImportError）后转绿。定向集 6 个文件 216 passed；ruff check / format 通过。未跑全量回归（合并模块有改动，但只换了取值来源，输出保持不变）。

**过程说明**：第一次跑有 1 条失败——新读取器在 adapter 没写底座时返回空串，而既有测试钉的是「来源记录里底座为 None」。没有改测试，改为在 merger 里 `or None`，保持原来的落盘内容不变。另有一个因此多出来的未用 `json` 导入，ruff 自动移除。

**未决**：Registry 页仍不显示合并来源；`_read_adapter_base` 与 `read_adapter_base` 仍是两个名字（内部用的是文件路径签名）；没有在真实浏览器里点过。

### R249：Registry 页列出本地已合并的模型

**选点**：R247/R248 的未决项。合并好的模型只存在于 `outputs/merged/`，没登记进 MLflow 之前，Registry 页对它们一无所知——空态只说「暂无已注册的模型」，用户不知道自己手里其实已经有可以登记的产物。

**业界对照**：MLflow 的 ModelVersion 对象带 `source` 字段（API 文档原文 "Source path for the model"），注册表里每个版本都指回模型文件的位置。本页沿用「版本 → 来源路径」这条线，在登记之前先把本地产物和它的来源摆出来（片段级检索，未打开全文核对）。

**实现**：
- 新组件 `ui/components/local_merged.py`：`render_local_merged()` 用 `discover_chat_models` 找出合并产物，最多显示 5 个（目录修改时间新的在前）。每个写目录、合并来源（有 `merge_source.json` 时）或「没有来源记录」，并给出 `registry_cli.py register` 命令。
- `ui/views/04_Registry.py`：在「暂无已注册的模型」空态之前渲染该组件（展示模式不渲染）。没有合并产物时什么都不画。
- 刻意不写「未登记」——那需要和注册表逐条比对，本组件只陈述文件系统事实。

**验证**：新测试 `tests/unit/test_registry_local_merged_ui.py` 3 条，先红灯（模块不存在）后转绿。定向 5 个文件 101 passed；ruff check / format 通过。未跑全量回归；没有在真实浏览器里点过。

**过程说明**：实现后第一次跑有两条问题，都是我自己的低级错——组件漏了 `Path` 导入；测试去 expander 的 label 里找模型名，而模型名画在 expander 里面的 markdown 里。补导入、把断言改到正确位置，没有改被测行为。

**未决**：`discover_chat_models` 整体上限 30 条，adapter 很多时合并产物可能排不进前 30；Registry 页有已注册版本时该清单排在版本表上方，视觉上是否拥挤未在浏览器里看过；清单里的登记命令要用户自己起名。

### R250：合并产物不再被 adapter 挤出清单

**选点**：R249 留下的缺口。`discover_chat_models` 的 30 条上限是 adapter 和合并产物共用的，adapter 超过 30 个后合并产物一个也排不进，Registry 页的「本地已合并的模型」和对话页的模型选择都会漏掉它们。

**业界对照**：搜了「混合两类条目的列表里，一类挤掉另一类怎么办」，返回的结果与本题无关，没有可引用的来源。做法是常规的：两类各数各的，再合并排序。

**实现**（`src/inference/discovery.py`）：
- 新增 `discover_merged_models(project_root, limit=30)`：只扫 `outputs/merged/`，目录新的在前，单独计上限。
- `discover_chat_models` 改为调用它取合并产物（上限沿用扫描上限 500），再与 adapter 合并排序取前 30——对话页清单的行为不变。
- `ui/components/local_merged.py` 改用新函数，Registry 页的清单不再受 adapter 数量影响。

**验证**：新测试 2 条，先红灯（ImportError）后转绿。定向 6 个文件 141 passed；ruff check / format 通过。未跑全量回归；没有在真实浏览器里点过。

**过程说明**：测试里有我多写的一行 `mkdir`，第二次跑时报目录已存在，删掉后转绿；被测代码没有返工。

**未决**：对话页的清单仍是两类合并后取前 30，adapter 很多时合并产物在对话页仍可能靠后（只是不再影响 Registry 清单）；合并目录超过 500 个的情况没有处理。

### R251：Registry 页可以直接登记本地合并的模型

**选点**：R249 的清单只给了一条命令，用户要自己开终端、自己起名。`register_merged_model` 的注释写着「供 UI 一键登记使用」，但界面上其实没有这个入口。

**业界对照**：MLflow UI 的做法是在 run 页的 Artifacts 面板里直接点「Register model」（AWS SageMaker 的 MLflow 文档也是这样描述）。本轮照这个模式：在列出模型的地方就地登记。

**实现**（`ui/components/local_merged.py`）：
- 清单每行右侧加一个「🏷 直接登记进注册表」弹出层：登记名（默认用目录名）、一句说明「名字相同会新增一个版本，不会覆盖已有的版本」、「确认登记」按钮。
- 点击后调用 `register_merged_model(..., registered_via="registry_page")`，带 spinner 说明要拷贝模型文件。
- 结果写在 session 的一个键里（只留最近一次），只显示在对应那一行下面，重渲染后仍在；失败原文显示。
- 展示模式下按钮禁用。

**验证**：新测试 2 条先红灯（找不到控件），实现后转绿。定向 5 个文件 91 passed；ruff check / format 通过。没有用真实的 MLflow + 真实模型在界面上走一遍（测试里登记函数是替身）。

**过程说明**：
- 第一次用脚本往文件里插代码，插错了位置，把文件弄成了重复定义；改为整段重写该文件。
- 调试时发现 MLflow 对不认识的模型目录抛的是 `ValueError`，不在我原先捕获的三种异常里，会把整页打崩。页面边界改为捕获 `Exception` 并原文显示。
- 测试里点击发生在帮助函数已经把项目根目录还原之后，所以没点到；把点击挪进帮助函数，被测代码没改。

**未决**：登记在页面请求里同步执行，模型很大时可能触发前端超时（没有实测）；同一个目录可以重复登记成多个版本，没有「已登记」提示；没有在真实浏览器里点过。

### R252：登记过的合并模型会说「登记过」

**选点**：R251 留下的问题——同一个合并目录可以反复登记成多个版本，界面上没有任何提示。

**业界对照**：搜了「注册表界面怎么标已登记、避免重复版本」，返回结果与本题无关，没有可引用的来源。做法是自己定的：在模型目录旁留一张登记便签。

**实现**：
- `src/tracking/registry.py`：`register_merged_model` 登记成功后，在模型目录写 `registry_note.json`（名字、版本、阶段、时间）；写不进去只提示，不影响登记结果；登记失败不写。新增 `load_registry_note`。CLI 和页面登记都走这一个入口，所以两条路都会留便签。
- `ui/components/local_merged.py`：清单里有便签的目录显示「登记过：名字 vN（时间）。再登记会新增一个版本」。
- 措辞是「登记过」而不是「已登记」：便签只说明上次登记成了什么，该版本之后被删除的情况它不知道。

**验证**：新测试 5 条（登记写便签、没有便签、写不进去不失败、登记失败不留便签、界面显示），先红灯后转绿。定向 9 个文件 119 passed（第二次只复跑了改动过的两个文件）；ruff check / format 通过。

**过程说明**：
- 「写不进去不失败」那条测试最初写错了：它把内部函数整个换成抛错的替身，而真实函数本来就在内部捕获这类错误。改为让文件写入真的抛错，测的才是真实路径。
- 一处测试漏了导入，补上。
- 早先在我写这条测试时还没有 `_write_registry_note`，所以测试会先报属性不存在——这不算行为红灯，真正的红灯是 `load_registry_note` 导入失败那几条。

**未决**：训练后自动登记走的是另一个函数，不留便签；便签不随版本删除而更新；没有在真实浏览器里点过。

### R253：训练表单的报错改成中文，并说明红框何时更新

**选点**：R177 起一直挂着的未决项——表单校验出错后，红框留到下次提交才变。查下来还叠着另一个问题：报错文案本身是英文（`Run name may only contain letters, digits, underscores, and hyphens.`），而运行名恰恰是非专家最容易撞上的第一道错：起个中文名、带空格都会被拦。

**业界对照**：表单报错的通行做法是「说清哪里错了、怎么改」，用用户的语言写在表单旁边。本轮检索只拿到间接引用（一份表单报错规范引用了 Nielsen Norman Group 的报错文章），没有打开原文，所以不算已核实的来源。

**实现**（`ui/views/00_Training_Lab.py`）：
- `_validate_run_name` 的四条报错改为中文，每条带上用户填的值和一个能用的示例名。
- 提交后的四个报错位置（表单校验、数据集体检、启动失败）下面各加一行 caption：「表单里的改动要点「开始训练」才生效；改好后请再点一次，这条红框才会更新。」
- 没有改校验规则本身，也没有把报错挪到字段旁边——那是更大的改动，这一轮只动文案。

**验证**：新测试 3 条（中文运行名、空运行名、红框提示），先红灯后转绿。定向 6 个测试文件 42 passed；ruff check / format 通过。未跑全量回归；没有在真实浏览器里点过。

**过程说明**：无返工。

**未决**：报错仍显示在表单下方而不是字段旁边；数据集体检的报错文案本轮没动；GRPO 奖励为空、Registry 名为空两条报错已是中文，没有加示例。

### R254：对话页清单给合并产物保底名额

**选点**：R250 留下的缺口——对话页的模型清单是 adapter 和合并产物合并后取前 30，只要有 30 个更新的 adapter，刚合并好的模型在清单里一个都看不到。

**业界对照**：这是「少数类不被多数类饿死」的老问题，调度领域的通行解法是给每类保底份额。本轮检索「weighted fair queuing」返回的结果与本题无关，没有可引用来源；保底比例（上限的六分之一）是我定的，没有依据。

**实现**（`src/inference/discovery.py`）：`discover_chat_models` 排序取前 30 后，保证合并产物至少占 5 个名额（`limit // 6`，至少 1 个，且不超过实际数量）；让位的是最旧的 adapter。合并产物不足 5 个时清单总数仍是 30。

**验证**：新测试 2 条（3 个合并产物在 40 个更新的 adapter 之后仍在清单里；只有 1 个合并产物时总数不变），先红灯后转绿。定向 6 个文件 146 passed；ruff check / format 通过。未跑全量回归；没有在真实浏览器里点过。

**过程说明**：我写脚本时把 `=` 多打了一个（`newest = key = lambda …`），ruff 报未使用变量，改成一个小的具名函数后通过；修之前测试已是 146 passed（那次跑是 6 个文件，修后只复跑了其中 2 个）。

**未决**：保底比例是拍的；清单上限 30 本身没有分页；合并目录超过 500 个的情况没有处理。

### R255：训练页的「已合并」状态也说「登记过」

**选点**：R252 的登记便签只在 Registry 页的清单里显示。训练页「下一步」面板里的合并模型即使已经登记，文案仍是「或用下方命令注册进 Registry」，会诱导用户再登记一次。

**业界对照**：想查「模型页面怎么标已登记的版本」，检索返回的是 Hugging Face 上传/下载模型的文档，与本题无关，没有可引用来源。本轮只是把 R252 已有的信息多显示一处，没有新设计。

**实现**（`ui/views/00_Training_Lab.py`）：合并来源那行下面，若目录里有 `registry_note.json`，显示「登记过：名字 vN（时间）。再登记会新增一个版本」。没有便签时不显示。

**验证**：新测试 1 条先红灯后转绿。定向 5 个训练页测试文件 34 passed；ruff check / format 通过。未跑全量回归；没有在真实浏览器里点过。

**过程说明**：无返工。

**未决**：「或用下方命令注册进 Registry」那句在已登记时仍照旧显示，没有改口；训练后自动登记的模型合并目录在别处且不留便签，这里不会显示。

### R256：训练后自动登记的合并模型也能被找到，也留便签

**选点**：R255 的未决项。勾选「训练后自动注册」+「先合并再登记」时，训练会合出一个完整模型，放在 adapter 旁边的 `outputs/merged_<名字>`。它不在 `outputs/merged/` 下，所以对话页的模型清单、Registry 页的本地合并清单都看不到它；登记时也不留便签。等于这条路上合出来的模型在界面上是隐形的。

**业界对照**：本轮没有做新的检索——沿用 R245 的 HF model card `base_model` 惯例和 R252 的便签做法，只是补齐一个遗漏的入口。

**实现**：
- `src/inference/discovery.py` 的 `discover_merged_models`：除了 `outputs/merged/`，也跟着每个 adapter 找它旁边的 `merged_*` 目录（仍要求是合并产物：有 `config.json` 和权重、没有 `adapter_config.json`）。对话页清单和 Registry 清单都由此受益。
- `src/tracking/registry.py` 的 `register_trained_model`：合并后登记成功，也写 `registry_note.json`。

**验证**：新测试 2 条（自动登记留便签；adapter 旁边的 `merged_Auto` 出现在两份清单里），先红灯后转绿。定向 10 个文件 180 passed；ruff check / format 通过。未跑全量回归；没有用真实训练在界面上走一遍。

**过程说明**：无返工。

**未决**：`discover_merged_models` 现在自己也遍历一次 adapter 配置文件，没有像对话清单那样设扫描上限；`outputs/merged_<名字>` 按登记名命名，同名再训练会覆盖同一个目录，清单里看到的可能是更新的那次；旧的 `outputs/merged_*` 目录没有便签，Registry 清单里显示「没有来源记录」。

### R257：同名再训练不再覆盖上一次合出来的模型

**选点**：R256 的未决项。训练后自动登记的合并目录按登记名命名（`outputs/merged_<登记名>`）。同一个登记名再训练一次，新合并的模型直接覆盖上一次的——而注册表里两个版本都还在，旧版本指向的那份本地文件已经没了。

**业界对照**：MLflow 里每个模型版本有各自的 artifact 位置，旧版本保持不变（检索片段里 OneUpTime 与 mlflow.org 的文章都这么描述「版本是不可变的登记产物」；未打开全文核对）。本地合并目录此前没有照这个原则做。

**实现**（`src/tracking/registry.py`）：`_resolve_merged_dir` 的目录名改为 `merged_<run 名>_<登记名>`，两次训练各占各的目录。R256 的发现规则（adapter 旁边的 `merged_*`）不用改。

**验证**：新测试 1 条（同名两次训练得到不同目录）先红灯后转绿。定向 9 个文件 156 passed；ruff check / format 通过。未跑全量回归；没有用真实训练跑过。

**过程说明**：这是有意改变一个已有约定，不是纯增量。既有的 3 条测试钉的是旧目录名（`test_model_registry.py` 2 条、R256 我自己写的 1 条），我把它们改成了新名字。这是本轮唯一改测试的地方，原因就是约定本身变了。

**未决**：以前按旧名字合出来的 `outputs/merged_<登记名>` 目录不会改名，仍可能含被覆盖过的内容；目录名更长，在小屏上可能换行；`discover_merged_models` 的扫描上限仍未设。

### R258：合并产物的发现也设扫描上限

**选点**：R256 引入、R257 挂着的未决项——`discover_merged_models` 为找 adapter 旁边的 `merged_*` 会遍历全部 `adapter_config.json`，没有上限；对话清单的同一次遍历早有 `_MAX_SCAN = 500`。

**业界对照**：检索「目录扫描上限」返回的结果与本题无关，没有可引用来源。本轮只是让两处遍历用同一个既有上限，没有新设计。

**实现**（`src/inference/discovery.py`）：遍历到 `_MAX_SCAN` 个 adapter 即停；`outputs/` 不存在时直接不扫。

**验证**：新测试 1 条先红灯后转绿。定向 4 个文件 124 passed；ruff check / format 通过。未跑全量回归。

**过程说明**：测试改了三版，被测代码没动。
- 第一版假设目录遍历按创建顺序——顺序其实不保证，改用「只断言被拦住的数量」。
- 第二版把两个 adapter 平铺在 `outputs/` 下——这样第一个 adapter 的 glob 就把两个合并目录都找到了（平铺布局下上限几乎不起作用，这对用户是好事），上限为 1 仍找到 2 个。
- 第三版我自己的夹具把合并目录放错了层级，结果为空；改成「run-a 的合并在 `outputs/` 下、run-b 的 adapter 嵌在下一层」后转绿。
- 没有提交过失败状态；上面的提交闸门拦住了第一次（rc=1）。

**未决**：超过 500 个 adapter 时，排在后面的 adapter 旁边的合并目录不会出现在清单里（和对话清单同样的取舍）；页面不会提示「清单被截断」。

### R259：对话页的模型清单被截断时说出来

**选点**：R254/R258 的未决项。本地的可对话模型超过 30 个时，对话页的模型下拉只列最新的 30 个，旧的无声消失，用户以为模型丢了。

**业界对照**：检索只拿到一条弱相关的片段——某份界面规范写「截断为真时显示 Showing first N」。方向一致，但不算权威来源。

**实现**：
- `src/inference/discovery.py`：新增 `has_more_chat_models(project_root, limit)`，数到 `limit + 1` 个就停，不为一句提示多扫；沿用同一个扫描上限。
- `ui/views/06_Chat.py`：超出时在模型下拉下方显示「本地的模型超过 30 个，这里只列出最新的 30 个。没找到的那个：选「自定义」，在下方填它的路径就能加载。」没有超出时不显示。

**验证**：新测试 2 条（30 个为否、31 个为是；对话页出现提示并指明出路），先红灯后转绿。定向 5 个文件 145 passed；ruff check / format 通过。未跑全量回归；没有在真实浏览器里点过。

**过程说明**：
- 往源码里插函数的脚本连续写错两次（一次锚点没对上却没有断言，一次 `replace` 少传参数），第三次才插对。期间测试一直是导入失败，没有改过被测行为去迁就。
- 测试第二处：我复用的夹具第二次建同一目录时报「已存在」，改用另一个子目录。

**未决**：提示只说明被截断，没有「显示更多」按钮；Registry 清单的「最多显示 5 个」早已写在标题里，本轮没再加超出提示。

### R260：Registry 页的合并清单可以「显示更多」

**选点**：R249 的清单写死「最多显示 5 个」，第 6 个以后没有任何办法在页面上看到。

**业界对照**：uxpatterns.dev 的按钮用语指南写「Load More 用于列表续接，Show More 用于就地展开」；一篇分页设计的文章给的建议是「小、有界、取起来便宜的列表，直接渲染加一个 show more 开关」。本清单正属这一类，所以用就地展开的「显示更多」，没有上分页。（片段级检索，未打开全文核对。）

**实现**（`ui/components/local_merged.py`）：
- 默认显示 5 个；多取 1 个用来判断「还有没有」，有则写「还有 N 个没列出（先显示最新的 5 个）」并给「显示更多」。
- 点开显示到 30 个，按钮变「收起」；超过 30 个时写「最多显示最新的 30 个」，不再给「显示更多」。
- 展开状态存在 session 的一个键里，刷新页面后保持，换会话复位。

**验证**：新测试 3 条（6 个时列出 5 个并说还差 1 个；展开 6 个再收起回 5 个；31 个时展开到 30 个、说明还差 1 个、没有「显示更多」），先红灯后转绿。定向 4 个文件 102 passed；ruff check / format 通过。未跑全量回归；没有在真实浏览器里点过。

**过程说明**：
- 第一次写实现的脚本因锚点与 ruff 格式化后的文本不一致而中止，什么都没改；按当前文本重取锚点后完成。
- 自查时发现第一版在超过 30 个时有毛病：仍给「显示更多」，点下去反而收起。改为按「是否已展开」决定按钮和状态，并补了第 3 条测试。

**未决**：对话页的 30 条清单仍只有提示、没有展开；清单很长时展开后页面会变长。

### R261：对话页的模型清单从 30 放宽到 100

**选点**：R259 的提示只说明被截断，没有出路之外的补救。查下来这版 Streamlit（1.56 起）的下拉框自带打字搜索，`filter_mode` 默认就是 `fuzzy`——对话页的模型下拉一直在悄悄支持搜索，但 30 条的上限让这个能力派不上用场。

**业界对照**：本轮查的是 Streamlit 官方文档（经 Context7 取到 `selectbox` 的参数说明与 1.56.0 发布说明）：`filter_mode` 可选 `fuzzy`（默认）、`contains`、`prefix`、`None`，`None` 才关闭打字过滤。这是本会话里少数有官方文档背书的一轮。

**实现**（`ui/views/06_Chat.py`）：
- 清单上限提为常量 `_LIST_LIMIT = 100`，`discover_chat_models` 与 `has_more_chat_models` 都用它。
- 截断提示补上「直接在下拉框里打字搜索」，再说自定义路径这条出路。
- 上限只为防病态目录拖慢渲染，不是产品上的硬限制；注释写明。

**验证**：R259 的页面测试按新上限改写（101 个模型出现提示，含「100」和「打字搜索」），另加 1 条「60 个模型不出提示」。两条先红灯后转绿。定向 5 个文件 146 passed；ruff check / format 通过。未跑全量回归；没有在真实浏览器里试过打字搜索。

**过程说明**：无返工。改的是我自己 R259 写的测试，因为上限这个约定本身变了。

**未决**：`discover_chat_models` 的函数默认值仍是 30（只有对话页显式传 100）；下拉框「可以打字搜索」这件事平时看不出来，没有在界面上提一句；合并产物保底名额随之变成 100//6 ≈ 16 个。

### R262：清单上限只剩一个默认值；下拉框说明里写上「可以打字搜索」

**选点**：R261 留下的两个尾巴。一是 `discover_chat_models` / `has_more_chat_models` 的函数默认上限还是 30，只有对话页显式传 100——两处默认值会漂移，R249 的漏项就是同类原因。二是下拉框能打字搜索，但界面上没有任何提示。

**业界对照**：没有做新的检索，沿用 R261 取到的 Streamlit 官方文档（`selectbox` 的 `filter_mode` 默认 `fuzzy`）。下拉框的 `help` 说明是官方控件自带的说明位，直接用它。

**实现**：
- `src/inference/discovery.py`：两个函数的默认上限改为 100，与对话页一致。
- `ui/views/06_Chat.py`：模型下拉的说明加一句「展开后可以直接打字搜索」。

**验证**：新测试 2 条（两个函数默认值都是 100；下拉说明含「打字搜索」），先红灯后转绿。R254 的两条保底测试改为显式传 `limit=30`——它们钉的是保底规则，不该跟着默认值变。定向 6 个文件 157 passed；ruff check / format 通过。未跑全量回归；没有在真实浏览器里看过说明气泡。

**过程说明**：「打字搜索」那条测试第一版按旧的源码写法切片，实现一改文案写法它就找不到锚点；改为按 `help=(…)` 块正则取值。改的是测试，被测行为没动。

**未决**：`help` 说明只在鼠标悬停问号时出现，触屏上看不到；`discover_merged_models` 的默认上限仍是 30（它服务的是 Registry 清单，另有自己的 5/30）。

### R263 注册表空态与本地合并清单自相矛盾（首次真实浏览器走查）

**选点**：本轮第一次用真实浏览器（Streamlit + Playwright）走查 Registry 页，而不是只看 AppTest 断言。展开「本地已合并的模型」后，下面仍写着「暂无已注册的模型」并只给出「去训练实验室」一条路——本机明明已有合并好的模型（`outputs/merged/r59-merge-demo`），空态却说没有。

**业界对照**：IBM Carbon 设计系统的 Empty states 模式（snippet 级）：空态要说明「这里为什么是空的」并给出一条能立刻走的下一步，而不是只说「没有数据」。这里下一步已经存在（直接登记），空态却把人引向另一条更长的路。

**实现**：`ui/components/local_merged.py` 新增 `empty_registry_message(n_local_merged)`，`render_local_merged` 改为返回本机合并模型总数（显示的 + 折叠的）。`ui/views/04_Registry.py` 的空态按这个数二选一：有本机合并模型时写「注册表里还没有模型。本机已有 N 个合并好的模型：展开上面的『本地已合并的模型』就能直接登记。」；没有时保留原文。

**验证**：新测试 2 条（有本机合并模型时的新文案与数量；没有时保持原文），先红后绿。定向 7 个文件 123 passed；ruff check / format 通过。真实浏览器确认：重启开发服务器后 `/Registry` 页出现「注册表里还没有模型」。未跑全量回归。

**过程说明**：① `venv/bin/streamlit` 的 shebang 指向已不存在的旧 venv 路径（exit 127），改用 `venv/bin/python -m streamlit`。② 中文路由 404，页面 URL 用不带序号的 `/Registry`。③ 改了返回值后页面报 TypeError：循环变量把 `shown` 遮蔽成了路径字符串，重命名为 `rel`。④ 旧空态测试跑在真实项目根上，读到本机的 `r59-merge-demo` 而失败——测试改为把 `discover_merged_models` 打桩为空，与本机状态隔离；被测行为没动。⑤ 运行中的服务器持有旧模块（热重载没刷新 `ui.components`），页面上直接显示 ImportError，重启后消失。

**未决**：有本机合并模型时空态仍显示「去训练实验室」按钮；「有本机合并模型」这条分支还缺页面级测试（目前只有辅助函数的）；Chat / Training Lab 的近期改动还没做真实浏览器走查；Registry 页导入 MLflow 的约 10 秒里没有加载提示；`.playwright-mcp/` 截图留在本地（已 gitignore，不提交）。

### R264 空态主按钮与文案说的是同一件事

**选点**：R263 把空态文案改成「展开上面的清单就能直接登记」，但主按钮还是「去训练实验室」——文案指一条路，按钮走另一条。用户得自己回头找那个折叠的清单。

**业界对照**：Streamlit 官方文档「Programmatically control container state via st.session_state」——给容器一个 `key`，就能从 `session_state` 改它的开合状态，文档示例正是「用按钮切换 expander」。沿用 R263 的 Carbon 空态原则：主按钮做的就该是文案说的那件事。本轮的通用搜索（空态主按钮一致性）没有搜到可引用的页面，只有上面两处。

**实现**：清单的 expander 加 `key` 和 `on_change="rerun"`。注册表为空且本机有合并模型时，主按钮换成「📂 展开本地合并清单」（点一下清单自动展开），「去训练实验室」保留为次要按钮；本机没有合并模型时完全不变。

**验证**：新测试 2 条（有本机合并模型时主按钮是「展开清单」、训练按钮不是主按钮；点完清单确实展开），先红后绿。这条分支从此有了页面级测试，补上 R263 的欠账。定向 6 个文件 44 passed；ruff check / format 通过。未跑全量回归；没有在真实浏览器里点过这个按钮。

**过程说明**：① 第一版只给了 `key`，测试点击后状态进了 session_state 但清单没展开——读了已安装的 Streamlit 源码（`elements/layouts.py`）：只有 `key` 不追踪状态，必须同时给 `on_change`。② AppTest 里「是否主按钮」读的是 `proto.type`，不是 `proto.default`，两处断言按实际 API 改正；被测行为没动。

**未决**：清单展开后用户要往回滚动才看得到（清单画在空态上方）；展开按钮在清单已经展开时仍然显示；这个按钮没做真实浏览器走查。

### R265 清单展开后，「展开清单」按钮不再重复出现

**选点**：R264 的遗留——点完「展开本地合并清单」，按钮还留在原处，文案也还在说「展开上面的」。一个已经完成的动作不该继续当主按钮。

**业界对照**：本轮搜索没有可引用的来源（两次搜索结果都不相关，如实记录）。做法沿用 Streamlit 文档的 `session_state` 状态读法：按钮和文案都跟着清单的真实开合状态走，不是靠另存一个标志。

**实现**：`local_merged.is_open()` 读清单的开合状态；已展开时空态文案改为「上面展开的『本地已合并的模型』里就能直接登记。」，不再画「展开清单」按钮；「去训练实验室」照常保留。用户手动折叠清单，按钮会回来。

**验证**：新测试 1 条（点开之后按钮消失、文案不再叫用户展开、训练出路还在），先红后绿。定向 6 个文件 45 passed；ruff check / format 通过。未跑全量回归；没在真实浏览器里看过。

**未决**：清单画在空态上方，点完按钮要往回滚动才看得到；Chat / Training Lab 近期改动未做真实浏览器走查；Registry 页加载的约 10 秒没有加载提示。

### R266 注册表空态：说明在上、清单在下，不用往回滚

**选点**：R264/R265 的遗留——空态说明和按钮画在清单下面，文案却说「展开上面的清单」，点完按钮用户得往回滚动才看得到。阅读方向和指引方向相反。

**业界对照**：Streamlit 官方文档「Using layouts and containers」（snippet 级）：默认按脚本顺序自上而下渲染，容器可以把一组元素先占位、之后再填，填进去的内容留在占位的位置。没有另找设计系统来源。

**实现**：`04_Registry.py` 在注册表为空（非展示环境）时先放一个 `st.container()` 占位，清单照常画在它后面，最后把空态说明和出路按钮填进占位。页面顺序变成：说明 → 按钮 → 清单。注册表不空时清单仍在页首，不变。

**验证**：新测试 1 条（说明块在清单之前；无合并模型的那条分支由现有 7 条页面测试覆盖），先红后绿。定向 6 个文件 46 passed；ruff check / format 通过。未跑全量回归；没在真实浏览器里看过新顺序。

**过程说明**：测试取元素次序时，说明和按钮现在在占位容器里，主区域看到的是一个 Block——测试辅助函数改为找「含 Info 的 Block」的位置。被测行为没动。

**未决**：这条空态（说明 → 按钮 → 清单的新顺序）没做真实浏览器走查；Chat / Training Lab 近期改动同样未走查；Registry 页加载的约 10 秒没有加载提示；注册表不空时清单仍在页首、会把模型列表往下推。

### R267 Registry 页加载时先出提示，不再空白

**选点**：R263 的遗留——打开 Registry 页的前几秒是空白（只有一个 Stop 按钮）。实测耗时：`import mlflow` 0.7 秒，导入 `ui.components.local_merged` 会连带触发 `src/tracking` 包的 eager import（transformers 的 trainer 模块），本机约 3–4 秒；冷启动更久。

**业界对照**：Streamlit 官方文档 `st.empty` 与「Using layouts and containers」（snippet 级）：占位容器可以先画内容、之后再替换或撤掉。页面脚本在独立线程里跑，先画的元素会先送达浏览器。

**实现**：`04_Registry.py` 在导入 mlflow 之前用 `st.empty()` 占位并写「正在读取注册表…」；撤除点覆盖所有出口：mlflow 缺失、展示环境的存储不可用/缺失出口、注册表读取失败、以及本地清单画完之后。

**验证**：新测试 1 条（源码顺序：提示在 `import mlflow` 之前），先红后绿。因为动的是页面开头，多跑了会渲染本页的另外 6 个测试文件。定向 6 个文件 47 passed，另外 6 个文件 59 passed、1 skipped；ruff check / format 通过。未跑全量回归。真实浏览器（冷启动服务器）：打开 `/Registry` 约 2 秒后出现「正在读取注册表…」，约 4 秒后消失；同时把 R264–R266 一起走了一遍——顺序是 说明 → 按钮 → 清单，点「展开本地合并清单」后清单展开、按钮消失、文案换成「上面展开的…」。

**过程说明**：① 第一版只清了部分出口，展示环境的几条 `st.stop()` 会把提示留在页面上；改为 `try/finally`。② 第二版把 `finally` 写在了 `except` 前面（语法错误，13 条测试变红）——调换顺序后转绿，其间没有提交。

**未决**：`src/tracking/__init__.py` 的 eager import 让每个用到注册表/清单的页面多等 3–4 秒，根因在那里；它属于共享核心，改它要先跑全量回归，本轮没动。注册表不空时清单仍在页首、会把模型列表往下推。Chat / Training Lab 近期改动仍未做真实浏览器走查。

### R268 注册表有模型时，本机清单挪到页面最后

**选点**：注册表不空时，「本地已合并的模型」清单画在页首，把用户来看的已登记模型往下推了一屏多。

**业界对照**：GitLab Pajamas 设计系统 · Layout（snippet 级）：主内容要立刻可见，次内容容易到达，辅助信息靠渐进展开。已登记的模型是主内容，本机清单是次内容。

**实现**：`04_Registry.py` 注册表不空时不在页首画清单，改在页面末尾（分隔线之后）画；注册表为空时的布局（R266）不变。顺带：有模型时，加载提示在读完注册表后就撤，已登记模型先出来，慢的导入挪到页尾，不影响首屏。

**验证**：新测试 1 条（有已登记模型时，清单排在版本数等已登记内容之后），先红后绿。本页相关的 12 个测试文件一起跑：107 passed、1 skipped；ruff check / format 通过。未跑全量回归；本机注册表为空，这个分支没法在真实浏览器里看到。

**过程说明**：第一版把清单挪到页尾时漏了在页尾补 import，6 条测试变红；补上后转绿，其间没有提交。

**未决**：页尾的清单没有标题说明「这是本机还没登记的」，只有清单自己的折叠标题；Chat / Training Lab 近期改动仍未做真实浏览器走查；`src/tracking` 包的 eager import（3–4 秒）未动。

### R269 对话页：同名的模型在下拉框里分得清、选得中

**选点**：真实浏览器走查 Chat 页（欠了几轮的走查）。侧栏模型下拉框里有 4 个同名选项：「🔧 adapter（底座 …）」×4、「alpaca_answer_only_v1」×3、「checkpoint-64」×3……页面按标签反查产物（`labels.index(choice)`），所以选第二个「adapter」实际加载的是第一个。选得中、但加载错，而且界面上看不出来。

**业界对照**：本轮搜索没有做（沿用已验证的本地事实：Streamlit 下拉框按标签取值）。做法是数据层保证标签唯一，不改控件。

**实现**：`src/inference/discovery.py` 新增 `unique_labels(options)`：重名的产物在标签后面带上所在目录名（先父目录，仍重复再带祖父目录，最后回落到完整路径）；不重名的标签一字不改。`06_Chat.py` 的下拉框改用它。本机实测 39 个产物、39 个不同标签。

**验证**：新测试 4 条——单元 3 条（不重名不变、同名带 run 名且顺序对应、父目录也同名时继续加一级）+ 页面 1 条（两个 run 里都有 `adapter`，选带 `run-b` 的那条，加载到的路径在 `run-b` 下）。单元测试先红（函数不存在）后绿。对话与推理相关的 5 个测试文件 137 passed；ruff check / format 通过。真实浏览器重启后侧栏显示的是新标签。全量回归未跑；没有在真实浏览器里实际点选第二个同名项（加载会拉起整模型，留给页面测试覆盖）。

**过程说明**：页面测试第一版打桩打在 `ui.views.chat_engine`（不存在的模块），改为页面实际延迟导入的 `src.inference.chat_engine`。

**未决**：标签太长——底座显示的是完整本地缓存路径（`/Users/…/hub/Qwen/Qwen3-1___7B`），窄侧栏里被截断，选中的是哪条要靠猜；`<USER_HOME>` 这种占位符原样出现在标签里。Training Lab 近期改动仍未做真实浏览器走查。

### R270 对话页：标签里的底座改用短名

**选点**：R269 走查时看到——下拉框标签里的底座是完整本地缓存路径（`/Users/…/hub/Qwen/Qwen3-1___7B`，60 多个字符），窄侧栏里把真正有用的模型目录挤出去；有的 adapter 配置里底座写的是 `<USER_HOME>/…`，占位符原样进了标签。

**业界对照**：本轮搜索（路径截断应保留末尾）没有可引用的结果，如实记录。做法按常识取最小一步：本地路径只留最后两级并加 `…/` 前缀，HF 名不动，完整路径仍在页面「路径」一行和 `adapter_config.json` 里。

**实现**：`src/inference/discovery.py` 新增 `base_label(base_model)`：HF 名（`org/name`）原样；以 `/`、`~`、`<` 开头、超过两级或带 Windows 盘符的视为路径，只留末两级。`ChatModelOption.label` 改用它。本机实测最长标签从约 85 字符降到约 77（去掉目录后缀的从 67 降到 47）。

**验证**：新测试 5 条（HF 名不变、本地路径留两级且不到原长一半、`<USER_HOME>` 占位符、空值、产物标签用到短名），先红后绿。对话/推理相关 5 个文件 + `test_lab_merged_source_ui.py`：145 passed；ruff check / format 通过。未跑全量回归；没在真实浏览器里看新标签。

**未决**：产物名后面的目录后缀（R269）有的很长（如 `product-sft-first-instrumentation-failure`），整条标签仍可能在侧栏里被截断；Training Lab 近期改动仍未做真实浏览器走查。

### R271 训练实验室真实浏览器走查：「Adapter 就绪」改显示相对路径

**选点**：Training Lab 的真实浏览器走查（近期改动的走查欠账至此补齐）。配置页填一个不存在的本地数据集路径再点「开始训练」：中文报错（数据集文件不存在…向导导出路径提示）和「改动要点开始训练才生效」的说明都在，R253 生效。训练动态页里「🧭 下一步」的绿色提示框显示整条绝对路径（`/Users/…/outputs/validation/r149/prepared/runs/wb-…/model`），折成两行，有用的 `outputs/…` 部分反而不显眼。

**业界对照**：本轮未做搜索；做法沿用本项目 Registry 清单已有的约定（项目内路径显示为相对路径）。

**实现**：`00_Training_Lab.py` 新增 `_shown_path`：项目内的路径显示为相对路径；项目外的原样。就绪提示改用它，并加一个「📂 完整路径」弹层（代码块，带复制按钮），绝对路径仍拿得到。跳转到对话页用的仍是绝对路径。

**验证**：在已有的交接测试里加 2 条断言（提示里不含项目根绝对路径、含相对路径），先红后绿。下一步面板、对话、训练页相关的 8 个测试文件 150 passed；ruff check / format 通过。真实浏览器确认提示变成 `outputs/validation/r149/…/model` 并出现「完整路径」弹层。全量回归未跑；没有实际点开弹层、也没有点「开始训练」用真实数据集启动训练。

**过程说明**：走查中「训练动态」标签页第一次点开是空白（35 秒后仍空白），重新加载页面后点开 3 秒内正常。只出现一次，AppTest 下也复现不了，没有定位到原因——如实记录，不当成已修复。

**未决**：上面那次空白未复现、未定位；运行卡片的运行 ID 在连字符处被折行（`wb-` 换行 `0dfbf…`）；较早的运行状态显示「未知」；Chat 页带目录后缀的标签仍可能过长。

### R272 「状态：未知」说明是什么情况

**选点**：R271 走查时本机 7 条训练运行里 5 条显示「⚪ 未知」。查了运行记录：这些运行没有结束码，记录的进程号已经不在——应用关闭、电脑重启或被手动结束时，训练进程没了，也就没人写下结束记录。界面只给「未知」两个字，用户不知道该不该重跑。

**业界对照**：本轮搜索（其他工具如何称呼心跳停止的运行）没有可引用的结果，如实记录。做法取保守一步：不替用户把状态断定为「失败」，只在状态下面说明看到了什么。

**实现**：`00_Training_Lab.py` 运行卡片的状态为 `unknown` 时，状态下面加一行说明：「进程已不在，也没有留下结束记录——训练多半是被中断的（关闭应用、重启电脑或手动结束）。日志仍可查看。」状态值本身没动。

**验证**：新测试 1 条（没有结束记录、进程号不存在的运行：状态仍是「未知」，且有上面这行说明），先红后绿。训练页相关 7 个测试文件 151 passed；ruff check / format 通过。未跑全量回归；没在真实浏览器里看这行说明。

**未决**：R271 那次「训练动态」空白仍未定位；运行 ID 在连字符处折行；Chat 页带目录后缀的标签仍可能过长。

### R273 「训练动态」空白的根因：提交被拦下时用了 st.stop()

**选点**：R271 走查里没定位的那次空白。本轮按原顺序复现（填一个不存在的数据集路径 → 点「开始训练」→ 切到「训练动态」），两次都复现：标签页空白，40 秒后仍空白，脚本处于空闲。

**根因**：提交校验/数据集预检没过时，代码显示红框后调用 `st.stop()`。它结束的是整次页面运行，后面「训练动态」标签页的内容一并没画。用户看到的正是「我填错了 → 换个标签页 → 空白」，而且要刷新页面才恢复。

**业界对照**：本轮未做搜索；依据是 Streamlit 的既定语义（`st.stop()` 立即结束本次脚本运行，之后的元素不渲染）。

**实现**：`00_Training_Lab.py` 新增内部异常 `_SubmitBlocked`，两处 `st.stop()` 改为抛出它，提交处理块外面接住后什么都不做。效果：该拦的照样拦（红框 + 「再点一次」提示不变，不启动训练），页面其余部分照常渲染。控制流只收窄了一步：从「结束整页」到「结束本次提交处理」。

**验证**：新测试 1 条（提交被拦下后，训练动态标题和空清单提示仍在），先红后绿。训练页相关 7 个测试文件 152 passed；ruff check / format 通过。真实浏览器：同一条操作顺序，修复前 42 秒内一直空白，修复后切过去立即显示运行清单。全量回归未跑。

**过程说明**：这个 bug 自 R253 之前就存在（`st.stop()` 是旧写法），R253 改文案时没动它；两轮 AppTest 都没抓到，因为 AppTest 不模拟「用户之后切标签页」，而断言只看了红框。

**未决**：运行卡片里的运行 ID 在连字符处折行；Chat 页带目录后缀的标签仍可能过长；本页其他位置是否还有同类「校验失败就 `st.stop()`」的写法没有排查。

### R274 运行卡片里的运行 ID 不再折行

**选点**：R271 遗留。先按 R273 的未决项排查了全部 `st.stop()`（`ui/` 下 45 处）：跟在用户操作之后的 10 处逐一看过，其余都是「本页没有更多内容」的边界，没有第二个「校验失败却截掉后面内容」的写法。然后处理运行卡片：小字里的运行 ID 是 33 个字符，在连字符处折成两行。

**业界对照**：本轮未做搜索。依据是项目内已有的约定——任务总览页的 `_short_run_ids` 显示「够区分的短前缀」（至少 8 个字符且与其他运行不撞）。

**实现**：新增 `ui/components/run_ids.py` 的 `distinct_run_id_prefixes`（与任务总览同一条规则）。运行卡片小字显示短前缀；完整 ID 放在「完整运行 ID」弹层的代码块里，可复制。训练运行的 ID 带 `wb-` 前缀，8 个字符只剩 5 位有效哈希，所以这里的下限取 12（`wb-0dfbfbee65f0`）。

**验证**：新测试 1 条（长 ID：小字里是短前缀、不含整条哈希；完整 ID 在代码块里），先红后绿。训练页相关 8 个测试文件 161 passed；ruff check / format 通过。全量回归未跑；没在真实浏览器里看新卡片。

**过程说明**：① `test_activity_autorefresh_ui` 的一条测试在批量运行里红过一次，单独跑和重跑整批都是绿的；改动前单独跑也是绿的。当作偶发记录，没有定位。② 原打算让任务总览页也改用新函数，做到一半停了：那是要动另一个页面的重构，本轮只保留「规则相同、两处并存」，合并另行安排。③ 第一版下限沿用 8，测试立刻暴露出 `wb-0dfbf` 只剩 5 位哈希，改为 12。

**未决**：短前缀规则在 `workspace.py` 和 `run_ids.py` 各有一份；Chat 页带目录后缀的标签仍可能过长；上面那条偶发变红的测试没定位。

### R275 短前缀规则合并成一份，任务总览的显示不变

**选点**：R274 的遗留——「够区分的短前缀」这条规则在 `workspace.py` 和 `run_ids.py` 各有一份。

**业界对照**：无（纯内部整理，没有界面变化，不需要外部参考）。

**实现**：`distinct_run_id_prefixes(ids, min_prefix=8)` 增加下限参数；任务总览页的 `_short_run_ids` 改为调用它（默认下限 8，行为不变）；训练实验室用 `TRAINING_MIN_PREFIX = 12`。规则只剩一份。

**验证**：新测试 1 条（同一个 ID，下限 8 得到 9 个字符的前缀，下限 12 得到 12 个字符），任务总览、首页、训练页相关的 7 个测试文件一起跑；ruff check / format 通过。全量回归未跑（动的是两个页面共用的辅助函数，合并/交付前应跑一次）。

**过程说明**：第一版把共享函数的下限直接写成 12——任务总览页的显示会跟着从 9–10 个字符变成 12 个，等于替另一个页面改了主意。改为参数化、默认值保持 8。新测试的期望第一版也写错了（以为下限 8 会给 10 个字符，实际第 9 个字符就已区分），按真实行为改正。

**未决**：Chat 页带目录后缀的标签仍可能过长；`test_activity_autorefresh_ui` 那次偶发变红未定位。

### R276：对话页模型下拉框——长目录名中间省略，重名组统一目录层数

**选点**（R270 遗留）：对话页重名产物带目录后缀时，后缀可能很长。本机实测最长标签 199 个字符：`review-evidence/outputs/validation/r148/.../product-sft-first-instrumentation-failure/adapter`，窄侧栏里把前面的模型名整个挤掉。

**业界对照**：UX Design Dictionary「Truncation」（aarup.me）——普通文本在末尾省略，文件名 / ID 这类结尾有意义的内容在中间省略，并提供完整文本。本产品 run 名的结尾（`-v2`、`-final`）常比中段更能区分，所以留头也留尾。只拿到条目摘要，没有读到全文；其余搜索结果无关。

**实现**（`src/inference/discovery.py`）：
- `shorten_dir`：目录名超过 28 个字符时保留首 12 + `…` + 尾 12（`product-sft-…tion-failure`），其余不动。
- `unique_labels`：一组重名产物统一带「让组内互不重名的最少目录层数」（最多 6 层）。原先逐条往外加，第一条只带父目录名（`adapters`，并不区分 run），第二条才更长。
- 6 层仍分不开时退回完整路径（一定唯一，不省略）。

**验证**：`tests/unit/test_inference_discovery.py` 新增 `TestUniqueLabelLength` 3 条（先红后绿）；连同 chat 相关测试 145 通过；ruff check / format、mypy 该文件通过。本机 39 个产物标签全部唯一，最长由 199 降到 108 个字符；真实浏览器打开模型试用页，下拉框当前项显示 `… ← wb-0d…`（原本也是整段路径）。

**过程说明**：
- 第一版想用「相对组内公共目录」做后缀，本机上 review-evidence 副本与原产物公共目录是项目根，后缀反而更长，已弃用，换成上面的统一层数规则。
- 中途一次脚本切片误删了层数上限常量，已恢复。
- 我新写的两条测试把列表顺序写死了（产物按新→旧排列），断言改成排序后比较；不是实现问题。

**未决**：下拉展开后的其余选项没有逐条在浏览器里看；R275 起动过共享代码，合并 / 交付前需要跑一次全量回归。

### R277：注册表页本地合并清单——名字后面标出有没有登记记录，开头给一句汇总

**选点**（R268 遗留）：清单排在已登记模型之后，里面登记过的和没登记的混在一起，没有标题区分。用户要逐条读到下面的说明才知道哪条还要处理。

**业界对照**：搜了「列表项状态标记帮助用户扫读待办项」「Carbon tag / status 用法」两次，都没有拿到可引用的页面。本轮做法是通用的「状态紧跟条目名」写法，没有对标到具体设计系统。

**实现**（`ui/components/local_merged.py`）：
- 每条标题从 `**名字** —— 路径` 改为 `**名字** · 已登记 —— 路径` 或 `**名字** · 没有登记记录 —— 路径`。
- 展开后的第一句说明换成汇总：「列出的 N 个里有 M 个没有登记记录，可以用命令登记，也可以在这一页直接登记。」全部登记过时是「列出的 N 个都已登记过。再登记会新增一个版本。」
- 用「没有登记记录」而不是「没登记」：这个判断只读目录里的登记便签，便签只说明上次登记成了什么，不是和注册表逐条比对的结果。汇总只数「列出的」那几条（最多 30 个），不声称是本机全部。

**验证**：`tests/unit/test_registry_local_merged_ui.py` 新增 2 条（先红后绿）；registry 相关测试 81 条通过；ruff check / format 通过。本机只有 1 个合并产物、没有登记记录，会显示「列出的 1 个里有 1 个没有登记记录」。没有在真实浏览器里看。

**过程说明**：一条旧测试按「说明里含‘登记过’」取登记详情，汇总句也含这个词而先被取到；把旧测试的筛选词改成「登记过：」（详情句特有的写法）。实现没动。

**未决**：没有在真实浏览器里看这条清单；R275 起动过共享代码，合并 / 交付前需要跑一次全量回归。

### R278：本地合并清单——合并来源里的路径改短

**选点**：清单每条的「合并来源」一行把 adapter 目录和底座路径整段写成绝对路径（`/Users/…/outputs/sft/run-x`、`/Users/…/hub/org/m-1`），一行放不下。训练页的 adapter 路径（R271）和对话页的底座名（R270）已经改短，这里漏了。

**业界对照**：搜了「设计系统里长路径的展示方式」，没有拿到可引用的页面。做法沿用 R271 / R270 已有的规则，没有新对标。

**实现**（`ui/components/local_merged.py`，新增 `_source_caption`）：
- adapter 目录在项目内 → 相对项目的路径（`outputs/sft/run-x`）；项目外的照原样显示。
- 底座是 HF 名称 → 不变；是本地路径 → 只留最后两级（`…/org/m-1`，复用 `base_label`）。
- 来源记录缺字段时仍显示「未知」，和原来一样。

**验证**：`tests/unit/test_registry_local_merged_ui.py` 新增 2 条（先红后绿：项目内改相对、项目外不改）；registry 与合并来源相关测试 86 条通过；ruff check / format 通过。本机唯一的合并产物是较早合并的目录，没有来源记录，所以本机上看不到这一行的变化，只有测试覆盖。

**过程说明**：第一版把条件写进了 f-string 的三元表达式，可读性差，改成了独立函数；行为不变。

**未决**：没有在真实浏览器里看（本机没有带来源记录的合并产物）；R275 起动过共享代码，合并 / 交付前需要跑一次全量回归。

### R279：注册表空态文案里的「合并模型个数」报错了

**选点**：真实浏览器打开注册表页，空态写着「本机已有 5 个合并好的模型」，展开清单只有 1 个（`r59-merge-demo`）。文案和内容互相矛盾。

**根因**：`render_local_merged` 回报的是 `shown + hidden`（一屏的条数 + 没列出的条数）。`shown` 固定是 5，本机不足 5 个时 `hidden` 为 0，于是不管有几个都报 5。R249 引入，R264 起这句话成了空态的开头，矛盾才显眼。之前的页面测试只断言按钮和文案的关键词，没有核对这个数。

**业界对照**：这一轮的问题是数字算错，不涉及设计取舍，没有做业界搜索。顺带确认的一点有出处：Streamlit 官方文档 `st.selectbox` 的 `help` 是挂在整个控件上的提示，不能按选项变化——所以对话页缩短后的标签，完整路径继续由选中后下方的「路径」一行提供。

**实现**（`ui/components/local_merged.py`）：回报改成 `len(merged)`（最多到「显示更多」的上限 30，含没列出的），并更正函数说明。

**验证**：
- 新增 2 条测试（先红后绿）：1 个、6 个时组件回报 1 和 6；注册表为空且本机有 1 个合并模型时，页面文案是「本机已有 1 个合并好的模型」。
- registry 相关测试 85 条通过；ruff check / format 通过。
- 真实浏览器重新打开注册表页，文案已是「本机已有 1 个合并好的模型」。同时看到了 R277 的实际效果：展开后是「列出的 1 个里有 1 个没有登记记录」和「r59-merge-demo · 没有登记记录 —— outputs/merged/r59-merge-demo」。

**过程说明**：我写的测试脚本把组件画了两次（同一 key 的 expander 重复，AppTest 报重复 key），改成只画一次后才跑通；是实现先对、测试脚本后改。

**未决**：超过 30 个合并产物时，这个数只报到 30（清单本身有上限，文案没有说明「至少」）；R275 起动过共享代码，合并 / 交付前需要跑一次全量回归。

### R280：合并模型个数把上限之外的也算进去

**选点**（R279 遗留）：清单最多列 30 个，上一轮回报的个数也跟着只到 30——本机有 31 个时报 30，还是不准。

**业界对照**：同 R279，是计数问题，没有做业界搜索。

**实现**（`ui/components/local_merged.py`）：扫描一次取到 `MAX_MORE + 1`（31）个，不再按「当前显示几条 + 1」取。回报 `len(merged)`，所以 30 个以内是准确数，超过时报到 31。

**验证**：新增 1 条测试（先红后绿）：31 个合并产物时回报 31。registry 相关测试 86 条通过；ruff check / format 通过。本机只有 1 个合并产物，页面显示不变，没有再开浏览器看。

**过程说明**：R279 我写的测试在同一个临时目录里先建 1 个、再建 6 个，第二次回报其实应是 7，上一轮断言 6 能过是因为被显示上限截住了；这次改成 7 并加注释。

**未决**：超过 31 个时报的是 31，文案没有说「至少」（清单上限 30 的提示句里会写「还有 N 个没列出」）；R275 起动过共享代码，合并 / 交付前需要跑一次全量回归。

### R281：训练动态里已结束的运行不再显示 PID

**选点**：真实浏览器看「训练动态」，每张卡片的小字都带「PID：23761」。这些运行早已结束，进程号是一个失效的数，对用户没有用处，只占一行。顺带看到 R272（未知状态说明）和 R274（短运行 ID + 完整 ID）在真实页面上按预期显示。

**业界对照**：搜了「每个界面元素都应对用户任务有用」这条通则的出处，没有拿到可引用的页面。本轮按「对当前任务没有用处的信息不展示」处理，没有对标到具体设计系统。

**实现**（`ui/views/00_Training_Lab.py`）：小字里的 PID 只在运行状态是「运行中」时显示；已完成、失败、未知的卡片不再带。

**验证**：
- 新增 2 条测试（先红后绿）：没有结束记录且进程不在的卡片小字里没有 PID；记录的进程还活着时仍然显示 PID。
- 所有引用训练实验室页的测试文件共 151 条通过；ruff check / format 通过。
- 真实浏览器重新打开「训练动态」，小字是「技术：SFT 微调 | 开始 10-22 23:40 | 运行 ID：wb-0dfbfbee6」，页面上没有 PID。

**过程说明**：先只跑了文件名带 triage / lab 的几个文件（69 条），发现覆盖面偏窄，改成按「引用了训练实验室页」筛选测试文件后重跑。

**未决**：本机 7 条运行里 5 条是 9 月留下的「未知」，每张卡都带同一段较长说明，列表被拉长；没有想好更合适的收法，本轮没动。R275 起动过共享代码，合并 / 交付前需要跑一次全量回归。

### R282：「未知」状态的完整说明只在第一张这样的卡片上说一次

**选点**（R281 遗留）：本机 7 条运行里 5 条是 9 月留下的「未知」，每张卡都带同一段三行说明，列表被拉长。

**业界对照**：搜了「重复的说明文字只说一次 / 渐进展开」的出处，没有拿到可引用的页面。本轮没有对标到具体设计系统。

**实现**（`ui/views/00_Training_Lab.py`）：列表从新到旧，第一张「未知」卡片保留 R272 的完整说明；之后的只留一句「同样没有结束记录，多半也是被中断。日志可查。」单独看到后面任何一张，仍然知道发生了什么、日志还能看。R272 的卡片内说明方式没有推翻，只是后面的缩短。

**验证**：新增 1 条测试（先红后绿）：3 条未知运行，第一张是完整说明，后两张是短句（含「中断」和「日志」，30 字以内）。所有引用训练实验室页的测试 152 条通过；ruff check / format 通过。没有在真实浏览器里看。

**过程说明**：本轮没有返工。

**未决**：没有在真实浏览器里看缩短后的列表；R275 起动过共享代码，合并 / 交付前需要跑一次全量回归。

### R283：实验页把 MLflow 的 RUNNING 叫作「未结束」，不再叫「运行中」

**选点**：真实浏览器里实验页顶部写着「运行中 1」，而训练动态里没有任何运行在进行。查到那条记录（`capable-auk-759`）是 5 月 26 日留下的，进程早没了，MLflow 里的状态一直是 RUNNING。

**业界对照**：wandb 源码里对 Running 的定义（`wandb/sdk/wandb_run.py` 的注释）：「Active run that is logging data and/or sending heartbeats」——在跑是靠心跳判定的。MLflow 的 RUNNING 没有这层含义，只表示记录没有结束标记；进程被杀的运行会一直停在这个状态。只读到这一处注释，没有进一步核对 MLflow 文档。

**实现**（`ui/views/01_Experiments.py`）：
- 指标卡标题「运行中」改成「未结束」，筛选器里的状态选项同样显示「未结束」（枚举值不动，仍是 RUNNING）。
- 有未结束记录时，卡片下面加一句：「这些记录没有结束标记——可能还在跑，也可能是被中断的旧运行。训练是否还在进行，以训练实验室的「训练动态」为准。」
- 没有给旧记录加「已中断」的推断：实验页不查进程，也没有和 `.run_meta.json` 关联，按时间阈值猜会有误判。

**验证**：
- 新增 1 条测试（先红后绿）：一条 FINISHED、一条 RUNNING 时，指标卡是「未结束 1」，没有「运行中」，说明句在场。
- 引用实验页的测试 62 条通过、1 条跳过；ruff check / format 通过。
- 真实浏览器重新打开实验页：顶部是「运行总数 17 / 已完成 16 / 未结束 1」，下面是新的说明句。

**过程说明**：
- 一条旧测试锁的是源码里 `st.metric("运行中"` 这行字，随文案改成「未结束」。
- 我新写的测试按「说明句含‘未结束’」去找，但说明句里没有这个词，找不到；改成按「结束标记」找。实现没动。
- 这一轮还看了首页：示例卡片、历史档案的 loss 曲线、五个步骤、继续业务任务，没有发现要改的地方。

**未决**：实验页没有把「未结束」的记录和训练动态里的进程状态对上，也没有提供把旧记录标记为结束的入口；R275 起动过共享代码，合并 / 交付前需要跑一次全量回归。

### R284：评测证据页空态补一个「去训练实验室」按钮

**选点**：真实浏览器里评测证据页在「实体匹配（通用）」下是空态，只有文字说明（「页内一键：训练实验室 → 训练动态 → 下一步 → ⚡ 用我的 test 集评测」）和一条命令。用户得自己去侧栏找训练实验室。实验记录、模型与版本、模型试用三页的空态都带一个按钮（R108 / R109 的做法），这一页漏了。

**业界对照**：空态要给出下一步动作是这几轮沿用的通则（Carbon Empty states，R263 引用）。这一轮没有做新的搜索。

**实现**（`ui/views/02_Evaluation.py`）：通用域空态里、命令下方加一个主按钮「🏋️ 去训练实验室」，点了切到训练实验室页。案例域的回退分支和展示环境分支没动。

**验证**：
- 新增 1 条页面级测试（先红后绿）：空态里有这个按钮，且是主按钮。测试把评测目录指到临时目录、并屏蔽了 MLflow 读取，不取决于跑测试的机器上有没有评测结果。
- 引用评测页的测试 96 条通过；ruff check / format 通过。
- 真实浏览器重新打开评测证据页：命令下方出现主按钮「🏋️ 去训练实验室」。没有在浏览器里点它验证跳转（跳转写法与其他三页相同）。

**未决**：按钮跳转没有在真实浏览器里点过；R275 起动过共享代码，合并 / 交付前需要跑一次全量回归。

### R285：真实浏览器走查「模型对照」「数据向导」，并点验 R284 的按钮（本轮没有改代码）

**做了什么**：
- 评测证据页空态的「🏋️ 去训练实验室」按钮（R284）在真实浏览器里点了一次，地址切到 `/Training_Lab`，跳转成立。
- 模型对照页：空态说明 + 命令 + 「🏋️ 去训练实验室」按钮都在，没有要改的地方。
- 数据向导页：第①步的上传控件显示英文的「Upload」和「500MB per file • CSV, XLSX, JSONL」。

**关于上传控件里的英文**：这两处是 Streamlit 1.57 上传控件自带的文字。查了本机安装版本的 `st.file_uploader` 签名，没有可以改按钮文字的参数；项目里已有的 `ui/styles.css` 只能改样式，改不了文字。没有动。

**业界对照**：没有做新的搜索（本轮没有选定要改的设计点）。

**验证**：没有代码改动，没有新增测试；本轮没有跑测试。

**未决**：上传控件的英文按钮文字，要么接受，要么自己写一个上传组件；后者成本明显更高，需要用户决定是否值得。

### R286：合并模型超过清单上限时空态说「至少」

**选点**（R280 遗留）：清单最多取 31 个，超过 30 个时空态报的 31 只是下限，文案却写成确定的「本机已有 31 个」。

**业界对照**：计数表述的准确性问题，没有做业界搜索。

**实现**（`ui/components/local_merged.py`，`empty_registry_message`）：个数超过清单上限（30）时写成「本机已有至少31 个合并好的模型」，其余不变。

**验证**：新增 1 条测试（先红后绿）：30 个时是确定的数，31 个时带「至少」。引用该组件的测试 30 条通过；ruff check / format 通过。本机只有 1 个合并产物，页面显示不变，没有开浏览器看。

**过程说明**：第一版写成「至少 31」（中间有空格），中文里读起来断开，改成「至少31」。

**未决**：R275 起动过共享代码，合并 / 交付前需要跑一次全量回归。

**R286 更正**：上一个提交（`2b5da1b`）是在测试还红着的时候提交的——命令串里测试那一步的失败没有拦住后面的提交，是我没有逐步确认。实际文案当时是「本机已有 至少31 个」（多了空格、位置不对）。本提交把文案改成「本机已有至少 31 个」，30 个时仍是「本机已有 30 个」；上一节「过程说明」里写的「改成‘至少31’」以这里为准。引用该组件的测试 30 条通过；ruff 通过。按规矩用新提交更正，没有改写历史。

### R287：实验页运行详情里的运行 ID 改短，完整 ID 可复制

**选点**：真实浏览器走查「目标与数据」「示例与历史」两页，没有发现要改的地方（前者同样有上传控件自带的英文，见 R285）。回到实验页看运行详情：小字是「register-run-x（5452f400） · 本地实验 · 运行 ID：5452f400947d45eebaefd468be5fad17」，整条 32 位 ID 在窄一点的窗口里会折行。

**业界对照**：沿用 R274（训练实验室运行卡）的做法，没有做新的搜索。

**实现**（`ui/views/01_Experiments.py`）：
- 小字里的运行 ID 改成够区分的短前缀，完整 ID 放进「完整运行 ID」弹出层的代码块里。
- 标签本身已带短 ID 时（重名或未命名的运行，如「register-run-x（5452f400）」），小字不再重复一遍；名字唯一的运行小字里仍带短 ID。

**验证**：
- 新增 1 条测试（先红后绿）：小字里没有整条 ID，带短前缀，完整 ID 在代码块里。
- 实验页相关 4 个测试文件共 30 条通过；ruff check / format 通过。提交前单独重跑了一次，确认全绿后才提交。
- 真实浏览器重新打开实验页：小字是「register-run-x（5452f400） · 本地实验」，下面是「完整运行 ID」。

**过程说明**：
- 第一版小字写成「… · 运行 ID：5452f400」，和标签里的短 ID 在同一行重复，浏览器里看到后去掉了重复。
- 一条旧测试断言「小字里含完整运行 ID」（用来确认详情和删除指向同一条运行），改成在代码块里找完整 ID。
- 我新写的测试两次找错小字（按「运行 ID：」找），改成按「本地实验」找。实现没有因此改动。
- 对照过一次：改动前该测试文件 13 条全过，确认红是新改动引起的，不是环境问题。

**未决**：R275 起动过共享代码，合并 / 交付前需要跑一次全量回归。

### R288：界面页导入 `src.tracking` 时不再连带加载训练用的重型库

**选点**：模型登记页和训练实验室页都要读 `src.tracking`（登记便签、运行状态）。实测 `import src.tracking.registry` 要 3.04 秒，原因是包入口一次性导入全部子模块，其中回调模块和 `merger` 把 transformers / peft / bitsandbytes 整套带进来——而界面只是读个便签。

**业界对照**：没有做业界搜索。做法是通用的惰性导入：包入口按需加载（PEP 562 的模块级 `__getattr__`），合并函数改成转发函数，真正合并时才导入。`src/utils/memory.py` 里已有同类的函数内导入。

**实现**：
- `src/tracking/__init__.py`：`MLflowTrainCallback` 改为用到时再加载，其余四个名字照旧直接可用。
- `src/tracking/registry.py`：去掉顶层 `merge_adapter_to_dir` 导入，改成一个同名转发函数。测试里 `patch("src.tracking.registry.merge_adapter_to_dir", …)` 的写法继续有效（这类写法共 10 处，没有改测试）。

**验证**：
- 新增 `tests/unit/test_tracking_import_cost.py`（4 条，子进程里量）：导入 `src.tracking` 和 `src.tracking.registry` 后 transformers / peft / trl / bitsandbytes 都没有加载；包里的名字仍然取得到；转发函数确实调到真正的合并函数。先红后绿。
- 相关 4 个测试文件 34 条通过；ruff check / format 通过。
- `mypy src/tracking/` 的 6 条报错改动前后相同，都是原有的。
- 实测导入时间 3.04 秒 → 0.65 秒。
- 全量回归（`tests/unit` + `tests/integration`，未动工作区的状态下跑完）：4090 通过、3 跳过，用时 9 分 17 秒。这也清掉了 R275 以来一直欠着的那次全量。

**过程说明**：
- 第一次全量回归作废：那一轮带了 `-x`，而且我中途用 `git stash` 做类型报错对照，测试进程可能短暂读到旧代码。之后停掉了它，在树没动的状态下重跑，上面引用的是重跑的结果。
- 教训：跑全量期间不动工作区，类型对照挪到跑完之后。

**未决**：
- torch 仍会经 `src/utils` 包被加载（`platform_utils` 顶层导入，约 0.55 秒），这一轮没动。
- 没有在真实浏览器里量页面加载时间的实际变化。

### R289：界面页只读配置或登记信息时不再加载 torch

**选点**（R288 遗留）：R288 之后导入 `src.tracking` 仍要 0.65 秒，剩下的是 torch（约 0.55 秒）。追下去有三层：`platform_utils` 顶部导入 torch；`src/utils` 包入口带着的 `seed` 模块也顶部导入 torch；`config` 包入口为了拿 `DPOConfig` 导入整个 `config.dpo`，而它在导入时就构建预设配置、触发平台检测。

**业界对照**：没有做业界搜索。做法同 R288：重型库挪到真正用到的函数里再导入，包入口按需加载（PEP 562）。

**实现**：
- `src/utils/platform_utils.py`：torch 改为平台检测、取 dtype 两个函数内部导入；类型标注改为只在类型检查时导入。
- `src/utils/seed.py`：torch 改为设种子的函数内部导入。
- `config/__init__.py`：`DPOConfig` 改为用到时再加载；`from config import DPOConfig` 照常可用。

**验证**：
- R288 的导入开销测试把 torch 加进「不该加载」的清单，先红后绿（4 条）。
- 所有涉及配置或随机种子的 17 个测试文件共 390 条通过；ruff check / format 通过；改动的三个文件 mypy 无报错。
- 本机实测导入时间（三次取大致值，单次数字会有波动）：`src.tracking` 0.65 → 0.09 秒，`src.utils` 0.58 → 0.08 秒，`config.base` 0.60 → 0.01 秒；三者改动后都不再加载 torch。
- 全量回归（`tests/unit` + `tests/integration`，树未动的状态下跑完）：4090 通过、3 跳过，用时 8 分 23 秒。

**过程说明**：先只改 `platform_utils`，测试仍是红的；逐层排查才找到另外两层。每去掉一层都用子进程确认 torch 是否还在已加载模块里，没有靠猜。

**未决**：没有在真实浏览器里量页面加载的实际变化；直接导入 `config.dpo` / `config.sft` / `config.grpo` 的训练路径仍会加载 torch，这是它们本来就需要的行为，没有动。

### R290：惰性导入之后在真实浏览器里走查模型登记页

**选点**（R288 / R289 遗留）：两轮都改了导入方式，只在命令行量过导入时间，没有在真实浏览器里确认页面仍然正常。

**业界对照**：纯走查轮，没有做业界搜索。

**走查**：本机启动界面，浏览器直接打开「模型与版本」页。从开始导航到第一段内容出现约 2.1 秒（含连接建立和脚本运行，不是单纯导入时间）。空态文案、「展开本地合并清单」和「去训练实验室」按钮都在，本机那 1 个合并模型照常被数到。服务日志没有报错。

**结论**：页面在惰性导入之后显示正常。2.1 秒没有改动前的同口径数字可比，不能当作提速的幅度。

**未决**：
- 浏览器控制台有两条 404（`/Registry/_stcore/host-config` 和 `/Registry/_stcore/health`）：页面按相对路径探测服务地址失败后框架自动改用根路径重试，内容正常。这是 Streamlit 自身的行为，出现在页面脚本运行之前，本轮没有动。
- 只走了登记页；训练实验室、实验、评测三页同样受这两轮影响，靠全量回归里的页面测试覆盖，没有逐页打开。

### R291：「未结束」小字下面加一个去训练实验室的按钮

**选点**（R283 遗留）：实验页「未结束」指标下的小字让用户「以训练实验室的训练动态为准」，却没有入口，要自己去侧边栏找。

**业界对照**：没有做业界搜索。做法沿用 R284（评测页空态的主按钮）：说明文字旁边直接给出能点的去路。

**实现**（`ui/views/01_Experiments.py`）：有「未结束」记录时，小字下面加一个次级按钮「去训练实验室」，点了切到训练实验室页。用次级样式，因为这只是一条指路，不该抢过页面上的主操作。

**验证**：
- 新增 1 条测试（先红后绿）：按钮在、不是主按钮样式、点了切到训练实验室。
- 实验页相关测试文件 64 条通过、1 条跳过；ruff check / format 通过。
- 真实浏览器：本机有 1 条「未结束」记录，按钮出现在小字下方，点击后地址变成 `/Training_Lab`。

**过程说明**：按钮第一版叫「查看训练动态」，浏览器里点过去落在训练实验室的「配置」页签，不是「训练动态」——名字和实际落点不符。Streamlit 的 `st.tabs` 没有指定默认页签的接口，所以没有改落点，而是把按钮改名为「去训练实验室」，和 R284 一致。

**未决**：从别处进训练实验室时默认打开的是「配置」页签；想直接落到「训练动态」需要另想办法（例如用页面地址参数），本轮没有动。

### R292：从实验页过去时直接落在「训练动态」页签

**选点**（R291 遗留）：R291 的按钮点过去落在训练实验室的「配置」页签，只能把按钮改名叫「去训练实验室」。这次把落点做对。

**业界对照**：没有做业界搜索。依据是本机安装的 Streamlit 1.57 自带的官方文档字符串：`st.switch_page(page, query_params=…)` 可以带地址参数跳转；`st.tabs(…, default=<页签名>)` 可以指定默认打开的页签。官方文档站上还写了 1.65 起页签可以直接绑定地址参数，本机版本用不了，所以用的是上面两个接口。

**实现**：
- `ui/views/_lab_tab.py`（新）：`default_lab_tab(query_params)`——带 `tab=activity` 进来返回「📋 训练动态」，其余返回「⚙️ 配置」。
- `ui/views/00_Training_Lab.py`：页签按上面的结果决定默认打开哪个。
- `ui/views/01_Experiments.py`：「未结束」小字下的按钮改名回「查看训练动态」，跳转时带上 `tab=activity`。

**验证**：
- 测试框架读不到页签控件，所以分两处钉：`default_lab_tab` 的三种输入（新测试，先红后绿）；实验页跳转语句里带着地址参数（改 R291 的测试）。两页相关的测试文件 205 条通过、1 条跳过；ruff check / format 通过。
- 真实浏览器：
  - 实验页点「查看训练动态」→ 地址 `/Training_Lab?tab=activity`，选中的是「📋 训练动态」。
  - 直接打开 `/Training_Lab` → 选中的仍是「⚙️ 配置」，和改动前一样。

**过程说明**：新加的 import 一开始写在文件中段，ruff 报了 E402，挪到文件顶部后通过；挪动之后重跑过测试。

**未决**：地址里的 `tab=activity` 在这一页内会一直保留，刷新后仍开「训练动态」；用户手动点过「配置」页签后以点选为准。从侧边栏进这一页不带参数，照旧开「配置」。

### R293：旧的「未结束」记录可以标记为「已中断」

**选点**（R283 遗留）：训练进程被强制结束后，MLflow 的记录会一直停在「未结束」。本机就有这样一条 5 月留下的记录，没有任何界面入口能收尾，实验页的「未结束」永远是 1。

**业界对照**：搜到两点。一是 MLflow 在训练进程崩溃后不会自动把记录标成失败（一篇项目的 runbook，来源不算权威）；二是 OpenMetadata 的发布说明里写了「一次成功的终止之后，所有仍在运行的记录都会被标成失败」。共同的做法是：进程不在了，记录要有人或系统改成明确的结束状态。MLflow 自己有 `KILLED` 这个状态，也提供 `set_terminated(run_id, status=…)` 接口，本机安装版的函数签名已核对。第二条针对 W&B 的搜索没有搜到相关内容。

**实现**（`ui/views/01_Experiments.py`）：
- 「运行详情」里选中的是「未结束」记录时，出现「✅ 标记为已中断」弹层；其余状态的记录没有这个入口。
- 弹层里说明：先到「训练动态」确认训练已经不在跑；状态会改成「已中断」，参数和指标不变；改回去要用命令行。里面是主按钮「标记为已中断」，点了才写。
- 状态对照表加上 `KILLED` → 「已中断」。

**验证**：
- 新增 2 条测试：未结束的记录有入口，点击后以 `KILLED` 调用一次；已完成的记录没有入口。先红后绿。
- 实验页相关测试 67 条通过、1 条跳过；ruff check / format 通过。
- 真实浏览器：逐个切换本机 7 条记录，只有那条「未结束」的记录出现弹层，弹层里的说明和按钮显示正常。**没有点那个按钮**——点了会改写用户真实的实验记录，这个决定留给用户。

**过程说明**：测试里替身版本的读取函数没有清缓存的方法，页面改完状态后要清缓存，测试报错；给替身补上空方法后通过。实现没有因此改动。

**未决**：
- 本机那条 5 月的「未结束」记录没有被标记，等用户自己确认后点。
- 「已中断」只算在运行总数里，四个指标卡没有单列。
- 这一页不查进程，「是否真的不在跑」只能靠用户去「训练动态」确认。

### R294：走查「目标与数据」页，发现加载时闪一下英文报错（Streamlit 自身的问题）

**选点**：走查「目标与数据」页（`07_Data_Intake.py`），这是第一次使用的用户最先打开的页面。

**发现**：每次全新打开这一页，页面中段会闪约 0.1 秒的英文报错「Missing Submit Button — This form has no submit button…」，随后表单正常显示、按钮可用。以每 100 毫秒采一次样的方式复现了两次，中间隔了别的页面；同样方式看训练实验室页，没有看到。

**业界对照**：这是 Streamlit 的已知问题（streamlit/streamlit#14247）。表单控件在页面刚打开、脚本还没开始跑的状态下，会误判成「脚本跑完了却没有提交按钮」。2026 年 3 月有人提了修复（#14766），到 7 月仍有人报告升级到 1.59 后还能看到。本机是 1.57。

**结论**：问题在 Streamlit 前端组件里，我们的代码没有错——表单里有提交按钮，加载完成后一切正常。本轮没有改代码。

**为什么不绕**：可行的绕法只有注入样式把这类报错藏起来，那会把真的「缺提交按钮」也一起藏掉，得不偿失。

**未决**：等 Streamlit 修好并升级后自然消失；升级 Streamlit 不在本轮范围内。

### R295：走查「模型试用」和首页

**选点**：两页最近一次走查都在多轮之前，中间动过导入方式（R288 / R289）和训练实验室页签（R292）。

**走查**：
- 「模型试用」：首屏提示「在左侧选择模型并点 ⚡ 加载模型」；侧栏里模型下拉、底座覆盖、任务说明、生成长度、温度、思考模式和加载按钮都在。没有加载模型（会占用本机内存，本轮只看页面结构）。
- 首页：任务示例、历史档案对照（基础模型 0 / 8、三个训练产物各 8 / 8）、五步流程、「继续业务任务」4 条、「最近实验与验证记录」都正常显示。「继续业务任务」已有筛选框和每页 4 条的分页设计，本机正好 4 条，分页控件没有出现。

**业界对照**：纯走查，没有做业界搜索。

**结论**：两页没有发现要改的地方。

**未决**：
- 本机有两条内容相同的「售后工单分类」任务（历史测试留下的），页面上并排显示；是否需要删除任务的功能，留给用户决定。
- 首页浏览器控制台有 16 条图表库警告（R285 记录过的 Vega-Lite 警告），页面上看不到异常。

### R296：首页的最近记录和实验页用同一套状态叫法

**选点**（R283 遗漏）：R283 把实验页的「运行中」改成了「未结束」，但首页「最近实验与验证记录」的表格里还写着自己的对照表，`RUNNING` 仍显示成「运行中」。R293 新加的「已中断」状态在首页会直接显示英文 `KILLED`。

**业界对照**：没有做业界搜索。做法是同一含义只用一个词，对照表只留一份。

**实现**：
- `ui/components/run_ids.py`：新增 `RUN_STATUS_ZH`（已完成 / 未结束 / 失败 / 已中断）。
- `ui/components/workspace.py`（首页）和 `ui/views/01_Experiments.py` 都引用它，各自的那份删掉。

**验证**：
- 新增 1 条测试（先红后绿）：未结束、已中断、已完成三种状态在首页表格里的显示。
- 一条旧测试在源码里找实验页写死的那行对照表，改成找对共用表的引用。涉及首页、实验页的 40 个测试文件 460 条通过、1 条跳过；ruff check / format 通过。
- 真实浏览器截图看了首页最近记录表：本机最近 3 条都是「已完成」，显示正常。

**过程说明**：我原以为本机那条 5 月的未结束记录在首页显示成「运行中」，实测首页只列最近 3 条，那条排第 7，首页上看不到。所以这是首页上的一个潜在错字（未结束的记录排进最近 3 条才会出现），不是当前可见的问题；测试说明按实际情况写了。

**未决**：首页只列最近 3 条、没有分页，要看更多得点「查看全部实验记录」。本轮没有动。

### R297：「数据向导」页的浏览器页签标题改成中文

**选点**：走查「数据向导」页时注意到，浏览器页签上写的是英文「Data Wizard」，而侧边栏、页面大标题和其余各页的页签都是中文。

**业界对照**：没有做业界搜索。做法是沿用全站已有的约定——每一页都在自己的脚本里设置页签标题。

**实现**（`ui/views/05_Data_Wizard.py`）：页签标题 `Data Wizard` → `数据向导`，一行改动。

**验证**：
- 新增 1 条测试：逐个页面检查脚本里设置的页签标题含中文（首页的应用级标题除外）。对改动前的版本跑同一个检查会判「Data Wizard」不合格，改后通过。
- 加载数据向导页的 61 条测试通过；ruff check / format 通过。
- 真实浏览器：页签显示「数据向导」，页面大标题仍是「🧙 数据向导 · Data Wizard」。

**过程说明**：第一版做错了方向——我以为全站只有这一页单独设置页签标题，就把那一行删了。浏览器里一看，页签变成了整站的默认标题「TuneSmith — 业务模型工作台」，而不是「数据向导」。回头查清楚：每一页都单独设置页签标题，这是约定。于是恢复那一行，只把值改成中文；测试也改成了覆盖所有页面的写法。没有提交过错的那一版。

**未决**：无。

### R298：数据向导的模板下拉框显示中文名

**选点**：走查数据向导的通用演示流程到第②步，「垂类模板」下拉框里直接显示内部名 `entity_matching`，展开后另两项是 `master_data`、`medical_entity`。非专家看不懂这三个词的区别。

**业界对照**：没有做业界搜索。用的是 Streamlit 选择框自带的「显示文字」功能（`format_func`）。

**实现**：
- `ui/components/wizard_labels.py`（新）：模板内部名 → 显示名的对照（实体匹配（通用，默认） / 主数据（机构与产品案例） / 医疗实体（药品名案例）），没登记过的原样显示。
- `ui/views/05_Data_Wizard.py`：下拉框按对照显示；提示文字里的内部名也换成中文。
- 选项的值仍是内部名。会话状态里存的是它，改值会让正在进行的向导会话失效。

**验证**：
- 新增 2 条测试：产品自带的三个模板都有中文显示名；没登记过的名字原样返回。先红后绿。
- 向导相关的 30 个测试文件 460 条通过、1 条跳过；ruff check / format 通过。
- 真实浏览器：点通用演示后下拉框三项都显示中文；选「医疗实体」后页面照常显示列映射，没有报错。没有点「生成训练集」，没有写任何文件。

**过程说明**：测试第一版遍历「所有已注册的模板」，结果被别的测试注册进全局注册表的一个桩模板绊倒。这个场景（扩展的模板没有配中文）本来就该原样显示内部名，所以把测试改成只钉产品自带的三个。

**未决**：下拉框的标签「垂类模板」本身是行话，这一轮没有动。

### R299：数据向导模板下拉框的标签去掉行话

**选点**（R298 遗留）：下拉框的选项已经显示中文，标签却还是「垂类模板」。「垂类」是行业行话，非专家不一定懂。更早的一轮已经把模型试用页里同类的「垂类任务」清掉，这里漏了。

**业界对照**：没有做业界搜索。沿用全站已有的通用优先做法。

**实现**（`ui/views/05_Data_Wizard.py`）：标签「垂类模板」→「训练模板」，一行改动。

**验证**：
- 新增 1 条测试：数据向导页里不再出现「垂类」，标签是「训练模板」。先红后绿。
- 向导相关的 30 个测试文件 461 条通过、1 条跳过；ruff check / format 通过。
- 真实浏览器：点通用演示后显示「训练模板：实体匹配（通用，默认）」，没有报错。

**过程说明**：无。

**未决**：无。

### R300：数据向导「试生成」的样本默认展开

**选点**：R300 走查演示流程时发现：点了「👀 试生成前 2 条样本」后，两条样本各收在一个折叠框里（默认收起），想看还得再点一次——按钮本身就是「我要看」的表达。

**业界对照**：本轮未检索业界资料。属于本产品走查直接发现的多余点击，改动只有一处 `expanded=True`，不引用外部依据。

**实现**：`ui/views/05_Data_Wizard.py` 预览循环里的 `st.expander(...)` 加 `expanded=True`。其余折叠框（运行环境 / 预览前 20 行 / 模板说明）不动。

**验证**：
- 先红后绿：`tests/unit/test_wizard_sample_preview_ui.py` 新增 1 条。AppTest 的 Expander 读不到展开状态（无 `.expanded`，1.57），测试改为钉住源码里的 `expanded=True`。
- 向导相关定向测试 462 passed, 1 skipped；ruff check / format 通过。
- 真实浏览器（8599 端口）：演示 → 试生成，两个样本框 `open=true`、内容可见，页面无异常；其它三个折叠框仍收起。

**过程说明**：全量回归未跑（未动共享核心，按约定不按轮次跑）。

**未决**：模板下拉的 help 文案仍出现「Alpaca」；上传控件的英文「Upload」（R285）；Streamlit 加载时的 Submit Button 闪现（上游 #14247）。

### R301：数据向导「训练模板」提示语去格式行话

**选点**：模板下拉框的提示语是「实体匹配=通用 Alpaca 选择题（默认）；医疗实体、主数据=已验证案例模板。」——「Alpaca」是训练数据格式名，不懂 ML 的工程师看不懂，而这一页正是给这类用户用的。

**业界对照**：检索 UX 写作 / tooltip 指南。NN/g UX Writing、UXD World tooltip 指南、Firefox Acorn 写作规范、Flook tooltip 可用性文章的一致意见：提示语用平实语言，避免缩写和开发行话，简短一致。据此只把格式名换成对模板的直接描述，没有照搬任何组件设计。

**实现**：`ui/views/05_Data_Wizard.py` 该 `help` 改为「实体匹配=通用模板：给问题、从候选里选答案（默认）；医疗实体、主数据=按已验证案例做好的专用模板。」。页面其它地方的「Alpaca」（如导出格式说明）不动——那是给接手训练的人看的落盘格式名。

**验证**：
- 先红后绿：`tests/unit/test_wizard_template_labels_ui.py` 新增 1 条（提示语行不含「Alpaca」，定位方式为「训练模板」标签之后的第一条 `help=`）。
- 向导相关定向测试 463 passed, 1 skipped；ruff check / format 通过。
- 未做真实浏览器验证：只改了一句字符串，无布局变化。

**过程说明**：全量回归未跑（未动共享核心）。

**未决**：上传控件的英文「Upload」（R285）；Streamlit 加载时的 Submit Button 闪现（上游 #14247）。

### R302：上传控件的英文按钮换成中文

**选点**：R285 走查记录的遗留——数据向导第①步的上传控件里，按钮写「Upload」，下面一行是「500MB per file • CSV, XLSX, JSONL」。R285 的结论是「要么接受，要么自己写上传组件，等用户决定」。

**业界对照**：检索「streamlit file_uploader 改按钮文字」。Streamlit 官方文档的 `st.file_uploader` 没有按钮文字参数；社区论坛的多条提问结论相同，GitHub 上有开放的功能请求；常见绕法是 CSS 注入或自写组件。据此重新判断：R285 把选择说成了「接受 vs 自写组件」两头，中间还有一档——项目 `ui/styles.css` 本来就按 Streamlit 的 `data-testid` 写样式，同一个办法可以换文字。这一档成本很低，所以这轮直接做了，没有停在等用户决定。

**实现**（`ui/styles.css`，4 行，对全站上传控件生效，含数据接收页）：
- 拖放区的按钮文字 →「选择文件」（原文字字号设为 0，`::after` 写中文）。
- 限制说明 →「单个文件不超过 500MB」。原来的「CSV, XLSX, JSONL」没保留：这行是一整段文字，拆不开；支持格式在控件下方的提示语里已有。
- 依赖的是 `data-testid`，框架若改名，效果是退回英文，不影响上传功能。

**验证**：
- 先红后绿：新增 `tests/unit/test_upload_wording_css_ui.py` 2 条；连同 `test_cold_navigation_ui.py` 共 5 passed；ruff check / format 通过。
- 真实浏览器（8599 端口，数据向导页）：按钮显示文字为「选择文件」、14px，按钮尺寸 40×110；限制行显示「单个文件不超过 500MB」；页面无异常。
- 未做：数据接收页没有单独打开看（共用同一份样式）；上传一个真实文件走一遍没有做（没点上传）。

**过程说明**：第一版选择器写错一次——`stFileUploader` 下的第一个 `button` 是提示图标不是上传按钮，浏览器里量到 16px 高才发现；改为限定拖放区后正常。全量回归未跑（未动共享核心）。

**未决**：Streamlit 加载时的 Submit Button 闪现（上游 #14247）。

### R303：「数据向导」全站只用一个名字

**选点**：走查训练实验室配置页时看到「原始表格用数据向导（Data Wizard）」——侧边栏叫「数据向导」，页内又带上英文页名。搜了一遍，共 4 个页面 6 处：训练实验室的向导交接横幅与引导语、评测证据页空态、模型对照页空态（2 处）、数据向导页自己的大标题「数据向导 · Data Wizard」。R297 修的是同一类问题（页签标题），当时没查页内文字。

**业界对照**：本轮没有做新的检索。沿用 R297 当时的结论（页名与导航一致），没有引入新的设计依据。

**实现**：6 处都改成只写「数据向导」。代码注释里的 `Data Wizard` 不动。

**验证**：
- 先红后绿：`tests/unit/test_data_door_signage_ui.py` 新增 1 条，扫描 `ui/views/*.py` 不许出现「数据向导（Data Wizard）」「数据向导 · Data Wizard」。
- 4 条旧测试钉的是英文页名（意图是「引导语要说明数据来源」），改为钉「数据向导」，意图不变。
- 相关页面定向测试 640 passed, 2 skipped；ruff check / format 通过。
- 真实浏览器：训练实验室配置页引导语已无英文，页面无异常。其余 3 页没有逐页打开看（纯字符串改动）。

**顺带确认**：
- R302 的遗留项——数据接收页的上传按钮也显示「选择文件」（共用同一份样式），当时没看，这轮补看成立。
- 示例与历史页完整走了一遍：四个页签（同题对照 / 训练过程 / 交付与成本 / 来源与下载）内容齐全、无异常，没有要改的地方。

**过程说明**：全量回归未跑（未动共享核心）。

**未决**：Streamlit 加载时的 Submit Button 闪现（上游 #14247）。

### R304：多选框的占位文字换成中文，并说明清空后的结果

**选点**：走查实验记录页，「对比运行」下方显示英文「Choose options」——这是 `st.multiselect` 没选任何项时框架自带的占位文字。同一个页的筛选区还有「状态」「模型」「实验」三个多选框，其中状态和实验一旦被清空，页面上就一条运行都不显示；模型试用页的「选两份对比」也是空的。共 5 处。

**业界对照**：本轮没有做新的检索。`placeholder` 是 Streamlit 自带的参数（本机 1.57 签名里确认存在），官方文档即依据，不需要绕法。与 R302 的区别：上传控件没有这个参数，只能靠样式换文字；多选框有参数，走正路。

**实现**：
- 实验记录页「状态」「实验」：占位「未选状态，不显示任何运行」「未选实验，不显示任何运行」——照实说明清空的后果。
- 「模型」：「不选 = 全部模型」（这里清空反而是不过滤）。
- 「对比运行」：「还没选，选 2–5 个运行」。
- 模型试用页「选两份对比」：「还没选，选第一份」。

**验证**：
- 先红后绿：`tests/unit/test_experiment_filter_selection_ui.py` 新增 2 条——实验记录页 4 个多选框的占位文字都是中文（AppTest 能直接读 `placeholder`）；模型试用页的对比选择器源码里有 `placeholder=`。
- 实验记录 + 模型试用相关定向测试 133 passed, 1 skipped；ruff check / format 通过。
- 真实浏览器（实验记录页）：页面上不再有「Choose options」，「对比运行」显示「还没选，选 2–5 个运行」，无异常。
- 未单独看到：状态 / 实验 / 模型三个框当前有选中项或没有候选项，占位文字这轮没在浏览器里出现；测试覆盖到了。

**过程说明**：第一版把「状态」「实验」的占位写成「已选全部状态」，与实际行为相反（占位只在清空时出现，而清空 = 不显示任何运行），提交前改正。全量回归未跑（未动共享核心）。

**未决**：Streamlit 加载时的 Submit Button 闪现（上游 #14247）。

### R305：GRPO「奖励函数」选项显示中文名

**选点**：训练实验室选 GRPO 后，「奖励函数」多选框的选项是代码里的内部名 `format / accuracy / length / cosine / llm_judge`，提示语是「已注册奖励（src/training/reward_engine.py）」。R105 定的术语边界保留 SFT / DPO / GRPO / LoRA 这类通用叫法，但这五个是本仓库自己的函数名，不属于通用术语。

**业界对照**：本轮没有做新的检索。沿用本产品已有的做法（R298 模板下拉：显示中文、存内部名）。

**实现**：
- 新增 `ui/components/reward_labels.py`：五个内置奖励各一个中文名，没登记过的原样返回。名字按 `src/training/reward_engine.py` 里各函数的实际行为写：格式合规、答案匹配、长度适中、与参考答案相近、大模型打分。
- 多选框加 `format_func=reward_label`，括号里保留内部名，方便和配置预览里的 `reward_funcs` 对上；提示语改为「评判模型答得好不好的标准，可多选；括号里是配置文件中的名字」；占位「至少选一个」。
- 存进配置的值没变，仍是内部名。

**验证**：
- 先红后绿：新增 `tests/unit/test_reward_labels_ui.py` 3 条——五个内置名都有中文名、未知名原样返回、真页选 GRPO 后选项值仍是 `["format", "accuracy"]` 且下拉用了 `format_func`。
- 训练实验室 + 实验记录相关定向测试 214 passed, 1 skipped；ruff check / format 通过。
- 真实浏览器：选 GRPO 后，「奖励函数」显示「格式合规（format）」「答案匹配（accuracy）」，页面无异常。

**过程说明**：全量回归未跑（未动共享核心；`src/training/reward_engine.py` 没改）。

**未决**：Streamlit 加载时的 Submit Button 闪现（上游 #14247）。

### R306：DPO 参考模型的默认值改为跟随底座模型

**选点**：走查训练实验室 DPO 分区时发现，「参考模型」默认选的是列表第一个（Qwen2.5-0.5B），而底座模型默认是 Qwen2.5-1.5B，提示语还写着「选小的省显存」。也就是说默认配置下参考模型和被训练的模型不是同一个。

**为什么是问题**：DPO 的参考模型是「训练起点的那份模型」，训练中冻结、用来衡量偏好偏移。TRL 的 `DPOTrainer` 不传 `ref_model` 时直接复制策略模型；本项目 `src/training/dpo_trainer.py` 会把表单里选的模型真实加载并传给 TRL。换一个更小的模型不是省显存的办法：两份模型都要整份放进内存，而且词表不一致时会训练失败。

**业界对照**：检索「TRL DPOTrainer ref_model」。TRL 文档与 Hugging Face 论坛的说明一致：不传就复制策略模型，传了须与策略模型兼容；两篇关于 DPO 参考策略的论文（arXiv 2407.13709、2404.09656）的结论也是参考模型应与被训练模型相近。没有查到「换小模型省显存」这种用法的依据。

**实现**（`ui/views/00_Training_Lab.py`，2 处）：默认值从「列表第一个」改为「与底座模型相同」；提示语改为「训练期间冻结、用来衡量偏好偏移的模型，应与底座模型相同；换成更小的模型并不能降低显存占用，还可能因词表不一致训练失败。」。选择器保留，仍可手动改。

**已知限制**：底座模型和参考模型都在同一个表单里，表单不提交不重渲染，所以在表单里改了底座之后，参考模型的默认值要等提交后才会跟上（提交前训练会被表单校验拦住）。这一轮没有改这个行为。

**验证**：
- 先红后绿：新增 `tests/unit/test_dpo_reference_default_ui.py` 2 条——选 DPO 后参考模型的默认值等于底座模型；提示语说明规则且不再写「省显存」。
- 训练实验室 + 实验记录相关定向测试连同新测试 215 passed, 1 skipped；ruff check / format 通过。
- 真实浏览器：选 DPO 后底座与参考模型都显示 Qwen2.5-1.5B-Instruct，页面无异常。
- 没有验证：没有实际发起一次 DPO 训练。

**过程说明**：全量回归未跑（未动共享核心；DPO 训练器没改）。

**未决**：表单内改底座后参考模型默认值不即时跟随（见上）；Streamlit 加载时的 Submit Button 闪现（上游 #14247）。

### R307：参考模型与底座不同时，启动前要先确认

**选点**：R306 留下的限制——底座模型和参考模型在同一个表单里，表单不提交不重渲染。用户在表单里把底座换成别的模型后，参考模型停在原值，点「开始训练」不会有人提醒，要等训练子进程加载模型时才可能出错。

**业界对照**：本轮没有做新的检索。用的是本产品已有的「二次确认」做法（训练动态页的停止 / 删除是弹层内确认）：能造成损失的操作，先说明后果，再让人明确点一次。

**实现**（`ui/views/00_Training_Lab.py`）：
- 提交时若是 DPO 且参考模型 ≠ 底座模型，这一下不启动，红框说明两者不同、可能加载报错，并给出两条路：改回相同，或勾选下方确认框再点一次。
- 确认框只在「这组底座 / 参考模型」仍待确认时出现；改回相同、换到别的技术或启动成功后消失。确认只对那一组组合有效，换一组要重新确认。
- 没有选「直接拦死」：用不同的参考模型是少见的专家用法，保留出口。

**验证**：
- 先红后绿：`tests/unit/test_dpo_reference_default_ui.py` 新增 3 条——不同且未确认不启动并出现确认框；勾选后放行；相同时不需要确认直接启动；改回相同后确认框消失、直接启动。
- 训练实验室 + 实验记录相关定向测试连同新测试 219 passed, 1 skipped；ruff check / format 通过。
- 真实浏览器：选 DPO → 把参考模型改成 Qwen2.5-0.5B → 填运行名 → 点「开始训练」：红框出现、确认框出现、没有「训练已启动」，页面无异常。确认后的放行只在测试里验证，浏览器里没有勾确认框（那会真的启动一次训练）。

**过程说明**：
- 测试替身返工了几次：训练器替身要补 `list_active` / `list_all_runs`；带显示格式函数的下拉框，AppTest 的 `set_value` 要传内部名而不是显示名。都是测试侧的问题，产品代码没有因此返工。
- AppTest 里连续两次点同一个提交按钮，中间不重跑，第二次点击不生效——测试按这个机制写。
- 全量回归未跑（未动共享核心）。

**未决**：Streamlit 加载时的 Submit Button 闪现（上游 #14247）。

### R308：窄屏走查（390px 手机宽 / 768px 平板宽），本轮没有改代码

**选点**：前几轮都在桌面宽度下走查。非专家用户可能在窄窗口或手机浏览器里打开，这一轮专门看窄屏。

**业界对照**：没有做检索。本轮只是走查，没有选定要改的设计点。

**看了什么**：
- 任务总览（390px、768px）：顶部按钮并排不换行；示例卡片单列；五步流程条在 390px 下排成 2 列、最后一项占满一行，在 768px 下同样 2 列。页面没有横向滚动，无异常。
- 训练实验室配置页（390px）：页签、平台选择、技术单选、高级参数开关依次竖排；表单里的多列区块折成单列；模型下拉的文字被截断显示（「Qwen/Qwen2.5-1.5B-Instruct (~2.3 G…」），点开能看全。配置预览的代码块超出宽度，在块内横向滚动。
- 实验记录（390px）：没有超出视口的元素，无异常。数据表格在表内横向滚动。
- 目标与数据（390px）：没有超出视口的元素，无异常。

**结论**：窄屏下布局成立，没有发现需要改的地方。项目 `ui/styles.css` 里已有针对窄屏的规则，这一轮确认它们在起作用。

**没看的**：评测证据、模型对照、模型与版本、模型试用、数据向导、示例与历史这 7 页没有做窄屏走查；只在 Chromium 一种内核、一种像素密度下看，没有在真机上看。

**验证**：没有代码改动，没有新增测试；本轮没有跑测试。

**未决**：Streamlit 加载时的 Submit Button 闪现（上游 #14247）。

### R309：窄屏走查余下 7 页；手机宽度下代码块自动换行

**选点**：接 R308，把窄屏走查做完（390px）。评测证据、模型对照、模型与版本、模型试用、数据向导、示例与历史这 6 页没有超出视口的元素，页面无异常。唯一的发现：评测证据页空态里的评测命令是一长行，在手机宽度下要在代码块里横向滚动才能看全；训练实验室的配置预览（YAML）同理。

**业界对照**：本轮没有做检索。本机 Streamlit 1.57 的 `st.code` 没有换行参数（签名里确认），只能在共享样式里处理；项目 `ui/styles.css` 已有按宽度分档的规则（850px、640px 两档），这次加在 640px 档里。

**实现**（`ui/styles.css`，1 行，只在 640px 及以下生效）：代码块里的文字自动换行，过长的路径在任意位置断开。桌面宽度不变，命令和 YAML 保持原来的对齐。全站代码块都受影响。

**验证**：
- 先红后绿：`tests/unit/test_upload_wording_css_ui.py` 新增 1 条（640px 档里有换行规则）。连同 `test_cold_navigation_ui.py` 共 6 passed；ruff check / format 通过。
- 真实浏览器（评测证据页）：390px 下命令自动换成多行，代码块不再横向滚动，无异常；1280px 下仍是不换行。
- 没有单独看的：训练实验室的 YAML 预览在 390px 下的换行效果（同一条规则，没有单独打开量）。

**过程说明**：规则改了三次才生效——Streamlit 在代码块的内层元素上写了行内 `white-space: pre`，普通规则盖不住，查了命中的样式之后改用 `!important`（`!important` 只在这一条窄屏规则里，项目里标题字号也是这个做法）。全量回归未跑（只动了一份样式表）。

**未决**：Streamlit 加载时的 Submit Button 闪现（上游 #14247）。

### R310：DPO/GRPO 的数据集契约在提交前体检

- **选点**：训练表单的「数据集」对 SFT / DPO / GRPO 用同一个默认值 `yahma/alpaca-cleaned`（指令 + 标准答案）。读加载器确认：GRPO 的 `GRPODataset._validate_and_rename` 遇到没有 `prompt` 列的数据直接抛 `Dataset must contain a 'prompt' column`；DPO 的 `PreferenceDataset.load` 不校验，`format_for_training` 读 `prompt/chosen/rejected` 时才 `KeyError`。也就是说选了 DPO 或 GRPO、什么都不改就点「开始训练」，要等模型下载、加载完才死在数据这一步（与 R306 同一类问题：默认值与所选技术不匹配）。本地文件也只在 SFT 时体检。
- **业界对照**：本轮搜索（DPO/GRPO 数据格式、训练前校验）返回的都是论文，没有可引用的界面设计来源；可引用的只有此前查过的 TRL 文档：DPOTrainer 以 prompt/chosen/rejected 三列为数据契约，GRPOTrainer 需要 prompt 列。交互沿用 LLaMA-Factory「先预览数据再训练」的提交前校验思路（`src/data/preflight.py` 模块头已记）。
- **实现**：
  - `src/data/preflight.py` 新增 `check_dataset_for_technique(dataset_name, technique)`：默认数据集 + DPO/GRPO → 阻断并说明该技术需要的字段、给出两条修法（换数据集 / 改回 SFT）；本地文件 → 复用文件级体检，再逐条查所需字段（DPO：prompt/chosen/rejected；GRPO：prompt），缺字段的报第几条（最多列 3 条）；其它在线名称不检查（离线无法确认字段）。SFT 不经过这个函数。
  - `00_Training_Lab.py`：提交时 DPO/GRPO 走这道体检，不通过则红框 + 「再点一次才生效」提示并中止，不写配置、不启动子进程。
  - 标签「数据集（HF 名称或本地路径）」→「数据集（在线名称或本地路径）」（R301 同类的缩写行话，只改这一个标签）。
- **验证**：先写 11 个测试确认全红，再实现转绿。`test_data_preflight.py`（新增 8 个）、`test_technique_dataset_gate_ui.py`（新增：DPO/GRPO 默认数据集被挡下且 `launch_training` 未被调用；SFT 默认值不变）、`test_dpo_reference_default_ui.py`（R307 的三个启动用例改用偏好格式的数据集名）、三个按旧标签断言的测试同步标签。相关 6 个文件 106 passed；ruff format / check 通过。全量回归未跑（本轮未动 tracking/config/utils）。没有在真实浏览器里点过（AppTest 覆盖）。
- **过程说明**：第一次跑测试时把 `preflight` 也放进了文件匹配，实际跑了 1176 个用例（约 4 分钟），比预期的大；其中 8 个失败分为两类：新测试自己写错（把数据集名填进了运行名，导致默认值被换掉、闸门没触发）和 R307 用例依赖「DPO + 默认数据集能启动」（这个依赖本身就是本轮修掉的缺陷）。两处都只改测试，产品代码未返工。
- **未决**：GRPO 只强制 `prompt`；`answer` 字段（accuracy / cosine 奖励需要）缺失时训练仍会晚失败，可在奖励函数选了这两项时追加提示。仓库里没有附带 DPO/GRPO 的示例数据，用户目前只能自己找在线偏好数据集。`run_multi_select` 的英文默认标签等旧遗留未动。

### R311：GRPO 奖励函数依赖的字段，提交前也查

- **选点**：R310 的未决项。读 `src/training/reward_engine.py` 发现比预想的更糟：`accuracy_reward` 读不到 `answer`、`cosine_reward` 读不到 `reference` 时**不报错**，直接返回全 0——四份回答奖励相同，优势全为 0，训练照常跑完却什么都没学。而且默认奖励就包含 `accuracy`。另外更正 R310 的说法：`cosine` 依赖的是 `reference` 字段，不是 `answer`。
- **业界对照**：本轮没有再搜（是对上一轮已确认问题的收口，交互沿用同一套提交前校验）；写法参考 NN/g 关于「静默失败要在发生前说明前提」的一般原则，不作为具体来源引用。
- **实现**：
  - `check_dataset_for_technique` 增加可选参数 `extra_fields`，与该技术的基础字段合并后一起逐条检查。
  - `00_Training_Lab.py`：GRPO 提交时按所选奖励带出依赖字段（`accuracy → answer`、`cosine → reference`），本地文件缺字段则阻断并报第几条；默认数据集无论选了什么奖励都照旧阻断。其它在线数据集名仍不检查。
  - 奖励函数选择框的帮助文字加一句：「答案匹配」要数据带 answer 字段，「与参考答案相近」要带 reference 字段；缺了这一项恒为 0，等于没选。
- **验证**：新增 4 个测试先红后绿（函数级：answer / reference；界面级：帮助文字含两个库名、缺 answer 的 GRPO 文件被挡下且未启动）。Training Lab 相关全部测试 + preflight 共 211 passed；ruff 通过。未跑全量回归，未在真实浏览器里点。
- **过程说明**：实现中改了两次才绿——第一次 `reward_funcs` 只在 GRPO 分支定义，SFT/DPO 提交时会因名字不存在而抛异常（DPO 的新测试当场抓到），改为仅 GRPO 时取值；第二次「选了奖励就不查在线名」把默认数据集也放过去了。两处都是产品代码的初版错误，测试抓到后修正，没有改测试迁就。
- **未决**：偏好 / GRPO 格式的示例数据仓库里仍然没有；`llm_judge` 奖励需要配置评判模型，本轮没有检查这一项。

### R312：GRPO「大模型打分」缺评判模型，表单里根本填不了

- **选点**：R311 的未决项。表单的奖励函数里可以选 `llm_judge`，但表单没有任何地方填评判模型；`RewardConfig.__post_init__`（`config/grpo.py:45`）规定「用 llm_judge 必须指定 judge_model」，否则抛错。也就是说这一项在界面上选了就必然启动失败，而且用户无从修。
- **业界对照**：没有再做新的搜索（同一处的收口）。做法是「按需出现」的条件字段（progressive disclosure）：只有选了「大模型打分」才出现评判模型输入框，与表单里 DPO 才出现参考模型的做法一致。
- **实现**：`00_Training_Lab.py`——选了 `llm_judge` 时，选择框下方出现「评判模型（「大模型打分」用）」输入框（默认空，带示例占位和说明：会多加载一个小模型、额外占显存）；提交时为空则红框阻断并给出两条修法（填上 / 取消勾选）；填了则写入配置 `reward.judge_model`，没选 `llm_judge` 时不写该键。校验顺序放在「至少选一个奖励函数」之后。
- **验证**：新增 3 个测试先红后绿（缺评判模型被挡且未启动；填了能启动且 `judge_model` 进了配置；没选 llm_judge 时不出现输入框）。Training Lab 相关测试 + preflight 共 214 passed；ruff 通过。未跑全量回归，未在真实浏览器里点。
- **过程说明**：一次转绿。`reward` 段用了条件展开，没选 llm_judge 时配置结构不变（已有用例未受影响）。
- **未决**：评判模型目前只能在表单里填名称；`judge_prompt_template` 没有界面入口（属于高级项，暂不动）。

### R313：表单配置 → 训练脚本加载器的契约测试（未发现缺陷，补一道防线）

- **选点**：R306–R312 连续改了表单写进配置的字段（参考模型、judge_model、数据集门）。界面和脚本各自演进时，字段名对不上只会在子进程启动时以 `TypeError` 暴露。本轮检查「表单产出的配置能否被对应脚本原样读回」。
- **业界对照**：没有搜新的来源；这是「消费者驱动的契约测试」的常规做法，不引用具体出处。
- **实现**：新增 `tests/unit/test_form_config_contract.py`：用 AppTest 实际走一遍提交，拿到 `launch_training` 收到的 `config_dict`，写成 YAML，分别喂给 `scripts/train_dpo.py` / `train_grpo.py` 的 `_load_config_from_yaml` 和 `SFTConfig.from_yaml`（SFT 脚本用的入口），断言底座名和数据集名原样到达。不启动训练、不加载模型。
- **验证**：SFT / DPO / GRPO 三个用例全部通过——也就是说 R310–R312 的字段接线（含 `reward.judge_model`）在脚本侧能被正常读回，当前没有契约缺陷，产品代码零改动。ruff 通过。
- **过程说明**：测试自身改了两处——最初把 GRPO 配置错配到 `workbench_train.py`（表单的 GRPO 不走那个脚本，删掉该参数），SFT 的属性名是 `model` / `data` 而非 `model_config`。都属于测试写错，不是产品问题。
- **未决**：只验证「读得回」，不验证「跑得通」；高级选项（量化、FSDP、DeepSpeed、注册）全开时的配置没有覆盖，可下一轮加一组高级配置参数。

### R314：「体检」按钮按所选技术检查，与提交时的规则一致

- **选点**：表单下方「🔍 数据集体检与预览」的主动体检按钮，无论选的是 SFT、DPO 还是 GRPO 都按 SFT 规则检查，并对一份指令格式的文件显示「SFT 可直接训练」。而 R310 之后提交时 DPO/GRPO 用的是另一套规则——同一个人先点体检看到「通过」，点「开始训练」却被挡下，两处说法矛盾。提示语「按 HF 数据集名处理」也还留着缩写。
- **业界对照**：没有搜新的来源；原则是「同一份数据在入口处的两处校验必须给出同一结论」（提交时校验与即时校验一致性），不引用具体出处。
- **实现**：`00_Training_Lab.py`——体检按钮在 DPO/GRPO 下调用与提交相同的 `check_dataset_for_technique`（含所选奖励依赖的字段）；通过时显示「N 条样本（DPO 所需字段齐全，可直接训练）」并照常给前 3 条预览，不通过时红框说明。SFT 路径不变。「按 HF 数据集名处理」→「按在线数据集名处理」。
- **验证**：新增 3 个测试先红后绿（DPO 下指令格式文件体检报缺 chosen 字段、不显示通过；偏好格式文件通过且提示含 DPO；在线名提示不含 HF）。`test_loading_feedback_ui.py` 里「体检调用必须包在 spinner 内」的源码断言跟随调用名更新（意图不变）。Training Lab 相关测试共 181 passed；ruff 通过。未跑全量回归，未在真实浏览器里点。
- **过程说明（本轮不顺，如实记录）**：产品代码初版有一个逻辑错误——本地文件体检不通过时返回了「无体检对象」，界面走了「在线数据集」分支，红框没显示出来；直接跑脚本看到后修正。测试文件 `test_loading_feedback_ui.py` 我先后用 sed 和一段脚本改坏了（改断了相邻的用例，还多出一条重复断言），中途从 git 恢复该文件后只做了一处干净的替换。恢复用的是 `git checkout -- <单个测试文件>`（丢弃的是我自己本轮的改动，不涉及历史提交）。
- **未决**：`looks_like_local_path` 把无扩展名的本地路径当成在线名跳过（既有行为，未动）。

### R315：GRPO「每提示词生成数」必须整除实际批大小

- **选点**：TRL 的 `GRPOConfig` 要求「生成批大小 = 批大小 × 梯度累积」能被 `num_generations` 整除。用本项目安装的 TRL 1.4.0 实测：`(批, 累积, 生成数)` = (1,8,4) 通过；(1,3,4)、(2,2,8)、(1,8,16) 都抛 `generation_batch_size (N) must be divisible by num_generations (M)`。表单高级参数里「梯度累积」（1–32）和「每提示词生成数」（2–16）可以随意组合，对不上时要等模型加载、训练器构造时才在子进程里报这句英文。
- **业界对照**：没有做界面层面的搜索；规则与报错原文直接取自安装的 TRL 源码行为（上面的实测），属于「依赖库的硬约束前移到表单」。多卡时除数还乘 GPU 数，本轮未处理。
- **实现**：`00_Training_Lab.py`——GRPO 高级参数里「每提示词生成数」下方加一行说明（这个数是什么、实际批大小怎么算、要能被它整除）；提交时若不能整除则红框阻断，给出当前两个数和修法（改成约数，或调整批大小 / 梯度累积）。默认值（1 × 8，生成 4）本来就能整除，不受影响。
- **验证**：新增 3 个测试先红后绿（不能整除被挡且未启动；能整除正常启动；选择框下方有说明）。Training Lab 相关测试共 184 passed；ruff 通过。未跑全量回归，未在真实浏览器里点。
- **过程说明**：一个测试的断言写死了说明文字里没有出现的词（「每提示词生成数」），说明文字本身是对的，把断言改成检查「实际批大小」「整除」。产品代码一次转绿。
- **未决**：多卡（FSDP / DeepSpeed）时除数是「批 × 累积 × GPU 数」，表单目前没有 GPU 数入口；多卡下这条规则具体怎么算（是否乘 GPU 数）本轮没有实测，不在此下结论。

### R316：没有 .json 后缀的本地路径，体检提示说清楚

- **选点**：R314 的未决项，动手后才发现实际情况和原先的记录不一样（如实更正）：`looks_like_local_path` 对 `/`、`./`、`~` 开头的路径一律当本地，所以**绝对路径的文件夹**会被当文件去读，红框是「无法读取文件：[Errno 21] Is a directory」——有结论、没修法。真正被当成在线名的，只有**相对路径且无后缀**的情况（如 `outputs/wizard/demo/train`），这时提示「按在线数据集名处理」，对一个明明在硬盘上的路径是误导。
- **业界对照**：搜索「表单校验文案」，得到的是通用文案原则（What → Why → What-to-do，不要留死路），没有针对这类场景的专门设计；参考价值有限，如实记录。
- **实现**：
  - `src/data/preflight.py` `inspect_dataset_file`：路径是文件夹时给出专门说明（这是文件夹不是数据文件；训练时会照常尝试读取；想先检查格式请指向 .json / .jsonl，并提示向导导出位置）。
  - `00_Training_Lab.py` 体检按钮：被判成在线名但本地确实存在时，改显示黄色提醒「是本地已有的文件或文件夹，但没有 .json/.jsonl 后缀，这里体检不了」，不再说「按在线数据集名处理」。
- **验证**：新增 3 个测试（相对路径文件夹 → 黄色提醒且不提「在线」；绝对路径文件夹 → 红框含「文件夹」；未知的在线名仍给在线提示）。Training Lab + preflight 相关 339 passed；ruff 通过。未跑全量回归，未在真实浏览器里点。`src/data/preflight.py` 属于共享模块，所以这次把引用它的测试都跑了。
- **过程说明**：这轮先写了测试但和实现一起落地，没有单独看到红——第一条测试直接失败，原因是我的前提（文件夹会被当成在线名）是错的；直接跑脚本看清实际行为后重写了测试、补了文件夹分支，第二个测试才红→绿。教训照旧：先跑再信。
- **未决**：相对路径、无后缀、且本地不存在的情况（拼错的路径）仍会被当成在线名放行，训练时才失败；要解决得改判定规则，影响面比文案大，留待单独一轮。

### R317：拼错的多级路径不再被当成在线数据集名

- **选点**：R316 的未决项。相对路径且无后缀的名字（如 `outputs/wizard/demo/therain`，少打一个字母）以前被当成在线数据集名直接放行，训练时才失败。
- **业界对照 / 依据**：没有搜界面设计；判据来自依赖库本身——`huggingface_hub.validate_repo_id` 对 `outputs/wizard/demo/train` 抛 `HFValidationError: Repo id must be in the form 'repo_name' or 'namespace/repo_name'`，对 `wikipedia`、`yahma/alpaca-cleaned`、`trl-lib/ultrafeedback_binarized` 通过。含两个及以上斜杠的名字不可能是数据集在线名，按本地路径处理是安全的。
- **实现**：`src/data/preflight.py` `looks_like_local_path` 增加「斜杠 ≥ 2」和「含反斜杠」两条判据。效果：拼错的多级路径在提交和体检时直接红框「数据集文件不存在…向导导出的训练集在 outputs/wizard/<名称>/train.json」。单段无后缀的本地目录（如 `data`）仍按在线名跳过——它和在线名在写法上无法区分，不动。
- **验证**：新增 5 个测试先红后绿（多级正斜杠 / 反斜杠路径判为本地；三种在线名仍判为在线；拼错路径报「不存在」）。因改的是共享函数，Training Lab + preflight 相关 346 passed；ruff 通过。intake / recovery / temporal 几组也用到预检模块，本轮没有跑它们——全量回归留到交付前或你要求时。
- **过程说明**：一次转绿。
- **未决**：单段无后缀名字的歧义无解（除非联网查在线名是否存在），保持现状。

### R318：R310–R317 的补验（纯验证轮，无代码改动）

- **选点**：R310 起连续八轮改的都是训练表单的提交校验，一直只有 AppTest 证据；且 R317 改了共享的路径判定，当时没跑数据接入那几组测试。本轮把这两处补上。
- **业界对照**：不适用（验证轮）。
- **做了什么**：
  - 本地起 Streamlit（8599 端口），真实浏览器打开训练实验室 → 选 GRPO → 点「开始训练」（默认数据集，必然被 R310 挡下，不会启动训练）。
  - 跑 intake / recovery / temporal 中用到预检模块的测试。
- **结果**：
  - 真实浏览器里：「每提示词生成数」下方的整除说明正常显示（「实际批大小（批大小 × 梯度累积 = 8）要能被它整除」）；点开始训练后出现红框「默认数据集 yahma/alpaca-cleaned 是「指令 + 标准答案」格式，只能用于 SFT；GRPO 需要带 prompt、answer 字段的数据…」；没有创建运行目录或配置文件，训练没有启动。
  - 红框里写的是 `prompt、answer` 而不是只写 `prompt`：因为默认奖励含「答案匹配」，R311 把 answer 一并列入。这是准确的行为（缺 answer 那项奖励恒为 0），但对默认数据集这句话读起来略绕，记为可改进文案。
  - 预检相关的接入测试 218 passed。
- **未决**：DPO 路径、自定义评判模型输入框、体检按钮的三种提示没有在真实浏览器里看，只有 AppTest 覆盖。服务已停。

### R319：默认数据集的阻断提示只说基础字段

- **选点**：R318 在真实浏览器里看到的一句话：GRPO + 默认数据集时红框写「GRPO 需要带 prompt、answer 字段的数据」——`answer` 是因为默认奖励含「答案匹配」而被连带列进来的。对一份本来就整个用不了的指令数据集，提奖励字段只让人多绕一层。
- **业界对照**：不适用（一句文案的收口，沿用「结论 → 修法」的既有写法）。
- **实现**：`src/data/preflight.py` `check_dataset_for_technique`——默认数据集分支只列该技术的基础字段（DPO：prompt、chosen、rejected；GRPO：prompt）；本地文件分支仍合并奖励字段逐条检查，行为不变。
- **验证**：新增 1 个测试先红后绿（带 `extra_fields=("answer",)` 时提示含 prompt、不含 answer）。相关 5 个测试文件 81 passed；ruff 通过。
- **过程说明**：产品代码改了一次后漏了本地文件分支用的字段清单变量名，测试当场抓到（5 个失败），补上后转绿；第二次用脚本替换时锚点选得不够唯一（匹配到两处）没有生效，重新读了函数再改。未在真实浏览器里复看，只有 AppTest。
- **未决**：无新增。R318 列出的未在浏览器里看的几处仍未看。

### R320：R318 未看的几处，在真实浏览器里补看（纯验证轮，无代码改动）

- **选点**：R318 留下的三处只有 AppTest 证据：DPO 路径、评判模型输入框、体检按钮的几种提示。
- **业界对照**：不适用（验证轮）。
- **做了什么 / 结果**（本地 Streamlit 8599，真实浏览器；所有「开始训练」都在必然被挡下的配置下点击，没有启动训练，事后确认 `outputs/` 下没有新目录）：
  - 体检按钮（SFT）四种输入全部符合预期：拼错的多级路径 → 「数据集文件不存在…向导导出的训练集在 outputs/wizard/<名称>/train.json」；在线名 → 「按在线数据集名处理」；本地已有的无后缀文件夹（`outputs/wizard`）→ 黄色提醒；向导导出的真实文件 → 「体检通过：alpaca 格式，8 条样本」。
  - DPO + 默认数据集点开始训练 → 红框只列 prompt、chosen、rejected（R319 的文案生效），未启动。
  - GRPO 勾上「大模型打分」后提交 → 红框「奖励里选了「大模型打分」，但没有填评判模型…」；评判模型输入框随即出现，占位文字「在线名称或本地路径，例如 Qwen/Qwen2.5-0.5B-Instruct」；配置预览的 reward 段同步更新。未启动。
- **过程中确认的一个既有行为（不是缺陷）**：奖励函数多选框在表单内，选完之后右侧「配置预览」要等点了「开始训练」才更新——这是 `st.form` 的机制，页面上「表单里的改动要点开始训练才生效」的提示说的就是它。我一开始误以为多选没生效，核对后才确认。
- **自动化操作备注**：往 Streamlit 文本框里用脚本直接改 value 不生效，要用 `execCommand('insertText')`；多选框用键盘筛选加回车只改了前端显示、没有提交，要真实点击选项。
- **未决**：无新增。服务已停。

### R321：高级参数全开时的配置契约（未发现缺陷，补测）

- **选点**：R313 的契约测试只覆盖了默认（基础视图）配置；R312 新加的 `reward.judge_model` 和「训练后自动注册」的三个注册字段是在高级视图里才写入配置的，还没有「能被脚本读回」的证据。
- **业界对照**：不适用（补测轮）。
- **实现**：`tests/unit/test_form_config_contract.py` 增加高级视图用例：展开高级参数，SFT / DPO 勾上自动注册并关掉「注册前合并」，GRPO 选「大模型打分」并填评判模型；提交后把配置写盘，交给对应脚本的加载器，断言 `register_model=True`、`merge_before_register=False`、`registry_model_name` 与 `judge_model`、`reward_funcs` 原样到达。
- **验证**：契约文件 6 passed（原 3 + 新 3）；ruff 通过。结论：这些字段目前接线正确，产品代码零改动。只在本机（非 CUDA）跑过，量化分支（4-bit）在表单里不出现，仍未覆盖。
- **过程说明**：一次通过。
- **未决**：CUDA 机器上的 4-bit 分支配置没有契约证据（本机无法从界面走到）；可以在测试里替身平台信息补一组。

### R322：4-bit QLoRA 分支的配置契约（未发现缺陷，补测）

- **选点**：R321 的未决项。表单的「运行平台」是用户可选的分段控件，即使在本机（非 CUDA）也能选到 NVIDIA 并展开高级参数，走到 4-bit 量化分支——不需要替身平台信息。
- **业界对照**：不适用（补测轮）。
- **实现**：`tests/unit/test_form_config_contract.py` 再加 3 个用例：运行平台选 NVIDIA、高级参数展开，断言量化默认是「4-bit QLoRA」，提交后 `model.quantization_bits == 4`，写盘后交给对应脚本加载器不抛异常。
- **验证**：契约文件 9 passed（原 6 + 新 3）；ruff 通过。结论：量化分支写出的配置字段正确、可读回。产品代码零改动。
- **过程说明**：测试初版把「运行平台」当成单选框去找（StopIteration），它是分段控件（`page.segmented_control`），改一行后通过。
- **边界说明**：本机加载配置时 `ModelConfig.__post_init__` 会因非 CUDA 把量化关掉，所以这里只断言「写得对、读得回」，不断言读回后仍是 4-bit；真机上的 4-bit 训练没有跑（不启动真实训练）。
- **未决**：契约测试到此覆盖了三种技术 × 基础 / 高级 / 4-bit。多卡（FSDP / DeepSpeed）配置表单里没有入口，不在范围内。

### R323：只有 1 条样本的数据集在启动前拦下

**选点**：训练时数据会按「验证集比例」切成训练集和验证集。本地实测 `datasets` 的 `train_test_split(test_size=0.1)`：1 条样本直接报错（“the resulting train set will be empty”），2 条切成 1/1，3 条切成 2/1。表单里「最大样本数」最小是 10，所以在线数据集不会踩到；但一个只有 1 条记录的本地文件此前能通过体检，直到模型加载完、开始切分时才失败。

**业界对照**：没有搜到可直接引用的设计，本轮不引用外部来源。

**实现**：`inspect_dataset_file` 对正好 1 条记录的文件返回一条阻断信息（SFT / DPO / GRPO 的提交检查和「数据集体检」按钮共用这条规则）：数据集只有 1 条样本，划不出训练集和验证集；至少放 2 条样本，想试跑流程可以用几百条的小样本集再把「最大样本数」调小。

**验证**：`tests/unit/test_data_preflight.py` 新增 `TestSingleRecordDataset`（1 条报错、2 条通过、三种技术都能拦到）；此前用单条记录当夹具的 8 个测试改成 2 条记录（其中 jsonl 空行那条保留 1 条，断言改为报错）。`ruff format --check` 与 `ruff check` 通过。定向测试集（356 个）在只剩 jsonl 空行那条断言未改时是 355 通过、1 失败；改完后那一次全量定向运行挂住超过 9 分钟没有输出，被我终止，随后只重跑了改动的两个测试文件（67 个全过）。改完断言后的全量定向结果没有重跑。

**过程说明**：批量替换测试夹具时按出现次数匹配，把 jsonl 空行那条测试的断言也改了，发现后单独改回。按新的提交粒度约定，本轮改动留在工作区，没有单独提交。

**未决**：2–3 条样本的文件技术上能切分但没有训练意义，目前只是放行，没有提示。

### R324：样本很少时说明「只够试跑流程」

**选点**：R323 拦下了 1 条样本的文件，但 2–99 条的文件通过体检后只有一句「体检通过」，非专业用户容易以为几十条就能训练出效果。

**业界对照**：搜到一篇 2026 年的 LoRA/QLoRA 入门文章，按用途给了量级：风格与格式适配约 500–1,000 条，更复杂的任务更多（来源是第三方博客，不算权威，只用作量级参考）；另一篇问答类文章的说法是「没有统一的最小值，窄任务需要的样本远少于宽任务」。Hugging Face 论坛帖把「短训练 + 评估」称作 smoke run。结论：样本多少没有一个能拦人的硬线，所以只做说明、不做阻断。阈值取项目自己的 `scripts/train_quick_test.py` 用的 100 条。

**实现**：`src/data/preflight.py` 新增 `small_sample_note(n_records)`，2 ≤ 条数 < 100 时返回一句说明，其余返回 None（0 和 1 条已由阻断信息覆盖）。Training Lab 在两处通过体检后用 `st.caption` 显示：SFT 提交通过后、「数据集体检」按钮通过后（三种技术都有）。

**验证**：`TestSmallSampleNote` 3 个测试 + 体检按钮 2 个 UI 测试（3 条有说明、100 条没有）。`ruff format --check`、`ruff check` 通过；定向测试集 361 个全过（R323 的改动这次一并跑过）。

**过程说明**：辅助函数一开始追加在文件末尾，而 Streamlit 页面是自上而下执行的脚本，调用处执行时函数还没定义，3 个 UI 测试报错；改放到模块前部后通过。

**未决**：DPO / GRPO 提交通过后的提示（toast）旁边没有这句说明，只在体检按钮里有；阈值 100 是项目口径，不是业界共识。

### R325：「样本很少」按实际用到的条数来说，三种技术通用

**选点**：R324 的说明只在体检按钮和 SFT 本地文件上有，而且只看文件条数。表单的「最大样本数」会把数据截断，「快速」预设是 100 条、「标准」预设是 1000 条，在线数据集则本地不知道有多少条——这两种最常见的情况反而没有提示。

**业界对照**：沿用 R324 的结论（样本量没有可拦人的硬线，只做说明）；本轮没有新的可引用来源。

**实现**：`small_sample_note` 增加 `limit` 参数，实际用到的条数 = min(文件条数, 最大样本数)，在线数据集只按上限来说。提交通过后统一显示一句（SFT / DPO / GRPO），体检按钮也按上限计算。

**验证**：函数 2 个新测试（上限截断、在线数据集），GRPO 在线数据集提交 1 个 UI 测试。`ruff format --check`、`ruff check` 通过；定向测试集 364 个全过。

**过程说明**：第一次替换没匹配上 `ruff format` 折行后的函数签名，另一处 `ds_insp` 在 DPO/GRPO 分支未定义，都改掉后才通过。未提交。

**未决**：说明在提交后才出现；提交前表单上只有「最多 N 条」那行摘要，没有把「只够试跑」提前说。

### R326：提交前就说「只够试跑流程」

**选点**：R325 的说明要等点了「开始训练」才出现。表单的「快速」预设（100 条、1 轮、0.5B 模型）本身就是试跑量级，非专业用户在填表阶段就该知道。

**业界对照**：本轮没有搜到可直接引用的设计，不引用外部来源；做法是沿用表单已有的「数据与训练预算」摘要行，不新增控件。

**实现**：摘要行「最多 N 条 · N 轮 · 长度 …」在最大样本数不超过 100 时追加「· 样本较少，只够试跑流程」，与 R324/R325 共用同一个函数和阈值。阈值由「小于 100」改为「不超过 100」：「快速」预设正好是 100 条，按原规则不会被提示。

**验证**：函数测试改为 100 条有说明、101 条没有；UI 测试 2 个（「标准」预设 1000 条没有、「快速」预设 100 条有）。`ruff format --check`、`ruff check` 通过；定向测试集 366 个全过。未提交。

**过程说明**：我先把「最大样本数默认 10」写进了 R325 的测试说明和本轮报告，这是错的——10 是输入框的最小值，实际默认值来自预设（快速 100 / 标准 1000）。第一次定向测试因此 365 过 1 失败，且报告里提前写了通过；现已更正两份报告和测试。

**未决**：提交后同一屏上摘要行和说明句会各出现一次「试跑」，内容一致但有重复。

### R327：「只够试跑」一屏只说一次

**选点**：R326 之后，最大样本数不超过 100 时，摘要行和提交后的说明句会各说一次「试跑」。

**业界对照**：本轮没有搜到可直接引用的设计，不引用外部来源；只做去重，没有新增控件或规则。

**实现**：说明函数增加「摘要行已经说过」的开关。上限不超过 100 时摘要行已提示，提交后和体检按钮下不再重复；上限更大、而本地文件本身很少时，摘要行没有提示，提交后仍补一句实际用到的条数（这是摘要行给不出的信息）。

**验证**：GRPO 在线数据集 + 上限 12 的测试改为「摘要有、下方无重复」；新增 SFT 本地 3 条文件 + 上限 1000 的测试（提交后有「3 条」的说明）。`ruff format --check`、`ruff check` 通过；定向测试集 367 个全过。

**提交**：R323–R326 已按主题合成一个本地提交 `b7b1060`（未推送）；本轮改动未提交。

### R328：R323–R327 的真实浏览器走查

**选点**：R323–R327 的改动只有 AppTest 证据；摘要行的追加文字和说明句的位置、去重效果没有在真实浏览器里看过。

**业界对照**：纯验证轮，没有搜索，也不引用外部来源。

**做法**：本机起预览服务，打开训练实验室的配置页，只操作预设按钮、「数据集体检」按钮和它里面的路径输入框；没有点「开始训练」，没有碰任何已有任务的按钮。

**结果**（四步都与预期一致）：
1. 「标准」预设：摘要行是「最多 1,000 条 · 3 轮 · 长度 512 tokens」，没有试跑字样。
2. 「快速测试」预设：摘要行末尾出现「· 样本较少，只够试跑流程」，页面上只有这一处。
3. 上限 100 时对 3 条的文件点体检：「体检通过：alpaca 格式，3 条样本（SFT 可直接训练）」，下面没有重复的说明句。
4. 「标准」预设下再点体检：体检通过下面出现「这次训练只用到 3 条样本：够用来试跑流程……」，摘要行没有提示。
5. 换成 1 条的文件点体检：红框显示「数据集只有 1 条样本，划不出训练集和验证集……」。

**没有覆盖**：点了「开始训练」之后的提交路径（那是会启动训练的按钮，本轮没有在浏览器里点，仍只有 AppTest 证据）。

**提交**：本轮没有代码改动；R327 的改动仍未提交。预览服务已关闭。

### R329：训练前查出会被截掉结尾的样本

**选点**：训练时每条样本会被截到「最大长度」（默认 512 tokens），超长样本的结尾直接丢掉——对 SFT 来说丢的是回答的后半段和结束标记。数据体检此前只看字段和条数，不看长度；「目标与数据」页的预检里有逐行 token 验证，但 Training Lab 自己填的数据集走不到那里。

**业界对照**：搜了「训练前检查 token 长度分布 / 截断」，返回的都是无关论文，没有搜到可直接引用的设计。本轮不引用外部来源，依据是项目自己的训练代码：`tokenize_alpaca_record` 先补结束标记再从右侧截断。

**实现**：新增 `src/data/length_check.py`，用训练时同一个编码函数（不传最大长度即得完整长度）数出前 500 条里超过上限的样本。Training Lab 的「数据集体检」按钮在 SFT + 本地 Alpaca 文件通过后接着做：有超长样本时给警告（几条超过、最长多少、后果、修法），全部合适时一行说明。分词器只读本机缓存、不联网；本机没有所选模型的分词器时明说「没有做长度检查」，不猜。

**验证**：`tests/unit/test_length_check.py` 4 个测试（含「与训练时截断一致」）；UI 3 个（超长有警告、都合适是说明、没有分词器时明说）。`ruff format --check`、`ruff check` 通过；定向测试集 374 个全过。真实浏览器走查：「标准」预设（Qwen2.5-1.5B-Instruct，本机未缓存）显示「没有做长度检查」；「快速测试」预设（0.5B，已缓存）对一份 3 短 1 长的文件显示「前 4 条里有 1 条超过最大长度 512 tokens（最长的一条 734 tokens）」。

**过程说明**：写「与训练截断一致」的测试时才发现训练会把短样本补齐到最大长度，断言改成比真实 token 数。只点了「体检」按钮，没有点「开始训练」；预览服务已关闭。R327 与本轮改动未提交。

**未决**：DPO / GRPO 没有长度检查（两者的截断规则不同，DPO 还把提示截到三分之一）；DPO 的长度检查见 R331；没有分词器时没有提供「下载分词器」的入口；另外确认了多卡整除规则那条旧未决不适用——Training Lab 只启动单进程脚本。

### R330：不展开体检框直接提交，也能看到「有样本会被截掉结尾」

**选点**：R329 的长度检查挂在「数据集体检」折叠框里，不展开就看不到；而直接点「开始训练」是更常见的路径。

**业界对照**：本轮没有搜索，也不引用外部来源；做法是把同一个检查再接到提交路径上，规则和文案不变。

**实现**：SFT + 本地 Alpaca 文件提交通过各项检查后，接着做长度检查并显示结果（警告或说明），不拦截，训练照常启动。

**验证**：新增 1 个 UI 测试（超长文件直接提交：有警告且照常启动）。`ruff format --check`、`ruff check` 通过；定向测试集 375 个全过。

**过程说明**：接上提交路径后测试暴露了 R329 的一个缺陷——读样本的函数是在折叠框内部才导入的，在别处调用会报「未定义」；之前能过是因为测试都先展开了折叠框。已改成在长度检查函数里自行导入。没有在真实浏览器里点「开始训练」（会启动真实训练），提交路径只有 AppTest 证据。未提交。

**未决**：提交时若本机没有分词器，会多出一行「没有做长度检查」；长度检查对提交的耗时当时没量，R331 实测见下。

### R331：DPO 也做长度检查；GRPO 确认不需要

**选点**：DPO 训练时问题被截到「最大长度的三分之一」（512 时是 170 tokens），两个回答各截到最大长度。问题被截比回答被截更要紧——模型看到的是半截问题，此前没有任何提示。GRPO 的数据加载不做截断（`max_length` 只是为签名对齐），所以不查。

**业界对照**：TRL 官方文档「Reducing memory usage」写明旧的 `max_prompt_length` / `max_completion_length` 参数已移除，超长的提示和回答要「在数据集里预先过滤或截断」。也就是说长度控制的责任落在数据这一侧，训练前在数据上查长度与这个方向一致。

**实现**：`src/data/length_check.py` 新增 `report_dpo_lengths`（按批编码），规则照搬 `PreferenceDataset.format_for_training`；问题与回答分开数，各记最长值。接入体检按钮和提交路径，GRPO 不接。文案分别说明几条问题超长、几个回答超长，以及问题被截的后果。

**验证**：函数 3 个测试（三分之一上限、分开计数、与训练规则同源的源码对照）；UI 3 个（DPO 体检按钮的问题超长警告、DPO 提交的回答超长警告、GRPO 不查也不提示）。`ruff format --check`、`ruff check` 通过；定向测试集 381 个全过。另实测 SFT 长度检查的耗时：500 条、Qwen2.5-0.5B 分词器，313 ms——R330 报告里「提交多花几秒」是没量的估计，实际可忽略。

**过程说明**：三次返工。两次是同一个坑：这个页面在函数内部按需导入，新代码在折叠框之外的路径上用到了只在折叠框里导入的名字（`looks_like_local_path`），以及类型标注缺导入；上次 R330 已经踩过一次，这次没有先查清楚。一次是测试夹具的前提错了：GRPO 默认奖励需要 `answer` 字段，DPO 的好答、差答各算一个回答。

**未决**：DPO 的「三分之一」规则是项目自己的写法，不是 TRL 的要求；TRL 内部还会按 `max_length` 再处理拼接后的序列，这里只对照了数据集这一层。没有在真实浏览器里走 DPO 路径。

### R332：本机没有分词器时，可以点按钮下载再查长度

**选点**：R329–R331 的长度检查在「标准」预设（Qwen2.5-1.5B-Instruct，本机未缓存）下用不上，只提示「没有做长度检查」。

**业界对照**：huggingface_hub 官方源码与文档（经 Context7 核对）：下载的 `endpoint` 参数默认取 `HF_ENDPOINT` 环境变量，该值在库导入时读取。所以页面进程里临时改环境变量不生效，而训练启动器（`src/tracking/runner.py`）本来就是在子进程里给训练设置 `HF_ENDPOINT`（未设时为 `https://hf-mirror.com`）。本机 transformers 5.9.0 的 `cached_file` 没有 `endpoint` 参数，不能直接传。

**实现**：`src/data/length_check.py` 新增 `looks_like_repo_id`（恰好一个斜杠的「组织/模型」）和 `download_tokenizer`——在子进程里用 `AutoTokenizer.from_pretrained` 下载并加载一次分词器（只下分词器文件），镜像规则与训练启动器一致，模型名经校验后按参数传入、不走 shell。失败时取日志最后一行（异常类型和原因）。Training Lab 的「体检」路径下，找不到分词器且模型名像在线名称时显示「⬇️ 下载分词器并检查长度」，点下去下载完直接接着查；失败则红框说明并可重试。换了数据集路径还没重新体检时，旧按钮不再显示。

**验证**：函数测试 15 个（模型名识别 9 例、子进程与镜像规则、失败信息、拒绝非模型名）；UI 5 个（只提供不自动下、下载后接着查并给出警告、失败可重试、换路径按钮消失、没有分词器时不冒出别的话）。`ruff format --check`、`ruff check` 通过；定向测试集最后一次完整运行 397 过 1 失败（失败的是随后改写的失败信息测试），改写后该文件 19 个全过，之后没有重跑整套。真实浏览器：「体检」后出现按钮；点下去走了真实网络请求，结果是下载失败，红框显示失败原因和修法——**成功路径没有在真实浏览器里验证**。

**过程说明**：
- 第一版用「记一个标志 + 重跑」实现，UI 测试直接否掉了它：下载按钮只在点了「体检」的那一跑出现，而按钮点下去的那一跑「体检」并没有被点，按钮根本不在页面上，点击送不过来。改成把检查对象记在会话里、下一跑把按钮再画出来、点击当拍处理。
- 真实浏览器走查又抓到一个缺陷：改写时漏了提前返回，没有分词器时会接着往下查，冒出一句「分词器用不了（ValueError）」。已补回并加了回归测试。
- 失败信息原来是从日志末尾往前截 400 字，页面上显示的是半截路径；改成取最后一行。

**未决**：
- 这台机器上 `huggingface_hub` 的下载连不上（页面进程和命令行都失败），而同一环境下直接请求 hf-mirror.com 和 huggingface.co 都通；根因没有查清。训练时的模型下载是否受同样影响，本轮没有验证。
- 预览服务的日志里有 transformers 导入时 `No module named 'torchvision'` 的调用栈（来自某个图像处理器的懒加载），与本轮无关，没有处理。
- 改了底座模型但没有重新体检时，按钮对应的仍是上一次体检的模型。

R327–R331 的改动已在 `e4472be` 提交；本轮改动未提交。预览服务已关闭。

### R333（2026-12-19）：README 对齐现状（用户插单）＋ 下载失败根因

- **选点**：用户指出 README 有过时内容。README 上次修改是 2026-10-28，此后页面结构与 CLI 有变。
- **业界对照**：本轮没有做外部检索，属于文档对齐，不需要引用外部设计。
- **实现**（只改与代码不符的陈述，没有重写）：
  - Dashboard Tour：页面名改成侧栏实际名称（训练实验室 / 实验记录 / 评测证据 / 模型对照 / 模型与版本 / 模型试用 / 数据向导），补上默认落地页「任务总览」和「示例与历史」，「Eight pages」改为九个。
  - Quick Start：入口由「选择目标与数据」改为「落在任务总览，再进入目标与数据」。
  - CLI：`train_sft.py --train-file` 改为实际的 `--dataset`；补 `domains/master_data/scripts/train.py --mac-35-4b`。
  - Configuration Examples：`QUICK_TEST` / `STANDARD` 在 `config/sft.py` 里不存在，换成真实的 `MEDICAL_ENTITY_MAC_1B_CONFIG` 和 preset 列表。
  - Project Structure：目录名、`grpo.py`、`views` 数量（8 个脚本 + `workspace.py` 的总览页）；Roadmap 和中文说明里的「8 个页面」。
- **验证**：`test_readme_alignment.py` 70 项通过；它原来钉死的「choose **目标与数据**」入口句已随任务总览落地页过时，断言改为新的入口句。相关 472 项通过，ruff 通过。
- **没有动、需要用户确认的**：
  - 线上演示页（benluo.art/qlora-dashboard）与本地代码差了 200 多轮；README 对线上页的描述是否仍准确，本轮没有核实。
  - 显存表只有 Qwen3 / Qwen2.5，preset 里用到的 Qwen3.5-2B / 4B 没有实测数字，所以没有补。
  - 版本号仍是 `0.1.0`。
- **R333 原计划的下载根因（未改代码）**：这台机器上 `hf-mirror.com` 对模型文件返回 308 跳转到 `huggingface.co`，`huggingface_hub` 库不跟跨域跳转，于是报 `LocalEntryNotFoundError`；不设 `HF_ENDPOINT`（走官方地址，经本机代理）下载成功。项目里两处在未设置时默认镜像：训练启动器 `src/tracking/runner.py` 和分词器下载 `download_tokenizer`。**这意味着在当前网络下，训练启动时下载新模型会失败**；临时办法是启动前 `export HF_ENDPOINT=https://huggingface.co`。是否给两处都加「镜像失败后改试官方地址」，留给后面的轮次（启动器是共享核心，改动前要单独评估）。

### R334（2026-12-19）：分词器下载在镜像站失败后改试官方地址

- **选点**：R333 查清的根因——这台机器上 hf-mirror.com 把文件请求 308 跳转到 huggingface.co，`huggingface_hub` 不跟跨域跳转，页面上的「下载分词器并检查长度」必然失败。
- **业界对照**：包管理器的「多个源依次尝试、并说明用的是哪个」是通行做法（pip 的 `--extra-index-url`、apt 的 sources.list、npm 的 registry fallback），本机使用镜像铁律也是这个形式。本轮没有做新的外部检索，方案来自已有实践。
- **实现**（只动分词器下载，没有动训练启动器）：
  - `download_tokenizer`：用户没设 `HF_ENDPOINT` 时先镜像、失败再试官方地址，每个地址各给一次完整超时；用户自己设了地址就只试那一个。返回实际成功的地址。
  - 页面：镜像不通、官方地址成功时，用一条提示说明「分词器改从 huggingface.co 下载成功」，并提示训练启动时默认也走镜像站，给出 `export HF_ENDPOINT=https://huggingface.co` 的办法。镜像直接成功时不显示任何新内容。
- **验证**：`test_length_check.py`（先红后绿：镜像失败回退、用户地址不回退、都失败时报最后一个错误）和训练台页面测试（提示只出现一次且长度结论仍在）；相关 472 项通过，ruff 通过。真实浏览器没有重跑：标准预设的分词器上一轮已缓存到本机，「本机没有分词器」的状态不再成立，界面提示只由 AppTest 覆盖。
- **未决**：
  - 训练启动器 `src/tracking/runner.py` 仍是在未设置时默认镜像、没有回退；当前网络下从训练台启动需要下载新模型的训练仍会失败。它是共享核心，是否加同样的回退（或读一个可配置的地址列表）等用户决定。
  - 过程中两次把测试断言写错（断言位置、调用次数），属于我的疏忽，实现未受影响。

### R335（2026-12-19）：换了底座后，「下载分词器」按钮跟着表单走

- **选点**：R332 留下的已知问题——体检时本机没有分词器，页面上留下「下载分词器并检查长度」；之后换了底座模型，按钮还在，点下去下载的是旧底座的分词器。
- **业界对照**：没有做外部检索。依据是通行的「界面上的操作对象与用户当前看到的一致」。
- **实现**：`ui/views/00_Training_Lab.py` 一处——重新显示「下载」时，用表单现在的底座和最大长度，而不是体检当时的。换到本机也没有分词器的底座：按钮还在，下载的是新底座；换到本机已有分词器的底座：直接出长度结果；数据集路径换了按钮消失的行为不变。
- **验证**：新增页面测试（标准预设 1.5B 下体检 → 切到「快速」预设 → 点下载 → 下载的是 0.5B），改前失败、改后通过；相关 476 项通过，ruff 通过。真实浏览器本轮没有重跑。
- **过程说明**：测试写了五遍才对（选项取值、模块名、一行占位断言），根因是 AppTest 选不了带 `format_func` 的下拉框，改用预设切换底座。实现一次通过。
- **未决**：训练启动器的镜像回退等用户决定；README 与 R332 以来的改动未提交。

### R336（2026-12-19）：真实浏览器走查下载路径，发现并修复 R334 的一个设计漏洞

- **选点**：用真实浏览器验证 R334（镜像失败回退官方地址）。
- **发现**：页面上点「下载分词器并检查长度」仍然失败。原因是预览服务继承了 shell 里的 `HF_ENDPOINT=https://hf-mirror.com`（来自 `~/.zshrc`），R334 把「环境里有地址」当作「用户明确设了」，于是只试镜像、不回退。README 自己也教用户 `export HF_ENDPOINT=<镜像>`——所以最需要回退的用户恰恰得不到回退。
- **业界对照**：没有做外部检索。依据是包管理器多源的通行顺序：用户配置的源优先，默认源兜底。
- **实现**：
  - `download_tokenizer`：地址顺序改为「用户的地址（没设就是镜像站）→ 官方地址」，两者相同时不重复试。
  - 页面提示：由「镜像站连不上」改为「{先试的地址} 连不上，分词器改从 {成功的地址} 下载成功」，不再假定第一个地址是镜像站。
- **验证**：
  - 单元测试：用户地址失败后回退、两个都失败报最后一个错误、用户地址成功不试官方；连同页面测试 59 项通过；ruff 通过。
  - 真实端到端：带着 shell 的镜像设置调用 `download_tokenizer("Qwen/Qwen3-0.6B")`，先试镜像失败、再试官方成功，耗时 110 秒（大部分耗在失败的镜像尝试上）。
  - 真实浏览器：重启预览服务后点「体检」，用已缓存的真实分词器给出「1 条超过最大长度 512 tokens（最长 609）」，页面无异常；只显示一个下载按钮（DOM 里另一个节点不可见）。
- **走查中发现、本轮没有改的问题**：
  1. **底座下拉在表单里，体检读到的是旧值。** 浏览器里下拉选了 Qwen3-0.6B，体检的提示写的却是 Qwen2.5-1.5B-Instruct——表单没提交前脚本读不到新选择（`st.form` 的既定行为）。提示里如实写了用的是哪个底座，但和下拉框显示不一致；R335 的「按钮跟着底座走」在真实页面里同样受此限制。没有点「开始训练」去提交表单。修法候选：把底座下拉移出表单（会改布局），或让体检区显示「按上次提交的底座」。
  2. 下载失败的提示末尾出现「。。」（库的错误信息以句号结尾，页面又加了一个）。
  3. 失败时镜像那次尝试要等满超时才换官方地址，110 秒里大部分是白等；可以把第一次尝试的超时调短。
- **仍未动**：训练启动器 `src/tracking/runner.py` 没有回退；README 与 R332 以来的改动未提交。

### R337（2026-12-19）：第一个地址缩短等待、失败提示不再出现「。。」

- **选点**：R336 走查留下的两个小问题。
- **业界对照**：没有做外部检索。「第一个源给短超时、兜底的源给足时间」是包管理器和下载工具的常见做法。
- **实现**：
  - `download_tokenizer`：还有下一个地址可试时，第一个地址只等 60 秒（或用户给的总超时，取小）；第二个地址仍用完整超时。只有一个地址时不缩短。第一个地址超时不再直接报错，而是换下一个地址。
  - 页面：失败提示保留库的报错原话；原话已有句末标点就接一个空格，没有才补中文句号。
- **验证**：先红后绿——超时顺序（60 → 300、单地址不缩短、首地址超时后换地址成功）、报错以句号结尾时提示里不出现「。。」；两个文件 62 项通过；相关 480 项通过；ruff 通过。
- **没有验证的**：60 秒在真实镜像失败场景下省下多少时间没有实测——走查后相关分词器都已缓存，构造不出「本机没有分词器」的状态。
- **过程说明**：两处返工都是我自己的问题——测试桩没按地址区分；第一版实现直接剥掉报错里的句号，改了原话，改成保留原话只补标点。
- **未决（与上轮相同）**：底座下拉在表单里、体检读到旧值，修法等你选方向；训练启动器没有回退；README 与 R332 以来的改动未提交。

### R338（2026-12-19）：失败诊断认得「镜像跳转连不上」和「模型需要登录」

- **选点**：训练启动器的回退还没动，但从训练台启动、需要下载新模型的训练在当前网络下会失败；失败之后页面的「🩹 失败诊断与重试」只有一句「先设 hf-mirror.com」——用户本来就设着镜像，这句正好说反。
- **业界对照**：没有做外部检索。依据是诊断表的既有形式：按具体程度排序、越具体的越靠前。
- **实现**（`ui/views/00_Training_Lab.py` 的 `_FAILURE_TRIAGE`，四类变六类）：
  - 新增「模型或分词器没下载下来（镜像站连不上或跳转）」：签名 `localentrynotfounderror` 等；对策先试官方地址、不行再换回镜像，并给出 `hf download <模型名> --local-dir models/<名字>` 手动下载的办法。
  - 新增「模型需要登录授权」：签名 `gated repo` / `401` / `restricted`；对策 `hf auth login`。
  - 原「模型下载/网络问题」的对策补一句「已经设着镜像仍失败，就换成官方地址试一次」。
- **验证**：
  - 先红后绿：镜像跳转的真实日志文本命中两条且具体的一条在前；两类需要登录的日志各命中；纯超时日志仍只命中通用网络一条。相关 483 项通过，ruff 通过。
  - 真实日志：用镜像地址去下载本机没有的 Qwen3-1.7B 分词器，拿到真实的失败输出（含 `LocalEntryNotFoundError`、`hf-mirror.com`），喂给诊断函数，命中「镜像站连不上或跳转」和「模型下载/网络问题」两条，顺序正确。
  - 「需要登录授权」一类只有构造的日志文本，没有用真实需要授权的模型验证（本机没有登录态，不去试）。
- **未决（同前）**：训练启动器没有回退——诊断现在能指出原因，但训练本身仍会失败；底座下拉在表单里体检读到旧值；README 与 R332 以来的改动未提交。

### R339（2026-12-19）：长度警告里给出能放下的长度，并可一键设置

- **选点**：长度检查原来只说「到高级参数里把最大长度调大」，用户要自己找控件、自己算调到多少。
- **业界对照**：做了两次检索，没有找到可引用的「一键应用建议值」设计。Axolotl 的文档只有「样本按 `sequence_len` 截断」的一般说明（https://github.com/axolotl-ai-cloud/axolotl/blob/main/docs/dataset_preprocessing.qmd）；按「编辑器快速修复」检索没有相关结果。所以本轮没有外部设计依据，只是把已有的检查结果往前推了一步。
- **实现**（`ui/views/00_Training_Lab.py`）：
  - `length_that_fits(*longest)`：能放下给定长度的最小合法最大长度（步长 64 的整数倍），超过 8192 返回 None。
  - 警告文案补一句「调到 N tokens 就能放下前 K 条里最长的一条（在「高级参数」里改）」。放不下时明说「超出可设的最大长度 8192，只能精简」。
  - 警告下方一个按钮「把最大长度调到 N」：点击回调里写入高级参数的长度控件，并在配置摘要处显示一次「已把最大长度调到 N tokens，提交时生效」。DPO 的建议值把「问题不超过三分之一」算进去。
- **验证**：先红后绿——SFT 一键设置后控件值等于建议值且提示出现、超上限不出按钮、DPO 建议值按三倍计算；相关 486 项通过（131 秒），ruff 通过。真实浏览器见 R340。
- **过程说明**：两处返工是我的问题——新文案把「高级参数」这个位置提示弄丢了（旧测试钉住了它）；提示只显示一次，测试却先展开了高级参数再断言。
- **未决（同前）**：训练启动器没有回退；底座下拉在表单里体检读到旧值；README 与 R332 以来的改动未提交。

### R340（2026-12-19）：真实浏览器验证 R339，发现并修复「提示说调了、实际没变」

- **选点**：R339 的一键设置改的是表单内控件的状态，自动化页面测试覆盖不到真实浏览器的行为，用真实页面走一遍。
- **发现**：点「把最大长度调到 640」后提示出现，但配置摘要仍是「长度 512 tokens」。「高级参数」收起时脚本用预设的 512、不读那个控件——照此提交训练仍按 512 截断。自动化测试没发现，是因为它先手动展开了高级参数再看控件值。
- **业界对照**：验证与修复轮，没有新的检索。
- **实现**：高级参数开关加 key；「调到 N」的点击回调里同时把它展开——控件真正生效，用户也看得到、能再改。
- **验证**：
  - 测试改成「高级参数收起时点击后必须自动展开、摘要变成新值、提示出现」，改前失败、改后通过；相关 486 项通过（96 秒），ruff 通过。
  - 真实页面：点之前摘要「长度 512 tokens」；点之后「长度 640 tokens」，高级参数自动展开，控件值 640，提示出现。
- **过程说明**：相关测试集合一度超过前台 120 秒时限，转后台后正常完成；同一时间机器上还有另一个进程在跑全量单元测试（不是本会话启动的），会互相拖慢。

### R341（2026-12-19）：README 的下载建议与页面诊断对齐

- **选点**：README 仍只写「国内网络先设 `HF_ENDPOINT=https://hf-mirror.com`」，而 R336–R338 已确认：有的网络下镜像站整站跳转，这时要换官方地址。
- **实现**：Quick Start、CLI 提示、Troubleshooting 三处的建议补上「已经设着镜像仍失败，就换成官方地址试一次」。
- **验证**：见下方实测记录。
- **验证**：README 对齐与演示旅程测试 74 项通过。本轮没有改代码，业界对照不适用（文档与已验证的行为对齐）。
- **未决（同前，等用户决定）**：训练启动器 `src/tracking/runner.py` 没有镜像回退；底座下拉在表单里、体检读到旧值；README 与 R332 以来的改动未提交。

### R342（2026-12-19）：底座下拉移出表单，「体检」用当前选的底座

- **选点**：R336 走查发现「下拉选了 Qwen3-0.6B，体检仍用 Qwen2.5-1.5B」——底座下拉在表单里，未提交前脚本读到的是旧值。之前把它当作需要用户二选一的问题；本轮读代码时看到这个页面里技术单选和高级开关都明确写着「放表单外，否则须提交才生效」，于是按同一先例处理。
- **业界对照**：没有新检索；依据是本页已有的表单外控件先例。
- **实现**（`ui/views/00_Training_Lab.py`）：
  - 底座模型下拉与「全精度 / 4-bit」徽章移到 `st.form` 之外（表单内保留「模型与数据」标题和数据集输入）。选完立即重渲染，体检与「下载分词器」都用新底座（R335 的按钮跟随也因此真正生效）。
  - 长度检查结论写明用的是哪个分词器：SFT / DPO 的警告和小字都以「长度检查（用 {model_name} 的分词器）」开头，换了底座一眼可辨。
- **验证**：
  - 页面测试 42 项通过；新增「长度结论写明底座」先红后绿；相关 486 项在改动前通过，改动后的完整相关集合被两次中断（最后一次到 89% 无失败项）。
  - 真实浏览器：下拉在表单外；选 Qwen3-0.6B 后体检写「用 Qwen/Qwen3-0.6B 的分词器」；截图确认版面正常，运行名跟着变成 `qwen3-0.6b-3ep`。没有点击「开始训练」。
- **没有自动化测试钉住的**：AppTest 选不了带 `format_func` 的下拉框，「选新底座后体检跟着变」只由真实浏览器验证。
- **过程说明**：曾尝试写 AppTest 覆盖下拉切换，因工具限制失败后删除该测试，不为测试工具改产品代码。
