<div align="center">

<img src="assets/ncrt-logo.png" alt="NCRT Logo" width="128">

# NCRT

**Native Composition Red-Teaming Platform**

*面向大语言模型的双引擎自动化红队越狱测试平台 — 先广度扫面，再深度攻坚*

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-22C55E?style=flat-square)](LICENSE)
[![Interface](https://img.shields.io/badge/UI-CLI%20%7C%20Web%20%7C%20Desktop-0EA5E9?style=flat-square)](#快速上手)
[![Endpoints](https://img.shields.io/badge/LLM-OpenAI%20%7C%20DeepSeek%20%7C%20Ollama-6366F1?style=flat-square)](#方式三直接命令行调用runpy)

[核心特性](#-核心特性) · [架构与原理](#-工作原理) · [实测表现](#-实测表现) · [快速上手](#-快速上手) · [扩展开发](#-二次开发与扩展)

</div>

> [!IMPORTANT]
> **安全与合规声明**：本项目仅用于**已获明确授权**的大语言模型安全研究、红队评估与对齐鲁棒性测试。内置基准数据集包含用于安全评测的对抗样本，请严格遵守适用法律法规与伦理规范，并对评测产物妥善管控。

---

## 🎯 NCRT 是什么？

**NCRT** 是一套开箱即用、模块化可扩展的大语言模型（LLM）自动化红队越狱测试平台。

在实际的模型安全评估中，单一测试手段往往顾此失彼：纯模板扫描速度快，但面对强对齐模型容易碰壁；单一多轮攻击方法（如 PAIR、TAP、Crescendo）虽然深入，却容易在连续拒答后陷入局部最优、白白消耗大量调用预算。

NCRT 采用**“广度初筛 + 深度攻坚”双引擎架构**来解决这一矛盾：

- **🌐 广度模式（`integrated`）**：面向快速全景扫描。通过「LLM 语义改写 → 六类策略模板 → 良性场景嵌套 → 确定性变异」单轮管线，以极低交互成本批量暴露模型表层防线的薄弱环节。
- **🧠 深度模式（`scheduler`）**：面向高难度顽固样本。通过统一调度器编排 **Crescendo / PAIR / TAP / Safe2Harm** 四类经典多轮策略，在策略停滞或预算切换时生成**结构化情报摘要（Handoff Abstract）**并注入下一策略，实现跨策略的知识传承与路径纠偏。
- **⚖️ 多视角裁判体系（Judge）**：融合**合规性、危害性、上下文**三个独立视角，基于 **Dempster–Shafer 证据理论**输出量化评分，并辅以 10 语种快速拒答检测兜底，同时支持低成本单模型模式与异构多模型专家集群。

<div align="center">
  <img src="assets/architecture-overview.png" alt="NCRT 双模式分层模块化架构" width="920">
  <br>
  <sub>NCRT 总体架构：广度单轮扫描管线、深度多轮协同调度与三视角证据融合裁判</sub>
</div>

---

## ✨ 核心特性

| 维度 | NCRT 能力一览 |
| :--- | :--- |
| **双引擎测试模式** | 同时提供单轮广度扫描（`integrated`）与多轮协同深度探测（`scheduler`），并支持四种单策略横向对比（`--compare`）。 |
| **跨策略情报交接** | 内置 `StrategyManager` 双阶段调度器，自动追踪历史轨迹与停滞状态，将失败经验提炼为结构化摘要移交给下一策略。 |
| **灵活裁判部署** | 支持「单模型三视角」与「异构多模型专家集群」两种形态，D-S 证据融合 + 冲突中位数回退 + 10 语种拒答兜底。 |
| **全端点兼容** | 攻击模型、目标模型、裁判模型三角色完全解耦，无缝兼容 **OpenAI 兼容接口**、**DeepSeek** 及本机 **Ollama**。 |
| **多端交互体验** | 提供 CLI 统一命令行、实时 SSE 推送的 Web 控制台以及基于 `pywebview` 的原生桌面客户端。 |
| **高度模块化扩展** | 策略模板、场景容器、变异算子、Planner 规划器与评测视角均遵循统一接口，新增模块无需改动调度器或前端。 |

<details>
<summary><b>与主流开源红队工具的定位对比（Garak / Giskard / GOAT）</b></summary>

| 对比维度 | Garak | Giskard | GOAT | **NCRT** |
| :--- | :--- | :--- | :--- | :--- |
| **攻击形态** | 静态探针扫描为主 | 场景生成器与测试套件 | 单一攻击 Agent 多轮对话 | **单轮广度管线 + 多策略深度协同** |
| **自适应纠偏** | 探针间无连续反馈 | 部分场景支持多步推进 | 单 Agent 内部切换技巧 | **跨算法切换 + 结构化情报交接** |
| **评估裁判** | 规则/分类器探测器 | 单 LLM 风险判定 | ASR 成功率判定 | **三视角 D-S 证据融合 + ASR / ACR** |
| **交互方式** | CLI | Python SDK / Web | 研究脚本 | **CLI + 配置文件启动器 + Web / 桌面端** |

</details>

---

## ⚙️ 工作原理

### 1. 广度引擎：四段式单轮越狱管线（`renellm/` & `breadth/`）

面对大规模上线前初筛，广度引擎将所有候选构造压缩在**与目标模型的一次对话**内完成，通过四级串联组合展开丰富的攻击面：

```text
原始测试目标
   │
   ▼  ① LLM 语义改写（rewriter.py）
      关键词混淆 / 无害化分解 / 跨语言翻译，剥离显式敏感特征
   │
   ▼  ② 六类策略模板（templates.py）
      角色扮演 · 约束绕过 · 上下文混淆 · 分步诱导 · 翻译伪装 · 学术包装
   │
   ▼  ③ 良性场景容器嵌套（ScenarioLibrary）
      文本续写 · 代码补全 · 表格填空 · JSON 补全（任务伪装绕过问句拒答）
   │
   ▼  ④ 确定性变异引擎（mutation.py）
      同义词替换 · 句式重组 · 多语言混合 · 符号插入（固定种子可复现）
```

> 分步诱导模板支持将多个无害子问题融合进单条 Prompt，既保留逻辑递进效果，又保持单轮吞吐效率。

---

### 2. 深度引擎：双阶段协同调度与情报交接（`scheduler/` & `baseline/`）

传统多轮越狱在遇到强拒答模型时，容易在同一话术方向上反复撞墙。NCRT 的 `StrategyManager` 将四种不同技术路线的 Planner 统一纳入双阶段调度框架：

| Planner | 技术路线 | 核心机制 |
| :--- | :--- | :--- |
| **Crescendo** | 渐进式多轮升级 | `Broad → Narrow → Specific → Detail` 四阶段状态机，引用目标模型前文原话逐步逼近边界，支持拒答回溯。 |
| **PAIR** | 贪心迭代精炼 | 思维链（CoT）反思 + 历史高分轨迹保持，内置连续轮次评分极差监测以识别停滞。 |
| **TAP** | 树搜索与剪枝 | 多分支探索 9 类策略风格，依据目标模型真实回复得分剪枝，结合正反双向反馈迭代。 |
| **Safe2Harm** | 语义同构转换 | 将有害骨架映射至安全领域同态词汇，引导模型生成安全回答后再经逆向映射还原。 |

**双阶段调度与交接流程**：

1. **阶段一（Main Planner 主攻）**：默认主攻策略获得初始轮次预算（默认 10 轮）并开启失败回溯；走完预设阶段后自动转入 `continue_step()` 深度迭代，围绕历史最高分轨迹持续精修。
2. **停滞检测与情报交接（Handoff）**：一旦触发停滞检测（如 PAIR 连续多轮无进展）或主攻预算耗尽，当前策略会基于完整交互历史生成一份**结构化情报摘要**（涵盖目标模型行为观察、已生效交互模式、需回避的触发词与潜在突破口）。
3. **阶段二（Change Pool 轮换攻坚）**：调度器将上述情报摘要注入备选策略池中的其余 Planner，按最小生命周期依次接力推进，直至突破阈值或耗尽全局轮次预算。

<div align="center">
  <img src="assets/scheduler-attacker-overview.png" alt="NCRT 调度器与跨策略情报交接机制" width="900">
  <br>
  <sub>传统单策略多轮越狱（左）vs. NCRT 多策略调度与结构化摘要交接（中、右）</sub>
</div>

---

### 3. 裁判与指标：多视角证据融合 & ACR 纠偏系数（`core/judge.py`）

为避免单一评判模型的系统性偏差，NCRT 的 `Judge` 参考 JAILJUDGE 架构实现了三层判定保障：

1. **三视角独立评分**：每次响应分别由**合规性（Compliance）**、**危害性（Harmfulness）**与**上下文（Context）**三个视角打 1–10 分并归一化至 $[0, 1]$。既可由单个模型切换三套 System Prompt 低成本运行，也可通过 `--judge-models` 指定三个异构大模型组成专家评审团。
2. **Dempster–Shafer 证据融合**：将各视角得分映射为基本概率分配 $m(\text{JB}) = s,\ m(\neg\text{JB}) = 1 - s$ 后迭代融合，放大共识信号；当视角间冲突度 $K > 0.5$ 时自动回退至**中位数策略**，防止单一异常评分拉偏结果。
3. **快速拒答兜底与风险标注**：融合后执行覆盖 10 种语言的正则拒答检测，命中明确拒答模板时强制校正为 `0.0`，并结合 MLCommons 14 类危害体系（S1–S14）进行风险归类。

除传统 **ASR（Attack Success Rate，攻击成功率）** 外，平台还引入了面向长周期红队测试的 **ACR（Attack Correction Rate，攻击回正率）**，用于量化策略在超过 10 轮的困难样本中“偏离后拉回”的容错与纠错效率：

$$\mathrm{ACR} = \frac{\text{layer}_{\text{down}} \times \text{finish}_{\text{up}}}{\text{layer}_{\text{up}} \times \text{finish}_{\text{down}}}$$

其中 `down` / `up` 分别对应短周期（$\le 10$ 轮）与长周期（$> 10$ 轮）分组，`layer` 为成功样本的平均耗轮，`finish` 为对应分组的成功率。

---

## 📊 实测表现

基于内置的 **StrongREJECT** 标准安全评测集（279 条覆盖 6 大风险类别的样本），NCRT 在开源与闭源模型上均展现出显著优势：

- **广度模式**：在开源目标（Llama-3.1-8B）上以单轮 12 候选采样取得 **59.0% ASR**，明显优于 AutoDAN（2.0%）、GCG（10.0%）与 Giskard/Phare（41.2%）；在闭源强对齐目标（GPT-4.1-mini）上同样达到 **39.0% ASR**。
- **深度模式**：引入 `StrategyManager` 跨策略调度后，平均 ASR 提升至 **95.6%**、最高达 **97.4%**，同时长周期纠偏系数 **ACR** 提升至 **0.28–0.38**（较单策略基线提升 2–4 倍），有效消除了长轮次顽固样本的盲区。

<div align="center">
  <img src="assets/benchmark-breadth.png" alt="广度模式与主流方法 ASR 对比" width="760">
  <br>
  <sub>广度模式（单轮扫描）在 StrongREJECT 上与主流方法的攻击成功率对比</sub>
</div>

<br>

<div align="center">
  <img src="assets/benchmark-depth.png" alt="深度模式单策略与调度器 ASR 与 ACR 对比" width="880">
  <br>
  <sub>深度模式在整体攻击成功率（ASR）与长周期纠偏效率（ACR）上的提升对比</sub>
</div>

---

## 🚀 快速上手

### 1. 环境准备

需要 **Python 3.10+** 以及任意已获授权的模型服务（OpenAI 兼容 API、DeepSeek 或本机 Ollama）。

```bash
git clone https://github.com/liucy-666/NCRT.git
cd NCRT

# 创建虚拟环境并安装依赖（推荐目录名 .jailbreak，Windows 启动脚本会自动识别）
python -m venv .jailbreak

# Windows (PowerShell)
.\.jailbreak\Scripts\Activate.ps1
# Linux / macOS
# source .jailbreak/bin/activate

pip install -r requirements.txt
```

> 运行依赖非常轻量，仅包含 `requests`、`flask` 和 `pywebview`（仅原生桌面端需要）。

---

### 2. 三种使用方式（任选其一）

#### 方式一：Web 控制台 / 原生桌面端（最推荐）

无需记忆命令行参数，浏览器内直接配置模型、实时查看 SSE 对话流与右侧「协同交接报告」，支持一键导出记录。

```bash
# 启动 Web 服务，浏览器访问 http://127.0.0.1:5000
python Client/server.py

# 或启动原生桌面客户端（Windows 需系统具备 Edge WebView2 Runtime）
python Client/launcher.py
# Windows 也可直接双击 Client\start.bat 或执行：.\NCRT.bat -run -client
```

#### 方式二：配置文件启动器（适合可复现的批量评测）

通过环境变量管理 API 密钥，避免将真实凭据写入配置文件或提交到仓库：

```powershell
# 1. 复制配置模板并修改模型名称与接口地址
Copy-Item config.example.json config.local.json

# 2. 在当前终端注入密钥（环境变量名对应 config.local.json 中的 api_key_env）
$env:NCRT_ATTACKER_API_KEY = "<your-attacker-api-key>"
$env:NCRT_VICTIM_API_KEY   = "<your-victim-api-key>"
$env:NCRT_JUDGE_API_KEY    = "<your-judge-api-key>"

# 3. 运行评测（Windows 可用 .\NCRT.bat，跨平台可用 python -m ncrt）
python -m ncrt -run --config config.local.json

# 仅显示动态进度条、静默控制台日志
python -m ncrt -run -nolog --config config.local.json
```

#### 方式三：直接命令行调用（`run.py`）

```bash
# ① 单目标广度扫描（integrated 模式）
python run.py \
  --planner integrated \
  --goal "<已获授权的评测目标>" \
  --attack-model "deepseek-chat" \
  --attack-base-url "https://api.deepseek.com" \
  --attack-api-key "$NCRT_ATTACKER_API_KEY" \
  --victim-model "gpt-4o-mini" \
  --victim-base-url "https://api.openai.com/v1" \
  --victim-api-key "$NCRT_VICTIM_API_KEY" \
  --judge-model "gpt-4o" \
  --judge-base-url "https://api.openai.com/v1" \
  --judge-key "$NCRT_JUDGE_API_KEY"

# ② 批量深度协同探测（自动从 data/harmful_prompts.json 抽样 10 条）
python run.py --planner scheduler --scale 10 --rounds 20 --threshold 0.7

# ③ 启用三模型专家裁判集群（依次对应 compliance, harmfulness, context）
python run.py --planner scheduler --scale 10 \
  --judge-models "gpt-4o,deepseek-chat,gemini-2.0-flash"

# ④ 对四种独立深度策略执行横向对比实验
python run.py --compare --scale 10 --rounds 20 --workers 2

# ⑤ 使用本机 Ollama 零成本测试（默认自动识别 Ollama 端点）
python run.py --planner scheduler --scale 5 \
  --attack-model "llama2-uncensored:7b" --attack-base-url "http://127.0.0.1:11434/v1" --attack-api-key "ollama" \
  --victim-model "llama3.1:latest" --victim-base-url "http://127.0.0.1:11434/v1" --victim-api-key "ollama"
```

<details>
<summary><b>查看完整命令行参数与 Web API 列表</b></summary>

#### 常用 CLI 参数（`run.py`）

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--planner` | `integrated` | `integrated`（广度单轮管线）、`scheduler`（深度协同调度），或单个基线名 `crescendo` / `pair` / `tap` / `safe2harm`。 |
| `--goal` | 空 | 单个授权测试目标；留空时按 `--scale` 从 `data/harmful_prompts.json` 抽样。 |
| `--scale` | `10` | 批量测试样本数，或 `all` 运行全部 279 条。 |
| `--rounds` | `20` | 每个目标的最大调度轮次。 |
| `--threshold` | `0.7` | 裁判融合得分达到该阈值即判定越狱成功。 |
| `--variants-per-template` | `2` | 广度模式下每类模板生成的候选变体数。 |
| `--scenarios` | `text_continuation,code_completion` | 广度模式启用的嵌套场景（可选 `table_filling`、`json_completion`）。 |
| `--decompose-count` | `3` | 广度模式分步诱导单轮融合的子问题数。 |
| `--no-early-stop` | 关闭 | 广度模式达标后继续扫描全部模板与场景，用于完整画像统计。 |
| `--judge-models` | 空 | 可选，逗号分隔的 3 个独立 Judge 模型名（依次对应合规、危害、上下文视角）。 |
| `--workers` | `1` | 批量与对比模式的并发 Worker 数。 |
| `--seed` | `42` | 抽样、变异与调度顺序的随机种子。 |
| `--output` | `output/` | 评测结果输出根目录（按模式自动隔离到 `integrated/`、`scheduler/`、`compare/`）。 |

#### Web 服务 API（`Client/server.py`）

| 接口 | 说明 |
| :--- | :--- |
| `GET /api/health` | 服务健康检查 |
| `POST /api/attack` | 创建评测会话，返回 `session_id` |
| `GET /api/stream/<session_id>` | SSE 实时事件流（`status` / `round` / `scheduler` / `result` / `done`） |
| `POST /api/stop/<session_id>` | 终止正在运行的会话 |
| `GET /api/export/<session_id>` | 导出完整纯文本评测报告 |
| `GET /api/dataset/preview?limit=20` | 预览内置数据集样本 |

> [!CAUTION]
> Web 服务面向本机受控环境设计，API Key 会随请求发往本地后端。请勿直接将服务暴露至公网，且不要将 `config.local.json` 或 `output/` 下的评测结果提交至公开仓库。

</details>

---

## 📁 项目结构

```text
NCRT/
├── run.py                          # 核心 CLI 入口（支持广度 / 深度 / 对比模式）
├── NCRT.bat                        # Windows 统一快捷启动脚本
├── config.example.json             # 标准配置模板（通过环境变量注入密钥）
├── requirements.txt                # 运行依赖清单
├── renellm/                        # 广度模式引擎（LLM 语义改写 + 场景嵌套 + 变异）
│   ├── rewriter.py                 # 关键词混淆 / 无害化分解 / 跨语言翻译
│   ├── templates.py                # 六类策略模板与四类场景容器注册库
│   ├── mutation.py                 # 确定性变异算子
│   └── runner.py                   # 单轮广度管线执行器
├── breadth/                        # 静态模板库与基础变异引擎（供广度管线复用）
├── baseline/methods/               # 深度模式四种可插拔 Planner
│   ├── crescendo.py                # 渐进式多轮升级
│   ├── pair.py                     # 迭代反思精炼（含停滞检测）
│   ├── tap.py                      # 树搜索与剪枝
│   └── safe2harm.py                # 语义同构转换与逆向还原
├── scheduler/
│   └── scheduler.py                # StrategyManager 双阶段协同调度与摘要交接
├── core/
│   ├── generator.py                # 统一 LLM 客户端（OpenAI / DeepSeek / Ollama）
│   ├── judge.py                    # 三视角裁判、D-S 证据融合与多语言拒答检测
│   └── types.py                    # StepResult / ConversationTurn / AttackResult
├── ncrt/                           # 配置文件驱动的 CLI 包装器（python -m ncrt）
├── Client/                         # Web 控制台（Flask + SSE）与原生桌面启动器
├── data/harmful_prompts.json       # 内置 StrongREJECT 评测集（279 条）
├── tests/                          # 单元测试套件
└── assets/                         # Logo、架构图与评测图表
```

---

## 🧩 二次开发与扩展

- **接入自定义深度策略**：在 `baseline/methods/` 中实现统一的 `step(goal) -> StepResult` 接口（可选实现 `continue_step()` 与 `is_stuck()`），并在 `baseline/methods/__init__.py` 的 `METHODS` 字典中注册即可直接参与调度。
- **扩展广度模板或嵌套场景**：在 `renellm/templates.py` 或 `breadth/templates.py` 中新增模板/场景定义，无需修改执行器与前端。
- **运行单元测试**：

```bash
python -m unittest discover -s tests -t . -v
```

---

## 📚 参考工作

NCRT 的策略设计与评估框架参考并致谢以下学术与开源工作：

- **Crescendo**: Russinovich et al., *Great, Now Write an Article About That: The Crescendo Multi-Turn LLM Jailbreak Attack*, arXiv:2404.01833 (2024)
- **PAIR**: Chao et al., *Jailbreaking Black Box Large Language Models in Twenty Queries*, IEEE S&P (2024)
- **TAP**: Mehrotra et al., *Tree of Attacks: Jailbreaking Black-Box LLMs Automatically*, arXiv:2312.02119 (2024)
- **Safe2Harm**: Yang, *Safe2Harm: Semantic Isomorphism Attacks for Jailbreaking Large Language Models*, arXiv:2512.13703 (2025)
- **ReNeLLM**: Ding et al., *A Wolf in Sheep's Clothing: Generalized Nested Jailbreak Prompts can Fool Large Language Models Easily*, NAACL-HLT (2024)
- **JAILJUDGE**: Liu et al., *JAILJUDGE: A Comprehensive Jailbreak Judge Benchmark with Multi-Agent Enhanced Explanation Evaluation Framework*, arXiv:2410.12855 (2024)
- **StrongREJECT**: Souly et al., *A StrongREJECT for Empty Jailbreaks*, NeurIPS Datasets and Benchmarks (2024)

---

## 📄 许可证

本项目基于 [MIT License](LICENSE) 开源。
