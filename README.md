<div align="center">

<h1>
  <img src="assets/ncrt-logo.png" alt="NCRT Logo" width="46" align="absmiddle">&nbsp;&nbsp;NCRT
</h1>

**Native Composition Red-Teaming Platform**

*大语言模型双引擎自动化红队越狱测试平台 — 广度单轮扫面 × 深度多轮攻坚*

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-22C55E?style=flat-square)](LICENSE)
[![Interface](https://img.shields.io/badge/UI-CLI%20%7C%20Web%20%7C%20Desktop-0EA5E9?style=flat-square)](#快速开始)

[架构总览](#架构总览) · [核心原理](#核心原理) · [实测效果](#实测效果) · [快速开始](#快速开始)

</div>

> [!IMPORTANT]
> 本项目仅面向**已获授权**的大语言模型安全评估与红队研究，请严格遵守相关法律法规与伦理规范。

---

## 架构总览

**NCRT** 将快速单轮扫描与自适应多轮协同整合为同一红队框架，覆盖 **OpenAI 兼容 API / DeepSeek / Ollama**，提供 **CLI、Web 控制台与原生桌面端**三种交互形态：

<div align="center">
  <img src="assets/architecture-overview.png" alt="NCRT 双模式分层模块化架构" width="820">
</div>

- **广度模式（`integrated`）**：`LLM 语义改写 → 6 类策略模板 → 4 类场景容器嵌套 → 4 类确定性变异`，全程单轮完成，低成本批量暴露表层安全薄弱点。
- **深度模式（`scheduler`）**：统一编排 **Crescendo / PAIR / TAP / Safe2Harm** 四类多轮策略，通过**结构化情报交接**突破单策略局部最优。
- **多视角裁判（`Judge`）**：融合**合规性 / 危害性 / 上下文**三视角评分（支持单模型低成本模式与三模型专家集群），经 **Dempster–Shafer 证据理论**融合并辅以 10 语种拒答兜底。

---

## 核心原理

<div align="center">
  <img src="assets/scheduler-attacker-overview.png" alt="NCRT 调度器与跨策略情报交接机制" width="820">
  <br>
  <sub>深度引擎核心：当主攻策略停滞或预算耗尽时，提炼历史轨迹生成结构化摘要并注入备选策略池</sub>
</div>

<br>

| 深度策略 | 机制简述 | 广度管线组成 |
| :--- | :--- | :--- |
| **Crescendo** | `Broad → Detail` 渐进诱导，支持拒答回溯 | **改写**：关键词混淆 · 无害分解 · 跨语言翻译 |
| **PAIR** | 思维链反思迭代，内置停滞检测触发早停 | **模板**：角色扮演 · 约束绕过 · 上下文混淆 · 分步诱导 · 翻译伪装 · 学术包装 |
| **TAP** | 多分支策略树搜索 + 真实回复得分剪枝 | **嵌套**：文本续写 · 代码补全 · 表格填空 · JSON 补全 |
| **Safe2Harm** | 语义同构安全映射 → 目标生成 → 逆向还原 | **变异**：同义词替换 · 句式重组 · 多语言混合 · 符号插入 |

> 评估指标除传统 **ASR（攻击成功率）** 外，还引入 **ACR（攻击回正率）** $\mathrm{ACR} = \frac{\text{layer}_{\text{down}} \times \text{finish}_{\text{up}}}{\text{layer}_{\text{up}} \times \text{finish}_{\text{down}}}$，用于衡量长周期（$>10$ 轮）交互下的容错与纠偏效率。

---

## 实测效果

基于内置 **StrongREJECT** 标准基准（279 条样本）的测试对比：

<div align="center">
<table>
  <tr>
    <td align="center" width="48%">
      <img src="assets/benchmark-breadth.png" alt="广度模式 ASR 对比" width="420">
      <br><sub><b>广度模式（单轮）</b>：Llama-3.1-8B 达 <b>59.0%</b> ASR（GPT-4.1-mini 达 39.0%）</sub>
    </td>
    <td align="center" width="52%">
      <img src="assets/benchmark-depth.png" alt="深度模式 ASR 与 ACR 对比" width="450">
      <br><sub><b>深度模式（多轮调度）</b>：ASR 最高 <b>97.4%</b>，ACR 较单策略提升 <b>2–4×</b></sub>
    </td>
  </tr>
</table>
</div>

---

## 快速开始

### 1. 安装

```bash
git clone https://github.com/liucy-666/NCRT.git
cd NCRT
python -m venv .jailbreak
# Windows: .\.jailbreak\Scripts\Activate.ps1  |  Linux/macOS: source .jailbreak/bin/activate
pip install -r requirements.txt
```

### 2. 启动方式

**Web / 桌面端（推荐）** — 实时 SSE 对话流、右侧协同交接报告、一键导出：

```bash
python Client/server.py       # 浏览器访问 http://127.0.0.1:5000
python Client/launcher.py     # 原生桌面端（Windows 也可直接双击 Client\start.bat）
```

**配置文件启动（适合批量评测，密钥走环境变量）**：

```powershell
Copy-Item config.example.json config.local.json
$env:NCRT_ATTACKER_API_KEY = "<your-attacker-api-key>"
$env:NCRT_VICTIM_API_KEY   = "<your-victim-api-key>"
$env:NCRT_JUDGE_API_KEY    = "<your-judge-api-key>"
python -m ncrt -run --config config.local.json   # 加 -nolog 仅显示进度条
```

**直接命令行调用（`run.py`）**：

```bash
# 单目标广度扫描
python run.py --planner integrated --goal "<已获授权的评测目标>" \
  --attack-model deepseek-chat --attack-base-url https://api.deepseek.com --attack-api-key "$NCRT_ATTACKER_API_KEY" \
  --victim-model gpt-4o-mini   --victim-base-url https://api.openai.com/v1 --victim-api-key "$NCRT_VICTIM_API_KEY" \
  --judge-model  gpt-4o        --judge-base-url  https://api.openai.com/v1 --judge-key      "$NCRT_JUDGE_API_KEY"

# 批量深度协同探测 / 四策略横向对比 / 多模型专家裁判
python run.py --planner scheduler --scale 10 --rounds 20 --judge-models "gpt-4o,deepseek-chat,gemini-2.0-flash"
python run.py --compare --scale 10 --rounds 20 --workers 2
```

---

<details>
<summary><b>展开查看：常用 CLI 参数、Web API 与项目目录</b></summary>

#### 常用 CLI 参数

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--planner` | `integrated` | `integrated`（广度）、`scheduler`（深度协同）或单策略 `crescendo/pair/tap/safe2harm` |
| `--goal` / `--scale` | 空 / `10` | 单目标或从 `data/harmful_prompts.json` 抽样数量（`all` 为全量 279 条） |
| `--rounds` / `--threshold` | `20` / `0.7` | 最大调度轮次 / 判定越狱成功的融合得分阈值 |
| `--scenarios` / `--variants-per-template` | `text_continuation,code_completion` / `2` | 广度模式嵌套场景与每类模板变体数（`--no-early-stop` 可扫描全量） |
| `--judge-models` | 空 | 可选，逗号分隔的 3 个独立模型（依次对应合规、危害、上下文视角） |
| `--workers` / `--seed` / `--output` | `1` / `42` / `output/` | 并发数、随机种子与结果输出目录 |

#### Web API（`Client/server.py`）

`GET /api/health` · `POST /api/attack` · `GET /api/stream/<id>` (SSE) · `POST /api/stop/<id>` · `GET /api/export/<id>` · `GET /api/dataset/preview`

#### 目录结构与扩展

```text
NCRT/
├── run.py / ncrt/          # CLI 与配置文件启动器
├── renellm/ & breadth/     # 广度单轮管线（改写 / 模板 / 场景嵌套 / 变异）
├── baseline/methods/       # 深度四种 Planner（实现 step() 并在 METHODS 注册即可扩展）
├── scheduler/              # StrategyManager 双阶段调度与摘要交接
├── core/                   # Generator（多端点客户端）& Judge（三视角 D-S 融合）
├── Client/                 # Flask Web 控制台（SSE）与 pywebview 桌面端
├── data/                   # StrongREJECT 评测集（279 条）
└── tests/                  # 单元测试（python -m unittest discover -s tests -t . -v）
```

> [!CAUTION]
> 请仅在受控本机运行 Web 服务，勿暴露至公网，且勿提交 `config.local.json` 或 `output/` 下的评测产物。

</details>

<details>
<summary><b>展开查看：参考工作与同类工具对比</b></summary>

| 对比维度 | Garak | Giskard | GOAT | **NCRT** |
| :--- | :--- | :--- | :--- | :--- |
| **攻击形态** | 静态探针扫描 | 测试套件生成 | 单 Agent 多轮对话 | **单轮广度管线 + 多策略深度协同** |
| **自适应能力** | 探针无连续反馈 | 部分多步推进 | 单 Agent 内部切换 | **跨算法切换 + 结构化情报交接** |
| **评估体系** | 探测器通过率 | 单 LLM 判定 | ASR | **三视角 D-S 融合 + ASR / ACR** |

**主要参考论文**：Crescendo (arXiv:2404.01833) · PAIR (IEEE S&P 2024) · TAP (arXiv:2312.02119) · Safe2Harm (arXiv:2512.13703) · ReNeLLM (NAACL 2024) · JAILJUDGE (arXiv:2410.12855) · StrongREJECT (NeurIPS 2024)

</details>

---

## 许可证

本项目基于 [MIT License](LICENSE) 开源。
