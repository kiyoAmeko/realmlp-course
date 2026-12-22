# RealMLP 表格分类复现

基于 NeurIPS 2024 的 *Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data*，验证表 D.5 的两行三列。研究问题是默认配置下，RealMLP-TD 在两种输入类型上的平均分类错误率是否低于 MLP-D 与 CatBoost-TD。工程另含标签平滑、资源开销、训练集规模、训练随机性及数值预处理诊断。

**先读** [复现卡](REPRODUCTION.md) · [数据卡](data/README.md) · [预登记方案](docs/protocol.md) · [与论文的差异](docs/differences.md) · [本地验收](docs/qa/README.md) · [贡献与 AI 辅助说明](DECLARATION.md)

## 先查结果，不运行代码

压缩包中 results/tables/main.csv 给出六项原文值、本地均值、样本标准差和差值。results/figures 有六幅 PNG 和对应矢量 PDF。run_index.csv 的 source 指向每项实验实际使用的记录。错误率越低越好。run_index 的 error 是 0 到 1 的比例，main 的 mean、sd 为百分比、百分点。

**重要**　mfeat 是 mfeat-factors 的本地简称。对它的普通 MLP，汇总器优先读取 results/strict/raw。results/raw 内同名数值 MLP 为上游行为对照，不可把两个版本混在一起求平均。D1、冒烟和独立重训同样不计入主表。命令默认不反序列化模型。

## 方法概述

流程为：冻结数据与 10 组配对划分 → 三个模型在同一训练/验证/测试划分上按各自官方默认预算训练 → 仅用验证集选轮 → 在测试集一次推理 → 独立审计重建划分、重算指标 → 汇总配对差、消融、资源与扩展图。`car` 为 6 个类别特征、4 类，`mfeat` 为 216 个数值特征、10 类；`mfeat` 的 6 对同特征行按组约束，随机划分做同类交换。RealMLP-TD、MLP-D 与 CatBoost-TD 均通过 PyTabKit 1.0.0 的 sklearn 接口调用，数值 MLP 用 `strict.py` 只在训练集拟合分位数变换并固定噪声。扩展 E5 在训练池内按类嵌套抽样，验证集和测试集保持不变。

## 安装和首次运行

在解压目录的 RealMLP 根目录打开终端。推荐 Linux x86-64、Python 3.12、CPU、至少 8 GiB 内存及约 6 GiB 空闲磁盘。实际验证环境为 Python 3.12.16，9 个逻辑核和约 9.7 GiB 内存。无需 CUDA、API 密钥或付费服务。锁文件面向本次 CPU 组合，Windows 用户优先使用 WSL2。第一次安装需要联网，依赖中也含上游引入但本实验没有训练的 XGBoost 与 LightGBM。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1+cpu
python -m pip install -r requirements.txt
python -m pip install --no-deps --no-build-isolation -e .
python -m pip check
python -m realmlp_course data --download
python -m realmlp_course train --id E2_car_real_s00_r42_p100_e10 --out work/one
python -m realmlp_course audit --id E2_car_real_s00_r42_p100_e10 --out work/one
```

也可使用 uv，独立重装验证用它创建虚拟环境并按 requirements.txt 装入相同的 CPU 包。在根目录执行下列命令后，以 .venv/bin/python 为解释器。若当前系统由其他工具管理，继续使用隔离环境。

```bash
uv venv --python 3.12 .venv
uv pip install --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
uv pip install --no-deps --no-build-isolation -e .
source .venv/bin/activate
```

第一条关键实验运行完整 256 轮。示例输出在 work/one/raw/E2_car_real_s00_r42_p100_e10/try_01，原运行在 345 条测试记录中错 6 条。软件版本、CPU 或线程设置变化可能导致数值偏差。需要小规模运行时，用下列 E0 跑同一通路。

## 常用命令

```bash
python scripts/verify_package.py
python -m realmlp_course plan
python -m realmlp_course data --download --uci
python scripts/run_study.py --smoke-only --workers 2 --out work/smoke
python scripts/run_study.py --workers 4 --out work/study
python -m realmlp_course audit --out results
python -m realmlp_course report --out work/study
python -m realmlp_course plot --out work/study
python scripts/compare_repeats.py --reference results --repeat results/clean
ruff check .
ruff format --check .
python -m pytest -q
```

- verify_package 仅需 Python 标准库，在初次解压后执行，读取 SHA256SUMS，不加载模型。保存结果后若主动更新包内文件，摘要会改变。包外重新训练用 work。
- plan 显示 136 个任务。E0 六个，E1/E2 六十个，E3 新增十二个，E5 新增五十四个，D1 四个。E4 是同步资源测量。脚本先跑 E0，逐批核验，再跑正式实验和扩展。默认单进程调度，可用 --workers 调整，每次拟合独立进程。内存不足时减到 1。
- 单独执行可用 `python -m realmlp_course train --phase E1,E2 --data car --split 0 --out work/subset`。按阶段、任务、模型、划分或精确 ID 筛选。失败信息保留在 try_NN/failure.json，修复后重试保留旧目录。已成功记录校验通过自动跳过，版本变动请使用新目录。同一输出目录仅启动一个用户调度器。
- audit 读取对应下载数据，重新计算分组、配对索引、标签、概率及分类指标。仅检查部分结果时附加相同的 --phase、--id 等选项。report 需要完整计划，校验后重写该 out 下的 tables 和 figures。若要重建随包图表，请先复制 results 到 work/rebuild 再执行 `python -m realmlp_course report --out work/rebuild`。重建的 source 会指向复制后的路径。
- 默认保存 E0 和第 0 组主实验的最佳模型。若需要其他权重，首次运行加 --save-all。模型文件是 Python 序列化对象，加载可能执行代码。只能对自己训练或已从可信来源独立确认的文件执行 `python -m realmlp_course evaluate --out work/one --id E2_car_real_s00_r42_p100_e10 --trust-local`。不信任模型时仅用 audit 和 CSV。
- data 下载通常需数秒至数分钟，联网受限时见 data/README.md。命令启动含框架导入。本机 E0 通常单次约 6 至 10 秒，完整单次从数秒到数分钟不等。完整计划建议预留 1 至 3 小时，按本机速度调整。主实验实测见 resources.csv，逐次 wall_s 包括启动和写盘。预留时间属于计划值。校验和出图一般需数十秒。
- 缺少数据或哈希变化先核对版本。检查 sklearn 接口的输入类型，不能省掉 car 的类别信息。更换路径、环境或内容后不要混用收据。第三方告警、已知问题及修复过程见 docs/qa。

## 与原仓库的差异及本项目修改

上游为 PyTabKit v1.0.0（commit `583d1c514c1ef1a77b689761fe0ba77a42d4f3c8`，Apache-2.0），通过 PyPI wheel 调用，**不修改上游包文件，也不复制其源码进本仓库**。本工程新增：

- `src/realmlp_course/`：数据校验与划分、三模型封装、严格数值预处理、指标、审计、汇总与绘图；
- `configs/study.json`、`configs/plan.json`：预登记参数、种子与 136 个任务清单；
- `scripts/`：批处理、重复对照、摘要校验与图表重建入口；
- `tests/`：31 项单元、集成与端到端测试；
- `docs/`、`data/README.md`、`data/cards/`：协议、差异、开题、自查与数据卡；
- `results/`：原始运行、严格对照、失败保留、独立重训、汇总表与图。

修改动机：让每一项表格数字都能从原始预测回溯，固定划分、种子、软件版本与预处理口径，并保留失败与不利结果。上游原始接口的预处理范围、CatBoost `random_strength` 取整等差异见 [docs/differences.md](docs/differences.md) 与 [docs/qa/README.md](docs/qa/README.md)。

## 命令速查（耗时、输出与预期）

| 命令 | 预计耗时 | 输出位置 | 预期结果 |
|---|---|---|---|
| `python scripts/verify_package.py` | 数秒 | 终端 | `Verified 1563 files` |
| `python -m realmlp_course data --download --uci` | 数秒至数分钟 | `work/cards/` | 生成两份数据卡并核对 UCI |
| `python scripts/run_study.py --smoke-only --workers 2 --out work/smoke` | 约 1 分钟 | `work/smoke/` | E0 六项 PASS，审计 6 |
| `python -m realmlp_course train --id E2_car_real_s00_r42_p100_e10 --out work/one` | 约 30–40 秒 | `work/one/raw/.../try_01/` | 日志、配置、预测、指标、模型 |
| `python -m realmlp_course audit --out results` | 约 1 分钟 | 终端 | 136 个任务通过 |
| `python scripts/run_study.py --workers 2 --out work/study` | 约 2–5 小时 | `work/study/` | 136 次拟合与表图 |
| `python -m realmlp_course report --out work/rebuild`（先复制 `results`） | 数十秒 | `work/rebuild/tables`、`figures` | 数值列与归档一致 |
| `ruff check .`、`ruff format --check .`、`python -m pytest -q` | 约 25 秒 | 终端 | 通过、已格式化、31 passed |

耗时为归档环境与本机 Windows 的经验值，以本机为准。所有训练和重建只写 `work/`，不要对 `results/` 运行 `train` 或 `report`。

## 已知限制与不能逐位复现的部分

- 归档结果运行于 Linux x86-64、Python 3.12.16；Windows 原生 PyCharm 复跑为 Python 3.12.10，同一条 `E2_car_real_s00_r42_p100_e10` 单次得 5/345（归档 6/345），属平台、版本与数值非确定性差异。本项目目标是相同流程和统计结论，不承诺跨平台逐位一致；本机复跑不混入主表。
- Windows 原生批处理的进程 RSS 采样只覆盖虚拟环境启动器进程，`peak_mib` 失真；E4 内存结论以归档 Linux 的 `results/tables/resources.csv` 为准。
- 上游 CatBoost 接口把 `random_strength=0.8` 取整为 0，已从模型参数读回确认，保留上游行为。
- 数值 MLP 主表用 `strict.py`（仅在训练集拟合分位数变换并固定噪声）；上游原版作为 D2 对照，D2 同时改变了拟合范围与噪声，无法分离两者作用。
- mfeat 对 CatBoost 的配对区间跨零（6 胜 1 平 3 负），不能声称稳定领先；两个任务均取自原文中 RealMLP 占优的行，存在先验选择偏差，不能外推到所有表格任务。
- 验证集用于选轮、测试集只做最终评估；十组划分共享样本，区间是描述性的，不是跨数据集显著性检验。

## 团队分工与贡献

各成员负责的模块或实验、本人执行的命令与日期、对应提交或 PR、对 AI 辅助产物的修改与核验、个人反思，统一记录在 [DECLARATION.md](DECLARATION.md)。仓库历史中作者为 `Codex experiment automation` 的提交为自动化过程记录；本人新增的提交与 PR 见 GitHub 历史，不将自动运行冒充个人贡献。

## 工具链说明

按课程代码规范使用 Ruff（`line-length = 79`，包含 `I` 导入排序规则）承担格式化、静态检查与导入排序；未另装 black、isort、flake8、mypy、pre-commit：Ruff 已覆盖对应职责，79 列比默认 88 列更严格。依赖以 `requirements.txt` 锁定版本为准，`pyproject.toml` 声明直接依赖、Python 范围与开发依赖。项目不调用外部服务，因此没有 `.env.example`。

## 代码与材料索引

| 位置 | 职责 |
|---|---|
| configs/study.json、plan.json | 固定假设输入、来源、种子、参数、完整任务清单 |
| src/realmlp_course/study.py、data.py、cards.py | 配置、输入解析、分组与数据源核对 |
| batch.py、worker.py、strict.py | 子进程调度、三模型、模型重载和严格预处理 |
| metrics.py、audit.py、summary.py、plots.py | 统一评估、独立复核、统计与图表 |
| scripts、tests、.github | 批处理、重复性与包核验、单元及集成测试、CI 和协作模板 |
| results/raw、strict、preflight、clean | 核心证据、严格数值 MLP、初次失败、独立重训 |
| docs/opening.md、docs/differences.md、docs/defense.md | 选题与事实卡、差异表、答辩抽查路线 |

## 引用及使用范围

D. Holzmüller, L. Grinsztajn, I. Steinwart. [Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data](https://proceedings.neurips.cc/paper_files/paper/2024/file/2ee1c87245956e3eaa71aaba5f5753eb-Paper-Conference.pdf). NeurIPS 37, 2024. [官方代码 v1.0.0](https://github.com/dholzmueller/pytabkit/tree/v1.0.0) 引用 Apache-2.0 许可的提交 `583d1c514c1ef1a77b689761fe0ba77a42d4f3c8`，调用三个分类器，未编辑依赖文件。上游 commit、引用及变动见复现卡。数据为 [Car Evaluation](https://doi.org/10.24432/C5JP48) 和 [Multiple Features](https://doi.org/10.24432/C5HC70)。本项目只覆盖两行结果。许可、开源引用及 AI 使用情况见 LICENSE、DECLARATION.md 和数据卡。
