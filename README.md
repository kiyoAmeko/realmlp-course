# RealMLP 表格分类复现

基于 NeurIPS 2024 的 *Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data*，验证表 D.5 的两行三列。研究问题是默认配置下，RealMLP-TD 在两种输入类型上的平均分类错误率是否低于 MLP-D 与 CatBoost-TD。工程另含标签平滑、资源开销、训练集规模、训练随机性及数值预处理诊断。

**先读** [复现卡](REPRODUCTION.md) · [数据卡](data/README.md) · [预登记方案](docs/protocol.md) · [与论文的差异](docs/differences.md) · [本地验收](docs/qa/README.md) · [贡献与 AI 辅助说明](DECLARATION.md)

## 先查结果，不运行代码

压缩包中 results/tables/main.csv 给出六项原文值、本地均值、样本标准差和差值。results/figures 有六幅 PNG 和对应矢量 PDF。run_index.csv 的 source 指向每项实验实际使用的记录。错误率越低越好。run_index 的 error 是 0 到 1 的比例，main 的 mean、sd 为百分比、百分点。

**重要**　mfeat 是 mfeat-factors 的本地简称。对它的普通 MLP，汇总器优先读取 results/strict/raw。results/raw 内同名数值 MLP 为上游行为对照，不可把两个版本混在一起求平均。D1、冒烟和独立重训同样不计入主表。命令默认不反序列化模型。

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
