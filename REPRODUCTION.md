# RealMLP 复现卡

## 研究范围和来源

Holzmüller D, Grinsztajn L, Steinwart I. [Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data](https://proceedings.neurips.cc/paper_files/paper/2024/file/2ee1c87245956e3eaa71aaba5f5753eb-Paper-Conference.pdf). NeurIPS 37, 2024. 检验表 D.5 中 car、mfeat-factors 的三列均值排序。问题限定为默认单模型分类，未重做跨任务调参、集成与回归。开题及主张映射见 [附录 A–C](docs/opening.md)。

- [官方 PyTabKit v1.0.0](https://github.com/dholzmueller/pytabkit/tree/v1.0.0) 对应 commit `583d1c514c1ef1a77b689761fe0ba77a42d4f3c8`，Apache-2.0。使用 PyPI 1.0.0 wheel，SHA-256 为 `4d1fbbf36a1ed8614eab63daea12eee7827a73c247d8a426935fb6a5e5f45002`。使用三种原版分类器，不改依赖包文件。自编的 strict.py 仅接管数值 MLP 的输入变换，worker.py 从统一接口调用各模型。原许可证见 docs/upstream。
- OpenML 40975 v3 与 12 v1，UCI 同源交叉核对记录在 data/cards。只分发获取方法和校验信息。mfeat 的六对相同向量按组处理，在同类内交换以保持每份的样本数和类计数。不声称逐行等于论文索引。输入、标签、下载故障处理和许可见[数据卡](data/README.md)。
- Linux x86-64，Python 3.12.16，PyTorch 2.5.1+cpu。版本与硬件见 results/environment.json，完整依赖见 requirements.txt。首次安装按 [README](README.md) 操作，可为安装预留 5 至 30 分钟，取决于带宽。工作目录始终为解压后的 RealMLP。
- 10 组配对留出，近似 60/20/20。统一索引、评价指标、默认配置和验证选轮。不同模型按自身默认预算训练，实际轮数、耗时和 RSS 均保留。重要偏差包括 MLP 的训练集限定分位数变换与固定噪声、上游 CatBoost 将 0.8 取整为 0、软件版本和随机种子。详见[差异表](docs/differences.md)。

## 三条复核路线

### 一　不训练，先核对归档

首条命令仅需 Python 3.12 标准库。其余命令在安装环境后运行。比较脚本按行核实两次训练的索引、真值、类别及概率，总结到 work/repeat.csv。audit 重建 136 个计划任务的划分和分类指标，报告另核对 D2 中的 19 组对照。均无需打开模型文件。

```bash
python scripts/verify_package.py
python -m realmlp_course data --download --uci
python -m realmlp_course audit --out results
python -m realmlp_course audit --out results/clean --phase E1,E2 --split 0
python scripts/compare_repeats.py --reference results --repeat results/clean
mkdir -p work
cp -r results work/rebuild
python -m realmlp_course report --out work/rebuild
```

第一次复制时 work/rebuild 应不存在。文件校验通常数秒。下载时间由网络决定。其余命令各预留约 5 至 60 秒。输出 work/rebuild/tables 与 figures。比对 CSV 的数值列，source 路径、出图时间戳和字节摘要可能因位置和软件发生变化。

### 二　抽查一组完整训练

```bash
python -m realmlp_course data --download
python -m realmlp_course train --id E2_car_real_s00_r42_p100_e10 --out work/one
python -m realmlp_course audit --id E2_car_real_s00_r42_p100_e10 --out work/one
python -m realmlp_course evaluate --id E2_car_real_s00_r42_p100_e10 --out work/one --trust-local
```

最后一行仅用于本人刚训练的可信模型。pickle 反序列化可以执行代码，请勿对任意来源文件使用该选项。此处 s00 是划分号，r42 是训练种子，p100 表示全部训练池，e10 表示平滑系数 0.10。原运行 fit 约 23.5 秒，验证选第 197 轮，测试错 6/345。日志、配置、预测、指标和模型保存至 work/one/raw/对应编号/try_01，独立评估一般预留 10 至 30 秒。

若要复查 6 个组合，在独立环境执行下列两行。重训需数分钟，计时受调度影响。保留偏差并查明原因，不针对测试集调参。

```bash
python -m realmlp_course train --phase E1,E2 --split 0 --out work/check --workers 2
python scripts/compare_repeats.py --reference results --repeat work/check --write work/check.csv
```

### 三　从头复现

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONHASHSEED=0
python scripts/run_study.py --smoke-only --workers 2 --out work/smoke
python scripts/run_study.py --workers 4 --out work/study
python -m realmlp_course report --out work/study
python -m realmlp_course plot --out work/study
```

前两行限制线程。冒烟预计约 1 分钟，核验 6 项。全计划预留 1 至 3 小时，输出 work/study/raw、tables、figures，内存不足可调到单进程。完整脚本已含报告步骤，最后两行供单独重建。正式拟合为主实验 60 次、消融新增 12 次、小样本新增 54 次。E4 同步测量，复用各阶段共用的全量训练结果。另有 E0 六次和 D1 四次。新跑默认只产生严格版本。D2 仅在历史原版与严格版并存时生成，历史回溯见 docs/qa。

## 从结论查证据

| 复核内容 | 入口，表格均在 results/tables | 解释 |
|---|---|---|
| 论文与实测 | main.csv、paired_main.csv、paired_raw.csv | 均值与样本标准差分列。胜平负从 RealMLP 角度计。差值为基线错误率减 RealMLP 错误率 |
| 错分类型 | by_class.csv、confusion_*.csv | 按测试机会累计，真实类别为行，预测类别为列 |
| 消融与扩展 | ablation.csv、extension.csv、extension_gaps.csv、hypotheses.csv | 只用共享的前三组，直接核对每个配对差。E3 误差方向与 E5 优势方向不同 |
| 诊断与代价 | fixed_split.csv、upstream_sensitivity.csv、resources.csv | 区分训练随机性、两项预处理同时变动以及本机资源观测 |
| 单次拟合 | run_index.csv 的 source、运行目录的 done.json 和 try_NN | 以收据定位，不能将重复运行、失败尝试和两个版本相加。命令与 UTC 时间见 invocation.json，执行主体见 DECLARATION.md |

本次本地主表每项十次，两个任务上的四项平均差均为正。mfeat 对 CatBoost 的描述性配对区间跨零。不同划分会重复使用样本，区间不能解释为跨任务显著性。完整图表和边界见压缩包 docs 中的实验记录。
