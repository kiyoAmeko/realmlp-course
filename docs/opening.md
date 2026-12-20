# 附录 A 至 C　开题与论文事实卡

## A　审批信息与候选对照

本页为申请材料草稿。项目成员、学号、联系方式、组长、班级、教师意见与日期由实际人员在课程私有材料填写。公开仓库不放个人信息。未取得老师的审批记录，不得据此宣称已获批准。指导书第 1 周两篇备选，第 2 周确认一项主张。2026 年通常核对 2024 至 2026 年正式发表的论文，最终依课程通知。

| 项目 | 首选 | 备选 |
|---|---|---|
| 论文 | Holzmüller、Grinsztajn、Steinwart，Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data | Gorishniy、Kotelnikov、Babenko，TabM: Advancing Tabular Deep Learning With Parameter-Efficient Ensembling |
| 出版 | [NeurIPS 2024 正式论文](https://proceedings.neurips.cc/paper_files/paper/2024/hash/2ee1c87245956e3eaa71aaba5f5753eb-Abstract.html)，DOI 10.52202/079017-0837 | [ICLR 2025 论文](https://openreview.net/pdf/bebc365e6ad7a313ae48f559c61d88dcf595c492.pdf) |
| 课程依据 | 指导书第 6 页示例，附录 G 第 1 项 | 指导书附录 G 第 3 项 |
| 官方代码 | [PyTabKit](https://github.com/dholzmueller/pytabkit/tree/v1.0.0) 的 v1.0.0，Apache-2.0 | [TabM](https://github.com/yandex-research/tabm)，Apache-2.0 |
| 版本证据 | 583d1c514c1ef1a77b689761fe0ba77a42d4f3c8，2024-10-31 UTC，PyPI wheel 哈希见复现卡 | 检索时 main 为 b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c，2026-11-07 UTC，未训练 |
| 研究关系 | 表 D.5 的两行，比较三种默认方法的分类错误率 | 图 3、4，检验参数高效集成的性能与开销，若迁移至本项目两套公开数据需另行审批，不能直接对照原表值 |
| 六项初筛 | 课程 2、主张 2、代码 2、数据 2、成本 1、分析 2，合计 11/12 | 课程 2、主张 2、代码 2、数据 1、成本 1、分析 2，合计 10/12。备选数据尚未锁定与原文完全一致的评估子集，保守给 1 |
| 取舍 | 原论文对两任务有直接参照值，主张与证据位置清楚 | 扩展空间大，完整基准范围更宽，需要另核定数据和算力 |

选题 12 分仅用于筛选。建议 9 分以上且代码、数据均非零。初筛成本保留估计时的原分。实际 CPU、内存、耗时和文件空间另见实验记录、environment.json 及 resources.csv。机器为 9 逻辑核、约 9.7 GiB 内存，主要风险是 216 维多分类 CatBoost 单次耗时。先在小规模 E0 核对接口再冻结实验。完整运行计划为 126 次拟合，另有冒烟、诊断、重跑。若需再缩减，向老师说明并保留同条件基线、三种子、原文对照和失败分析。

## B　事实卡

### 第一轮　研究问题

新表格任务常要在树模型与神经网络间选型。作者关注不对每个新任务大量搜索，能否依靠在其他数据集选好的默认超参数得到有竞争力的结果。输入为每个对象的一行类别或数值特征。在本项目中，输出为四类或十类的概率，最大概率对应预测标签。论文还涵盖回归、调参和集成。本项目只检验分类子问题。

### 第二轮　方法、主张与限制

作者设计 RealMLP 训练方案，为神经网络及提升树跨任务选择默认配置，并比较不同预算下的精度与时间。TD 指预先调好的默认配置，D 指参照默认配置。预调阶段未在本项目中重做。该对照同时包括网络结构、变换、优化及正则化的差别，无法据此把性能差距归因于单一组件。

RealMLP 的输入路径见下图及论文图 1。PBLD 为逐数值列生成周期特征并结合原值的嵌入，4 维输出包含原始分量。平滑截断限制极端值。可学习缩放用于调整特征贡献，三个隐藏层均为 256 维，使用参数化 SELU 和 Dropout。单标签分类训练使用交叉熵，训练目标按 q = (1−ε)y + εu 平滑，y 为独热标签，u 为均匀分布。预测类别由模型 logits 的 softmax 取得。用验证分类错误率选轮，最终评估只读测试集。

```mermaid
flowchart TD
  A[冻结索引] --> B[类别字典与独热]
  A --> C[数值稳健缩放与软截断]
  B --> D[稳健缩放与软截断]
  C --> E[逐列 4 维 PBLD]
  D --> F[可学习特征缩放]
  E --> F
  F --> G[三层 256 单元与正则化]
  G --> H[4 类或 10 类概率]
  H --> I[验证选轮与独立评估]
```

### 第三轮　协议与实现

原文第 2.2 节、表 C.22 和 D.5 给出数据、评估和参照。表 A.1、C.3、C.4 约束模型，附录 B.1 与 C.6 涉及消融和统计。具体配置对照见 differences.md。源码入口依次为 data.load、data.partition、worker.classifier、worker.execute、worker.selection、metrics.scores、audit.audit、summary.aggregate 和 plots.render。训练池长度为 1,038 或 1,200，验证及测试各 345 或 400。完整流程命令见 README。

## C　主张及证据

| 编号 | 问题 | 设计 | 判据与核验位置 |
|---|---|---|---|
| C1 | 两套数据上三模型的排序是否符合原文 | E1、E2 | 四组基线减主方法的平均差与胜平负，main.csv、paired_main.csv |
| C2 | 平滑在固定配置下有何影响 | E3 | 比较 0.10 与 0 两档的均值、标准差，另列 0.05，ablation.csv |
| C3 | 资源开销有多大 | E4 | 拟合秒数、峰值 MiB 与实测条件，resources.csv |
| C4 | 低样本时相对树模型的优势是否缩小 | E5 | 相同划分内 25% 相对 100% 的差中差，hypotheses.csv |
| C5 | 差异能否由随机性或处理范围解释 | D1、D2 | fixed_split.csv 与 upstream_sensitivity.csv，明确未隔离因素 |

实际判断以附带的结果记录为准。两套数据均为已知 RealMLP 均值较好的情形，选题含先验选择偏差，不支持全体表格数据上的优越性推断。
