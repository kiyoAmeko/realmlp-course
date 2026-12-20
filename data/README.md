# 数据卡与下载说明

在仓库根目录执行 `python -m realmlp_course data --download --uci`。主模型只需要 OpenML 文件。加上 `--uci` 会下载约 5.5 MB 的 UCI 压缩包，逐一检查两个来源的行序、全部特征和标签。输出默认存入 work/cards，实际检查的快照在 data/cards。脚本不向外部写入任何内容。

| 本地简称 | OpenML 任务及数据 | 数据来源 | 形状及目标 |
|---|---|---|---|
| car | [任务 359960](https://www.openml.org/t/359960) · [40975 v3](https://www.openml.org/d/40975) | M. Bohanec，1997，[Car Evaluation](https://doi.org/10.24432/C5JP48) | 1,728 × 6，汽车的四级接受度 |
| mfeat | [任务 359961](https://www.openml.org/t/359961) · [12 v1](https://www.openml.org/d/12) | R. Duin，1998，[Multiple Features](https://doi.org/10.24432/C5HC70) | 2,000 × 216，手写数字十分类 |

UCI 两个来源标示 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，须保留署名、来源、许可链接及改动说明。OpenML 两个记录的 licence 字段为 Public。获取时间为 2026-12-20。这里随附的是校验值、索引和模型输出，完整原始数据按需下载。两套数据均无显式姓名与账号字段。禁止上传受限数据或其他个人信息。

## 文件匹配和编码

- 直接来源与 SHA-256 写在 configs/study.json。OpenML 发布的 MD5 分别为 baf70f94f550c2ba489422bb742c54ae 和 2c55b6bb1ad6eaad86d6e6bc0a1d4e1b，首次下载也已比对。按 ARFF 的固定顺序读取。空值、未知类别、不匹配的形状、非有限值或重复计数变化都会中止。
- car 的 buying、maint、doors、persons、lug_boot、safety 按元数据字典映射，显式传入类别标记。标签 0、1、2、3 依次为 unacc、acc、good、vgood，数量 1210、384、69、65。每组训练集覆盖所有输入级别。无完全重复行。不能把类别序号解释成连续距离。
- mfeat-factors 只用 mfeat-fac 一种特征。UCI 的数字 0 到 9 各连续 200 行，OpenML 类别字符串 1 到 10，按数值顺序映射到内部编号 0 到 9。图中的 mfeat 类别名沿用 OpenML。没有使用其他特征视图。所有数值转为 float32。6 对同特征向量由同标签样本组成，具体行号见 mfeat.json 的 duplicate_groups，行号从 0 开始。
- 两任务均无缺失，不做删点或全体标准化。只在训练部分拟合数值预处理。检查重复组后，重叠个体约束优先于盲目照搬划分。外层与内层使用 PyTabKit 源码的随机规则，不使用 OpenML 任务自身的十折验证。分组修订见 docs/protocol.md。

## 下载受阻时

用浏览器获取 study.json 中两个 url 对应的原始 ARFF 文件，以 40975.arff 和 12.arff 命名并放入 data/cache。不得用重新导出的 CSV 伪装成 ARFF。运行 `python -m realmlp_course data` 验证，摘要不一致时先核对数据版本。缓存文件只放本地。
