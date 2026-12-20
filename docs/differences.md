# 附录 D　实现、版本与证据边界

| 要素 | 论文或发布代码 | 本次执行与解释 |
|---|---|---|
| 范围 | 大规模多任务基准，另有回归、调参和模型集成 | 表 D.5 两个分类数据集、三个模型。四个成对比较，仅报告这两行 |
| 代码 | PyTabKit v1.0.0，原仓库 original_requirements 有不同日期的环境 | 直接使用 1.0.0 wheel，不编辑 site-packages。独立封装数据校验、对照、重载、指标和图表。原作者依赖环境未原样重建 |
| 软件 | 2024-06-25 依赖快照含 torch 2.0.0、CatBoost 1.2.2、sklearn 1.3.2、skorch 0.15.0 | Python 3.12.16、torch 2.5.1+cpu、CatBoost 1.2.8、sklearn 1.5.2、skorch 1.0.0。不同版本可能影响排序、优化与舍入，未做单版本因果归因 |
| 设备 | 原文跨方法报告资源 | Linux，9 逻辑 CPU、约 9.7 GiB，单拟合设 1 线程，输入浮点为 float32，树内实现自定。并发进程共享资源，未与作者硬件计时直接比较 |
| 划分 | 10 次随机训练、验证、测试，比例 60%、20%、20% | 从源码重建两次排列，先 ceil(0.8n)，再 ceil(0.75n_pool)。原始逐次索引未随表提供，不能保证字节相同。mfeat 6 对相同向量做组约束，见每次 indices.json |
| 随机性 | 官方基准驱动器按样本量和试验序号组合种子 | 本工程通过 sklearn 接口传入 10 个固定种子，各方法相同。接口实际派生的 sub_seed 另存。评估的是划分与训练的联合波动，不把十次划分当十套独立数据 |
| 普通 MLP | 表 C.4 的 RTDL 版本，量化到正态分布。发布代码的该变换在训练和验证拼接数据上拟合，默认噪声源未固定 | 仅 mfeat 的 MLP 使用 strict.NumericMLP。调用同一 TabrQuantileTransformer，只在训练集拟合并固定噪声，再交给 tfms 为空的官方模型。D2 展示上游原始行为，不计入主表 |
| RealMLP | 表 A.1。三层各 256，参数化 SELU、特征缩放与 PBLD、Dropout 0.15、解耦权重衰减 0.02、学习率 0.04、coslog4、二阶动量 0.95，批量 256 | 原版 TD 配置。优化器配置名为 adam，上游 OptimizerBase 单独进行权重衰减。用完 256 轮，取验证错误率最低的最后一轮，不额外重训。小类别走独热，max_one_hot_cat_size=9 包含保留码。保留 eps=0.10 |
| MLP-D | 3 层 128、256、128，ReLU，类别嵌入 8，Dropout 0.1，AdamW | 学习率 0.001，权重衰减 0.01，批量 128，最多 1,000 轮，耐心 20，按验证准确率保存。history.csv 记录各轮 |
| CatBoost-TD | 表 C.3，Plain、Bernoulli、深 7、学习率 0.08、subsample 0.9、最多 1000 棵、耐心 300 | 采用发布实现。参数表与 get_config 显示 random_strength=0.8，上游接口强制取整，实际为 0。已读取两份正式模型参数核对。ZeroOneLoss 决定截取树数。不能把差异直接归因于该转换 |
| 指标 | 原论文错误率以小数表达，误差为近似 95% 区间半宽 | CSV 中原始 error 用比例，main 中 mean、sd 用百分比和百分点。另报宏 F1、准确率、混淆矩阵与逐类召回。差值为本地减原文，配对差为基线减 RealMLP |
| 消融 | 附录 B.1 调整部分方法后重新选择学习率 | E3 只改变平滑强度并保持学习率固定。结果只解释给定学习率下的敏感性 |
| 扩展 | 两个测试任务的学习曲线并非表 D.5 直接结果 | E5 按类取整，数据量与总梯度更新会同时变化。通过固定验证与测试集、嵌套训练集减少额外波动 |

## 代码定位与统计

- 上游路径均相对于 PyTabKit v1.0.0。bench/data/tasks.py 的 get_random_splits 和 models/data/splits.py 的 get_sub_splits 给出外、内层随机规则。models/torch_utils.py 与 models/utils.py 分别提供 seeded_randperm 和 combine_seeds。
- models/sklearn/default_params.py、models/sklearn/sklearn_interfaces.py 为三种模型入口。models/training/lightning_modules.py 确定选轮并处理并列，models/optim/optimizers.py 执行解耦衰减，models/alg_interfaces/catboost_interfaces.py 处理树参数。models/alg_interfaces/sub_split_interfaces.py 与 models/utils.py 解释 D2。
- 测试错误率为错分数除测试样本数。Macro-F1 对全部指定类别等权平均，缺失类零分母按 0 处理。逐类表为十次测试机会合计，重复出现的样本多次计数。不可解释成独立个体数量。
- 对 n 组观测，样本标准差使用 n−1 分母，描述区间采用双侧 t 分位数乘以标准差再除以 √n。配对比较先逐次相减再求区间。原文半宽与本地标准差分开。重叠样本、预选任务和四次比较会限制推断，不作多任务普遍显著性声明。
- wall_s 含解释器启动与写盘。fit_s 从 fit 调用前计至返回，predict_s 仅计一次测试预测，peak_mib 每约 50 ms 采样本进程 RSS，包括依赖、预测和选定运行的序列化。采样可能漏掉更短峰值。不能用峰值代表参数量或显存。
