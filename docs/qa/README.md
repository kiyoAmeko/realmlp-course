# 本地验收记录

实验进程均由 ChatGPT 中的 Codex 自动运行。文件中的 UTC 时间按北京时间加 8 小时解释。没有把脚本执行冒充学生手工操作或成员贡献。

## 版本与实验谱系

| 记录 | 版本及用途 |
|---|---|
| results/preflight | 4bedecb，初次 E0，两项 CatBoost 构造失败，其余四项成功。保留当时的 study.json、日志和失败收据 |
| results/raw | 10eaf87，修正 CatBoost 构造入口，重新进行 E0。其余包括 126 次原版批次及 4 次固定划分诊断。mfeat 的普通 MLP 数值预处理仅用作 D2 |
| results/strict/raw | 39a39f7，数值 MLP 修订，1 次 E0 和 19 次对照训练。相同 ID 下优先使用该组，详见 docs/protocol.md |
| results/clean/raw | 独立虚拟环境重装锁文件，使用 39a39f7 的训练模块及同内容配置，重新下载 SHA-256 相同的输入，在 6 个组合上逐一重训第 0 组。训练入口的五项与独立第六项共用 check 目录，归档改名为 clean |
| model_reload.json | 加载首轮 6 份正式模型，对预测概率逐个复核并抽查树参数。另见 clean_model_reload.json |
| clean_repeat.csv | 两次拟合同次索引、同次标签和每类概率逐项对照。6 组共 2235 个测试机会，预测类别差异为零。仅代表固定划分 0 和本机软件组合 |

附带的 Git bundle 可按版本回溯真实自动执行历史。主批次按任务启动多路工作进程，并在空闲资源上对部分 car 任务提前计算。完成收据用于核验及跳过已完成任务。workers 为各次调度的上限，不能用来代表全机同一时刻的总进程数。各拟合的线程参数均为 1。独立目录是依赖与重复性验证，仍与其他作业共享主机，不是专用计时基准。

## 异常、修复及剩余限制

1. 在检查 API 时发现 car 字符串数组未通过旧版 scikit-learn 数值检查。使用 ARFF 的类别词表映射再传入 cat_indicator，检查所有训练子集覆盖所有类别。在探查序列化时 dill 无法处理 PyTorch 的 ConfigModuleInstance，改用 cloudpickle 并在独立进程重载。前期接口试验使用单独的数据顺序与短训练，没有加入表格。
2. 首次数据检查拒绝 mfeat 的重复行。经 UCI 逐值核对确认原始数据已有 6 对。保留全部行，以等类别交换保持重复行同组。交换记录在 indices.json，聚合时重建并比较。
3. 旧版 CatBoost_TD_Classifier 不接受 early_stopping_rounds 构造参数。移除显式参数后使用 TD 内建的 300，重新跑了全部 E0。原有失败记录见 preflight，不能删去后声称所有尝试一次成功。
4. 从源码发现上游数值 MLP 的变换范围与无种子噪声。单独保存严格方案及原版方案。并未根据两个模型的测试分数切换方案。发布代码把 CatBoost 随机强度转为 0，已从实际模型读回确认。
5. 第三方兼容性警告涉及 Dask 查询规划、Matplotlib 旧版解析接口、skorch 反序列化等。此流程不依赖 Dask 查询，日志保留警告。旧版模型只在可信的封闭来源下加载。不信任文件时只运行 audit，或自行重训。
6. 没有远程仓库地址、教师批复及真实组员身份。未向外推送、未代交、未制造他人提交、PR、评审或线上 CI 状态。终端测试结果只代表本地。

## 核对方法

从根目录执行 `python scripts/verify_package.py`。安装依赖和验证数据后，可用 `python scripts/compare_repeats.py --repeat results/clean` 重新对照。要重做原始数值 MLP 的 D2，使用 bundle 中的 protocol-v1 标签，在独立目录运行 `python -m realmlp_course.batch E1,E5 work/official 1`，按模型筛出 mfeat 的 mlp。上游量化变换含未固定随机源，D2 不保证逐位重现。

## 本地检查和版本回溯

logs 中的 pytest.log 与 coverage.log 对应 31 项测试，统计对象为 src/realmlp_course，可选工具 coverage 7.10.6 单独安装。quality.log 为 Ruff 静态检查、格式和 uv pip check。ci_local.log 为本地安装后的小规模试验。其余日志为调度器输出，分批调度有跳过或重复的编号，单次指标以原始收据为准。终端日志中的工作区前缀替换为 <workspace>，去除行尾空格。单次拟合的原始文件和摘要另存于 results。

在发布压缩包解压目录运行以下命令，可查看早期实现与本地自动化记录。Git 包仅含版本化源码和文档。结果目录、摘要清单、history.txt 和 bundle 为发布时另行附加。克隆后需另按 README 安装和下载数据。查看早期源码时将 PYTHONPATH 指向该检出目录的 src，不要把旧结果覆盖到发布目录。

```bash
git clone -b release docs/qa/RealMLP.bundle ../RealMLP-history
git -C ../RealMLP-history log --oneline --decorate
git -C ../RealMLP-history diff protocol-v1 39a39f7 -- src
```
