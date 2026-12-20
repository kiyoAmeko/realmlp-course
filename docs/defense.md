# 答辩抽查与提交前核验

## 五分钟演示

| 时间 | 现场操作 | 需要解释的问题 |
|---|---|---|
| 0–1 分钟 | 给出论文表 D.5 的行列，打开 opening.md 的主张映射 | 为什么选类别和数值各一项。两个任务均取自原表中的有利例子，这种选择怎样限制外推 |
| 1–2 分钟 | 看 study.json、strict.py、同一划分的 indices.json | 解释验证选轮、同类交换、预处理拟合范围与三个模型的预算。解释类别输入何时不经过数值嵌入 |
| 2–3 分钟 | 从 main.csv 查 car 的 RealMLP，按 run_index.csv 的 source 打开第 0 组预测 | 逐行数出 6/345，解释单次 1.739% 与十组 29/3450 即 0.841% 的关系。手算一个类别的召回率并核对 |
| 3–4 分钟 | 打开 paired_main.csv、fixed_split.csv 和 upstream_sensitivity.csv | mfeat 对 CatBoost 为 6 胜 1 平 3 负，平均优势 0.375 个百分点。解释跨零区间与训练随机性。D2 同时改动两处，不能分离各自效应 |
| 4–5 分钟 | 展示 hypotheses.csv 和小样本图，再展示本人的复跑记录与代码改动 | E5 的优势变化在 car 为 −4.058，在 mfeat 为 +0.417 个百分点。解释固定轮次下更新次数会随样本量变化。用本人的真实经历说明一次排错与下一步实验 |

### 可现场独立计算的例子

在解压目录执行以下命令，无需外部包或模型。先自己写出预期结果，再比较输出。对该划分，真实类别 2 的 14 条中有 13 条预测正确，召回率约为 92.86%。

```bash
python - <<'PY'
import csv
from pathlib import Path

run = Path("results/raw/E2_car_real_s00_r42_p100_e10/try_01")
with (run / "predictions.csv").open(encoding="utf-8-sig") as stream:
    rows = list(csv.DictReader(stream))
wrong = sum(x["truth"] != x["pred"] for x in rows)
subset = [x for x in rows if int(x["truth"]) == 2]
hits = sum(x["pred"] == x["truth"] for x in subset)
print(wrong, len(rows), f"{wrong / len(rows):.3%}")
print(hits, len(subset), f"{hits / len(subset):.2%}")
PY
```

## 评分项和证据

| 指导书分值 | 本包可供检查的材料 | 现场应能完成 |
|---|---|---|
| 论文选择与理解 10 | opening.md、原论文图 1、表 A.1、D.5 的引用 | 回到原文核对方法、输入输出和局限，出示实际审批 |
| 环境数据与代码 15 | requirements.txt、data/cards、configs、src、differences.md、qa | 从数据版本追到划分、预处理与发布实现 |
| 核心复现 20 | E1、E2、原始 CSV、模型、验证曲线和日志 | 运行一条关键命令并回查一项原文对照 |
| 设计与可信度 20 | 十组配对、E3、E4、独立第 0 组、审计和测试 | 解释随机源、验证与测试分离。E3 在 car 的平均改善只来自一组 |
| 结果与差异 15 | 原文差值、逐类错误、D1、D2、preflight | 区分测得的事实、诊断线索和未经检验的解释 |
| 小型扩展 10 | protocol.md、E5、各档嵌套索引与配对差 | 说明预设问题、唯一主动改变因素、伴随变化和反例 |
| 报告与引用 5 | 实验记录、图表、数据引用和许可 | 用自己的论证撰写终稿，核对每条文献、图号、单位和出处 |
| 复现与答辩 5 | README、REPRODUCTION、DECLARATION、Git 记录 | 分别提供真实贡献与复跑证据，现场解释本人负责的代码 |

## 个人工作留痕与交付

- 本包的 Git 历史记录自动化操作。由真实成员各自认领任务，保留问题、实验假设、代码差异、分支或提交、交叉审阅和运行结果。使用 .github 中的模板记录，勿事后补造历史。提交前运行 Ruff、pytest 与相应阶段审计。
- 每位成员按附录 E 记录日期、本人、目的、版本、命令、配置与变量、数据与种子、环境、输出路径、指标与资源、异常、判断。保留失败和不利结果。自行审查代码、复跑关键实验并完成声明。不能把自动运行或代写内容认作个人工作。
- 按课程实际要求核实审批、全员贡献、开源和生成式 AI 披露。用指定附件封面作首页，正文按学术论文结构，含引用、局限和个人反思。PDF 按全员姓名和学号依次连接命名，沿用课程示例。给头歌提交一组一份 PDF 与完整工程。不要公开学号、联系方式、密钥或受限材料。
