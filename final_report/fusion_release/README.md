# 融合建模研究稿与复现入口

本版锁定了三类分析单位：录音日期、传播测距和成对回放实验。正式稿、中文结果与附录均取数自本目录 [results](results)。[英文研究稿](../Integrated_paper.pdf) · [中文结果](../四问综合报告.md) · [历史方案原文](../融合方案/四问最终建模方案.md) · [逐段修订清单](方案逐段修订清单.md)

| 主题 | 代码与依据 | 主要结果 |
|---|---|---|
| Q1 检验与分类 | [原始、派生两组特征和三个置换版本](q12/permutations.py)、[锁定的录音日折号](inputs/acoustic_folds.csv)、[训练折拟合与后验](q12/classification.py) | [三版检验](results/q1_permutation_tests.csv)、[分类性能](results/q1_classifier_metrics.csv)、[录音级预测](results/q1_classifier_predictions.csv) |
| Q2 公平比较 | [七次整距离删留](q12/weibull_folds.py)、[相同三通道算术聚合与交点](q12/propagation.py) | [逐单元折外预测](results/q2_oof_predictions.csv)、[三模型指标](results/q2_cv_metrics.csv)、[区间定义和半径](results/q2_ranges.csv) |
| Q3 配对响应 | [设计、随机效应与折外预测目标](q3/README.md)、[完整两套逐行折表](results/q3_folds.csv) | [八状态折外概率](results/q3_cv_predictions.csv)、[新素材与复用素材](results/q3_cv_scores.csv)、[逐日期损失差](results/q3_cv_comparisons.csv)、[时延](results/q3_chain_latency.csv) |
| Q4 联合预测与决策 | [假设与复现说明](q4/README.md)、[抽样来源与哈希](results/q4_metadata.json) | [全部连续半径](results/q4_radius_summary.csv)、[代表点分数与 Pareto](results/q4_scenario_scores.csv)、[达标与无资格情景](results/q4_eligible_ranks.csv)、[原始观测支持](results/q4_observed_support.csv) |
| 图表与校验 | [英文数据与图表模板](manuscript_en.md.in)、[中英文出表器](manuscript.py)、[独立融合核验入口](fusion_verify.py) | [核验范围与误差](results/fusion_verification.json)、[上游证据图](results/fusion_evidence.pdf)、[综合半径图](results/q4_decision_figure.pdf) |

## CPU 复现

在项目根目录运行，Python 包版本见 [requirements.txt](../requirements.txt)。完整重拟合使用本机 C++ 工具链和 CmdStan 2.36.0，以环境变量 CMDSTAN 指定已有安装路径。英文学术研究稿的 PDF 渲染还使用 Pandoc 和 Chromium。快速验证只需 Python 的数值包。

```sh
python -B final_report/fusion_release/fusion_verify.py
python -B final_report/reproduce.py --pdf
python -B final_report/reproduce.py --refit --pdf
```

第一条从 11 份 CSV、固定折表和保存的后验验算融合结果。第二条复用 Q1 分类和各 Stan 参数，重建三版置换、Q2 曲线与指标、Q3 两套折预测、Q4 联合抽样和图表，再验算并生成中英文研究稿。第三条额外从原始数据重新拟合这次新增的 6 份多项分类、7 份逐距离 Weibull 和 19 份分层行为模型（相同训练集共享一个拟合）。标准化、随机种子、日期和抽样索引均有记录。Q2 全数据 Weibull 来自[完整后验](../../问题2_信号衰减与有效通信距离/weibull.npz)，Q3 配对、Hurdle、固定效应 AFT 及完整 Ising 关联表沿用仓库中已复核的分析。[传播方法](q12/README.md) · [行为方法与辅助模型](q3/README.md)

Q4 使用 1,600 个联合抽样，全域从 5 到 200 米，步长 0.1 米。对照与自然声共享同一个新群体效应。代表点使用三个活动情境与情境标准化，另表提供先对新群、新素材积分的总体均值预测。程序在每个抽样中从近向远求首次失效，保存起点未达标、达至域上限和失效原因。所有决策表可以通过 `python -B final_report/fusion_release/q4/run.py --saved` 从保留的抽样重新汇总。

融合版验算独立于参考包的 74 项旧核验。对全部策略验算汇总统计，对 16 项主策略直接重建每个抽样的连续半径，其余策略按链分层抽样重建。代码、数值计算和论文段落可沿本页定位。研究稿按用户要求省略注册队号。
