# 融合建模研究稿与复现入口

本版锁定了三类分析单位：录音日期、传播测距和成对回放实验。正式稿、中文结果与附录均取数自本目录 [results](results)。[英文 LaTeX 论文](../latex/paper_en.pdf) · [中文 LaTeX 论文](../latex/paper_zh.pdf) · [LaTeX 模板与源码](../latex/README.md) · [原审稿 PDF](../Integrated_paper.pdf) · [逐页审稿与答辩问题](英文研究稿逐页审稿.md) · [中文结果](../四问综合报告.md) · [历史方案原文](../融合方案/四问最终建模方案.md) · [逐段修订清单](方案逐段修订清单.md)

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

## 第四问的决策半径

每次抽样在同一模拟新群体中比较三种自然叫声与浪声对照。在 5 至 200 m 的网格上，每隔 0.1 m 同时检查保真度和 ACE。半径取从 5 m 开始逐点满足两项下限的最远距离。第一次失效即终止该段，5 m 即失效记为 0，全网格通过记为 200 m 并标记右删失。结果按三种声型、三个活动情境及一个情境标准化结果分别保存。在项目根目录执行 `python -B final_report/fusion_release/q4/run.py --saved` 可用保存的抽样重做全部决策表。[半径方法与复现](q4/README.md)

基准决策采用三个声学通道等权、行为权重 0.20/0.35/0.45、保真度下限 0.50、ACE 下限 0.08、8 只企鹅，以及按 139 个实验对的活动构成标准化。在无损等渗曲线下，Two-voice 的半径中位数为 169.6 m，2.5% 至 97.5% 分位数为 0 至 172.8 m。传播与行为实验仅能按声型衔接，缺少跨实验共同试次编号。声学损失 20% 是保真度的相对缩减，换算成分贝需要噪声实测。参与比例也需要个体轨迹校准。以上距离用于给定策略下的比较，真实听觉范围或船舶避让距离需另行实测。[策略参数](results/q4_policy.csv) · [半径及其观测支持](results/q4_radius_summary.csv)

## 第四问独立核验的覆盖范围

每个“声型与情境组合”对应三种声型和四种情境输出中的一种，共 12 种。前两行从上游曲线、行为参数与保存的抽样来源独立重建首次失效位置和原因，共 **492,480 个半径**。第三行从已保存的首次失效记录复算各策略汇总。[核验实现](verify_decisions.py) · [核验记录](results/q4_independent_verification.json)

| 核验层次 | 覆盖范围 | 对照内容 |
|---|---|---|
| 主策略直接重建 | 19 项 × 1,600 次 × 12 种组合 = 364,800 | 每次抽样的首次失效网格位置与原因 |
| 补充策略直接重建 | 665 项 × 16 次 × 12 种组合 = 127,680 | 每项使用同一组分层索引，四条行为模型链各取 4 次 |
| 全量汇总复算 | 684 项 × 1,600 次 × 12 种组合 = 13,132,800 条已保存记录，对应 8,208 行半径汇总 | 逐项对照分位数、起点失效与右删失比例、首次失效原因、最长半径并列分摊及交点附近回放数 |

本融合版独立核验与参考包 74 项历史核验分别记录。英文 PDF 为研究稿，预留正式注册队号。
