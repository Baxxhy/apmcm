# 2026 APMCM C 题 · 非洲企鹅海上通信

[英文 LaTeX 论文](final_report/latex/paper_en.pdf) · [中文 LaTeX 论文](final_report/latex/paper_zh.pdf) · [双语 LaTeX 源码包](final_report/latex/apmcm_bilingual_source.zip) · [中文研究结果](final_report/四问综合报告.md) · [四问结论与数值来源](final_report/fusion_release/最终结果口径核对.md) · [前版研究稿的逐页审稿与答辩问题](final_report/fusion_release/英文研究稿逐页审稿.md) · [模型、代码、数据表与复现命令](final_report/fusion_release/README.md)

三项实验分别提供叫声测量、传播相关系数和配对回放行为。正式融合版统一使用录音日期留出、七个传播距离留出及两套固定回放日期折。联合模型比较同一群、同一情境、同一距离下自然声相对于海浪对照的行为收益。

| 问题 | 正式模型 | 结果入口 |
|---|---|---|
| Q1 声学结构 | 原始六维、日期内置换与跨日分类 | [多变量检验的三个版本](final_report/fusion_release/results/q1_permutation_tests.csv) |
| Q2 传播 | 三通道等权保序、分层 Weibull 和指数对照 | [同折误差](final_report/fusion_release/results/q2_cv_metrics.csv) |
| Q3 行为 | 分层八状态条件链、Ising 关联与配对响应 | [两套折、两种声轨预测目标](final_report/fusion_release/results/q3_cv_scores.csv) |
| Q4 决策 | 配对 ACE、连续半径和三目标 Pareto | [逐情境半径和失效概率](final_report/fusion_release/results/q4_radius_summary.csv) |

[融合方案原文](final_report/融合方案/四问最终建模方案.md) · [逐段修订清单](final_report/fusion_release/方案逐段修订清单.md) · [本轮独立核验](final_report/fusion_release/results/fusion_verification.json) · [先前 Hill–Ising 版本](https://github.com/Baxxhy/apmcm/tree/6b5d8395bb1541110e29d309363bdf71098668a9)
