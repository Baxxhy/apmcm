# 2026 APMCM C 题中英文论文

[英文 PDF](paper_en.pdf) · [中文 PDF](paper_zh.pdf) · [可独立编译的双语源码包](apmcm_bilingual_source.zip)

两份论文均由 XeLaTeX 编译，基于标准 article 文档类及本项目的 [apmcm-paper.sty](apmcm-paper.sty)。A4、11 pt 正文、1 幅建模流程图及 12 幅数据图、独立摘要页和第二页自动目录。正文小节连续排版，图表可以随相邻段落跨页。当前中英文稿各 25 页，均计入摘要、目录、参考文献与附录。研究稿沿用无队号设置，中文版供团队研读；赛方正式论文要求英文。

## 编译与修改

在仓库本目录或解压后的源码目录执行：

~~~sh
python3 build.py --bundle
~~~

输出 paper_en.pdf、paper_zh.pdf 和 apmcm_bilingual_source.zip。独立源码包内含两篇主文件、分章正文、共用表格、文献、两种语言的成品插图、原项目使用的绘图与导表脚本及附录程序。仅排版无需统计数据或 GPU。也可将源码包上传 Overleaf，选择 XeLaTeX，并将 paper_en.tex 或 paper_zh.tex 设为主文件。

本机使用 TeX Live 的 XeTeX、LaTeX Extra、Fonts Recommended 和 Chinese Language 包。中文正文优先选 Noto Serif CJK SC，缺少时使用 TeX Live 的 Fandol。请在 [sections](sections) 编辑相应章节，在 [主文件](paper_en.tex) 中调整摘要和章序。表图使用原生 LaTeX 编号与交叉引用。

## 数值、插图和附录来源

- 在仓库中运行 export_tables.py 可从冻结结果刷新 tables.tex 中的共用表。新加入的逐距误差、配对估计、预测检验、决策与总体平均对照均来自对应分析输出。[查阅冻结结果](../fusion_release/results)
- 在仓库的分析环境中运行 figures_zh.py，可重绘三个原有图组的中英文彩色版本。该脚本需要 Fontconfig、Noto Sans CJK SC、fontTools 及 Cairo 后端。acoustic_details.py、behavior_detail.py 和 decision_detail_plot.py 分别复算与重绘各章补充图。运行 results_graphics.py 可从 Data02 和冻结模型输出重绘采样覆盖气泡图、特征后验区间、带符号误差热图、配对响应增量、响应时延经验累积分布及模拟损失曲线。
- 附录列出一段实际运行的独立复算程序。从仓库根目录执行 python3 final_report/latex/code/reproduce_headlines.py 可检查配对增量、融合目标的端点误差贡献与基准决策半径。独立源码包带有程序文本，运行统计复算另需原始数据与融合结果。完整模型代码与后验另随项目数值版本保存。正式参赛时，使用真实队号、赛事指定文件名及所需完整源代码附录。

## 范文的写作参照

保留了每个实验自己的比较对象和验证单位。DynaMo 作者公开研究版的建模与实验对应关系，启发了本稿将每项模型紧接实测检验；2024 年 A 题的多指标评价，启发了对“预测误差、阈值交点、符合决策标准”三类结论的区分。2025 年 D 题的约束和求解过程提供了第四问描述可行条件的参考。范文用于组织表达，企鹅数据、模型、数值与图表均由本项目提供。[DynaMo 作者研究版](https://github.com/StyoKuok/dynamo/blob/main/public/docs/dynamo-research-paper.pdf) · [赛方历年优秀论文](https://m.saikr.com/contest/notice_detail/48433) · [2025 D 参赛队公开稿](https://github.com/Lecheeel/2025-APMCM-Problems/blob/main/Dapmcm25310543.pdf)
