# 2026 APMCM C 题中英文 LaTeX 研究稿

英文主文件是 [paper_en.tex](paper_en.tex)，中文主文件是 [paper_zh.tex](paper_zh.tex)。两份研究稿均保持无队号。项目附件提供 Word 摘要模板和 PDF 排版规范，本目录的 [apmcm-paper.sty](apmcm-paper.sty) 据此自建。两版采用 A4、11 pt 正文、独立首页摘要和第二页自动目录。中文版用于团队阅读和审阅，赛事正式论文要求英文。

## 编译

在本目录运行。Python 入口会调用真正的 XeLaTeX，直到目录、总页数、参考文献与交叉引用稳定，再写入两份 PDF。

~~~sh
python3 build.py --bundle
~~~

输出为 paper_en.pdf、paper_zh.pdf 及可独立编译的 apmcm_bilingual_source.zip。源码包内含两篇正文、通用样式、表格、文献和六幅矢量图。解压后可直接执行同一命令。也可在 Overleaf 中上传整包，选择 XeLaTeX，按需将 paper_en.tex 或 paper_zh.tex 设为主文档。

本机部署使用 TeX Live 的 XeTeX、LaTeX Extra、Fonts Recommended 和 Chinese Language 包。中文正文优先使用 Noto Serif CJK SC，缺少该字体时使用 TeX Live 提供的 Fandol。中文图表中已嵌入字体。仅重新排版无需统计软件、原始数据或 GPU。

## 修改与取数

- 章节、公式、交叉引用和图注均可在对应语言的主文件中直接修改。参考文献由 [references.tex](references.tex) 共用。
- [tables.tex](tables.tex) 的 11 张表共用数值，按正文语言选择标签。仓库中的 export_tables.py 调用既有 manuscript_values() 出表函数，可用 `python3 export_tables.py` 从冻结的模型输出刷新此文件。
- 仓库中英文图来自既有研究结果。中文版使用相同图形和数值，将轴标签、图例和说明改成中文。仓库中的 `python3 figures_zh.py` 可重新生成中文图，重绘需要原分析环境、Fontconfig、Noto Sans CJK SC、fontTools 和 Cairo 后端（cairocffi）。源码包已经包含编译所需的成品图和数表。
- 正式参赛时按赛方要求使用真实队号、相应文件名与完整代码附录。如需排印队号，可在主文件加载 apmcm-paper 前设置 \def\TeamNumber{实际注册队号}。
