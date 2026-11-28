"""Produce a reproducible Chinese report and two vector figure sheets."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from weights import OUT,ROOT,CALLS,CHANNELS,DIST,GRID

COLORS=["#21618A","#C25A13","#167A68"]
STYLES=["-","--","-."]
MARKERS=["o","s","^"]


def plot_all(r,score,ppc):
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                         "pdf.fonttype":42,"axes.labelcolor":"#202b32"})
    with np.load(OUT/"propagation_posterior.npz") as interface:
        mu=interface["mu"]; fidelity=interface["fidelity"]; w=interface["weights"]
    fig,axes=plt.subplots(2,2,figsize=(8.6,6.1),sharex=True,sharey=True,layout="constrained")
    for j,ax in enumerate(axes.flat):
        for c,call in enumerate(CALLS):
            values=mu[:,c,j] if j<3 else fidelity[:,c]
            low,median,high=np.quantile(values,[.025,.5,.975],axis=0)
            ax.fill_between(GRID,low,high,color=COLORS[c],alpha=.13,linewidth=0)
            ax.plot(GRID,median,color=COLORS[c],linestyle=STYLES[c])
            cells=ppc[ppc.call==call].pivot(index="distance_m",columns="channel",values="observed_mean")[CHANNELS]
            # The observational points use the same equal-template estimand as the fit.
            if j<3:
                pts=cells.iloc[:,j].to_numpy()
            else:
                pts=np.exp(np.log(cells.to_numpy())@w)
            ax.scatter(DIST,pts,s=17,marker=MARKERS[c],facecolors="white",edgecolors=COLORS[c],linewidth=.8)
        ax.set_title(["Spectrogram","Amplitude spectrum","Envelope","Weighted geometric fidelity"][j],loc="left")
        ax.set_xscale("log",base=2);ax.set_xticks(DIST,DIST);ax.set_ylim(0,1);ax.grid(axis="y",alpha=.15)
    axes[1,0].set_xlabel("Propagation distance (m)");axes[1,1].set_xlabel("Propagation distance (m)")
    for ax in axes[:,0]: ax.set_ylabel("Correlation / fidelity")
    handles=[Line2D([],[],color=co,marker=m,ls=ls,markerfacecolor="white",label=c) for co,m,ls,c in zip(COLORS,MARKERS,STYLES,CALLS)]
    axes[0,0].legend(handles=handles,loc="lower left",frameon=False)
    fig.savefig(OUT/"propagation_curves.pdf");plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(9.5,3.5),layout="constrained")
    ax=axs[0]
    for c,call in enumerate(CALLS):
        z=r[(r.rule=="combined")&(r.call==call)].sort_values("threshold")
        y=np.arange(len(z))+.16*(c-1); med=z.median_m.to_numpy()
        ax.errorbar(med,y,xerr=np.vstack([med-z.low_m,z.high_m-med]),fmt=MARKERS[c],
                    color=COLORS[c],label=call,capsize=2,ms=4,lw=1)
    ax.set_yticks([0,1,2],["0.50","0.60","0.70"]);ax.set_ylabel("Fidelity threshold")
    ax.set_xlabel("Effective distance (m)");ax.set_title("A   Conditional distance intervals",loc="left")
    ax.legend(frameon=False,fontsize=8);ax.grid(axis="x",alpha=.18)
    ax=axs[1]
    s=score.sort_values("cell_mean_rmse")
    ax.barh(np.arange(len(s)),s.cell_mean_rmse,color=["#167A68"]+["#8798A2"]*(len(s)-1))
    for i,(_,row) in enumerate(s.iterrows()): ax.text(row.cell_mean_rmse+.002,i,f"{row.cell_mean_rmse:.3f}",va="center",fontsize=8)
    ax.set_yticks(range(len(s)),s.model);ax.invert_yaxis();ax.set_xlim(0,s.cell_mean_rmse.max()*1.25)
    ax.set_xlabel("RMSE for template-balanced mean");ax.set_title("B   Leave-one-distance-out prediction",loc="left")
    fig.savefig(OUT/"ranges_validation.pdf");plt.close(fig)


def table(rows):
    def format_cell(value):
        if isinstance(value,(float,np.floating)):
            return f"{value:.3f}"
        return str(value)
    header="| "+" | ".join(str(col) for col in rows.columns)+" |"
    rule="| "+" | ".join(["---"]*len(rows.columns))+" |"
    body=["| "+" | ".join(format_cell(value) for value in row)+" |" for row in rows.itertuples(index=False,name=None)]
    return "\n".join([header,rule,*body])


def write_report():
    r=pd.read_csv(OUT/"effective_ranges.csv");w=pd.read_csv(OUT/"weights.csv")
    a=pd.read_csv(OUT/"auc.csv");diag=pd.read_csv(OUT/"stan_diagnostics.csv")
    score=pd.read_csv(OUT/"model_comparison.csv");ppc=pd.read_csv(OUT/"posterior_checks.csv")
    audit=pd.read_csv(OUT/"block_audit.csv")
    balanced=audit.groupby(["call","channel","distance_m"])["mean"].mean().rename("balanced_mean").reset_index()
    points=ppc.merge(balanced,on=["call","channel","distance_m"])
    points["observed_mean"]=points.balanced_mean
    plot_all(r,score,points)
    rn=r[r.rule=="combined"][["call","threshold","low_m","median_m","high_m","prob_no_cross_at_4","prob_farthest_tie_split"]].copy()
    rn.columns=["声型","阈值","下限 m","中位数 m","上限 m","4 m 未达标概率","距离最长概率"]
    weights=w[w.rule!="equal"][["rule","channel","weight","block_lo","block_hi"]].copy()
    weights.columns=["赋权法","通道","权重","块重采样下限","块重采样上限"]
    scores=score.copy();scores.columns=["模型","留出格数","通道均值 RMSE","通道均值 MAE","单条系数覆盖率","平均区间宽度","融合 RMSE"]
    aa=a[a.rule=="combined"].drop(columns="rule").copy();aa.columns=["声型","AUC 下限 m","AUC 中位数 m","AUC 上限 m","AUC 最高概率"]
    p=pd.read_csv(OUT/"hill_parameters.csv");p=p[p.parameter=="absolute_midpoint_m"].drop(columns="parameter")
    p.columns=["声型","通道","半衰减位置下限 m","中位数 m","上限 m"]
    ranges=r.pivot_table(index=["rule","threshold"],columns="call",values="median_m")
    check=[]
    for name in ["equal","block_bootstrap_refit","crossed_repeat_sensitivity"]:
        for tau in [.5,.7]:
            if (name,tau) in ranges.index:
                check.append([name,tau,*ranges.loc[(name,tau),CALLS].values])
    check=pd.DataFrame(check,columns=["方案","阈值",*CALLS])
    text=f"""# 第二问 · 声信号传播衰减与有效通信距离

在三类叫声和七个实测距离间，Hill–Beta 对留出距离的通道均值预测 RMSE 为 {score.iloc[0].cell_mean_rmse:.3f}。综合保真度阈值 0.50 下，双声型的距离中位数为 151 m，调制型为 134 m。阈值提高至 0.70 时，调制型为 58 m，双声型为 40 m。双声型有约 21% 的抽样在最近的 4 m 已达不到严格标准。此处的阈值表示对录音相似性的要求；与企鹅听觉、辨识能力之间的联系仍待实验标定。

## 观测与模型

Data03–11 含 3 声型、3 通道、7 距离和每表 300 行。4、8、16、32、64、128、256 m 都以 1 m 录音为参考。审计读到 {int(audit.n.sum()):,} 个有效原始系数；{int(audit.n_missing.sum()):,} 格缺失。范围 {audit.minimum.min():.3f}–{audit.maximum.max():.3f}，全部位于开区间 (0,1)，Beta 似然直接使用原始尺度。缺失值仅从相应层的对数充分统计量中扣除，未填零。距离越远时部分整组录音缺失，结论条件于可用记录。

按题定每类叫声依次 100 行作为一个模板块，三个模板块在设计中等权。原始表仅标距离，没有模板键或参考／接收录音 ID。每个块形如最多 10×10 对相关，缺失均表现为完整十元组。本次解释条件于百行块划分，行列方向和跨距离个体身份均无法核实。

对每一声型、通道分别拟合 $L+(U-L)/(1+((d-4)/h)^s)$。上限取 $U$，下限取 $L$，$h$ 为自 4 m 起计的半衰减尺度，实际中点为 $4+h$。Beta 精度按通道估计；logit 尺度加入同一模板的随机截距，以及同一模板×距离下三通道共享的录音场次随机截距。原始 Beta 对数密度在每个“模板×距离×通道”内取平均后累加，每格贡献相当于一个观测。该保守复合似然保留原始 Beta 形状，又避免把至多100个相关系数都计作独立重复。后验区间是此工作模型条件下的广义贝叶斯区间。衰减参数先验、参数约束和截距先验见 hill_beta.stan。报告曲线对三个已采样模板等权，对新的共同场次效应作七点 Gauss–Hermite 积分。

在重复结构敏感性模型中，将每个完整的 $r×10$ 观测矩形展开成两组局部重复编号，按 logit 相关的交叉行、列随机截距及残差分解方差。对块内均值计算有效样本量，同时以较少一侧的重复数封顶。该敏感性模型在每格使用 5–10 个等效观测，并重新运行四链 Stan。它依赖局部十元组代表重复录音的附加假设，不要求同一行号跨距离或跨声型对应同一基声。原始方差分量见 repeat_effects.csv。

## 权重、距离及不确定性

CRITIC 在同尺度的三个相关系数上按标准差乘以绝对相关的非冗余度求权重。熵权在同一组等权“声型×模板×距离”均值上按信息差计算。两套权重几何组合后归一，以 $F=\u220f_j \u03bc_j^{{w_j}}$ 融合，所有声型共用权重。2,000 次 Bootstrap 在各声型内部整体抽取三个百行模板块，每次同时保留块内的全部通道与距离。连续变量的有效独立来源每类只有三个模板，百分位数描述有限样本与排序敏感性。

{table(weights)}

有效距离在 [4,256] m 搜索，用相邻 1 m 网格的保真度作线性插值。4 m 即未达标编码 0，含义为观测范围内未出现有效距离；全程达标编码 256，表示交点位于范围右侧。下表固定组合权重，使用 2,000 组等间隔保留的后验预测。距离区间按 2.5% 和 97.5% 分位数报告。

{table(rn)}

{table(p)}

积分 $AUC=\u222b_4^{{256}}F(d)\u2009dd$ 的单位为米，除以 252 m 可得实测范围内的平均保真度。双声型与调制型的 AUC 区间重叠。

{table(aa)}

等权会使调制型和双声型在 0.70 的中位距离几乎相同。若仅用声谱图，双声型在三个阈值的中位距离均居首；只用包络，三个声型在 0.70 的中位距离均为 0。完整结果保存于 effective_ranges.csv。模板 Bootstrap 的曲线按重采样模板均值重拟合带弱先验惩罚的 Hill 点估计，再用本次重估的权重融合；其区间描述设计敏感性，与 Stan 后验各自报告。

{table(check)}

## 留一距离验证与后验预测

七次验证分别留出一个完整距离，三个声型、三个通道和所有模板一同留出。按声型×距离的三个模板平权，计算 63 个通道均值及其合并误差。每一折均在训练距离内重新确定融合权重。Weibull 和指数均调用原仓库分层 logit–Gaussian 的 decay.stan，从训练折重新采样。GAM 在 logit 响应及 log2 距离上采用惩罚自然三次样条，训练折内 GCV 选平滑参数，边界线性延拓。单调回归在两端取最近训练值。跨距离误差含留出 4 m 或 256 m 的边界预测。

所有模型的区间覆盖率针对留出的单条原始相关系数，先按模板平权再平均各验证格。Hill 的预测抽取新场次和 Beta 单条系数；层级 Weibull 及指数结合参数抽样和训练块加权经验残差，其他基线采用训练残差分位数。旧报告的 100% Weibull 覆盖率针对格均值，不能与本表的单条系数覆盖率直比。固定旧 Weibull 预测、只切换为模板平权真值时，原 RMSE 0.081312 变为 0.080772；新表使用模板平权训练并对潜在均值取后验期望。

{table(scores)}

主模型和七个留距模型均使用 4 链，每链预热 1,000 次、保留 1,000 次。主模型最大 R̂ 为 {diag.loc[diag.fit=='full','max_rhat'].iloc[0]:.5f}，最小 bulk ESS 为 {diag.loc[diag.fit=='full','min_bulk_ess'].iloc[0]:.0f}。主模型和七个留距模型均无发散及树深上限命中。整体后验预测检验的单条系数平均覆盖率为 {ppc.raw_coverage.mean():.1%}。预测均值与实测均值、每个距离的区间及覆盖率保存于 posterior_checks.csv。拟合区间偏宽、远端有效模板少，区间覆盖与留距点误差需合读。

## 图与第四问接口

propagation_curves.pdf 展示三个通道和综合保真度，空心点为实测模板等权均值，阴影为 95% 后验区间。ranges_validation.pdf 展示有效距离及留距 RMSE。

propagation_posterior.npz 可用 NumPy 加载。distance_m 含 4–256 m 的 253 个网格点；calls 为 Flat、Modulated、Two-voice；channels 为 spectrogram、amplitude spectrum、envelope。mu 的形状是 (2000,3,3,253)，fidelity 是固定 weights 的几何融合，形状为 (2000,3,253)。weight_draws 的每行是一个模板块重抽样的三通道联合权重，三个分量相加为 1。权重重抽样与给定原始数据拟合的 Stan 参数分别产生。stan_draw 对应原始后验抽样的从零开始序号。

## 复现

在本问目录设置好 Python 3.12+ 与 CmdStan 之后，依次运行以下命令。使用 NumPy ≥2.0、SciPy、pandas、Scikit-learn、CmdStanPy、Matplotlib。Stan 可执行文件在系统临时目录按源代码哈希缓存。旧版入口 python fit.py 继续复现原分析；新主入口为 python fit.py --upgrade。

```bash
python fit.py --upgrade
```
"""
    (OUT/"第二问升级报告.md").write_text(text,encoding="utf-8")


if __name__=="__main__":
    write_report()
