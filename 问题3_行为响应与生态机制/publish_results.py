"""Render the Q3 analysis and the checkable numerical results after date validation."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from ising_predict import BEHAVIORS, CALLS, RESULTS


def read(name,**options):
    return pd.read_csv(RESULTS/(name+".csv"),**options)


def md_table(frame,digits=3):
    def fmt(x):
        return "—" if pd.isna(x) else f"{x:.{digits}f}" if isinstance(x,(np.floating,float)) else str(x)
    lines=["| "+" | ".join(frame.columns)+" |","| "+" | ".join(["---"]*len(frame.columns))+" |"]
    lines += ["| "+" | ".join(map(fmt,row))+" |" for row in frame.itertuples(index=False,name=None)]
    return "\n".join(lines)


def publish():
    paired=read("paired_effects");js=read("joint_js")
    raw=read("ising_scenarios",dtype={"outcome":str});cent=raw.query("context=='commuting' and group_size==8 and distance==100")
    pp=read("ising_ppc",dtype={"pattern":str});sec=read("date_cv_secondary_scores")
    scores=read("date_cv_joint_scores");lat=read("cure_latency_scenarios")
    strength=read("hurdle_scenarios");pp2=read("intensity_survival_ppc")
    diag=pd.concat([pd.read_csv(f) for f in sorted(RESULTS.glob("*_diagnostics.csv"))
                    if f.name!="sampler_diagnostics.csv"],ignore_index=True)
    diag.to_csv(RESULTS/"sampler_diagnostics.csv",index=False)
    colors=["#777777","#266f81","#b9722f","#755394"]
    pattern_names=[format(i,"03b") for i in range(8)]
    with PdfPages(RESULTS/"behavior_figures.pdf") as pdf:
        def finish(fig):
            fig.tight_layout();pdf.savefig(fig,bbox_inches="tight");plt.close(fig)
        fig,ax=plt.subplots(figsize=(8.2,4))
        for i,call in enumerate(CALLS):
            t=cent[cent.call.eq(call)].set_index("outcome").loc[pattern_names]
            x=np.arange(8)+(i-1.5)*.13
            ax.errorbar(x,t["median"],yerr=np.array([t["median"]-t.lo,t.hi-t["median"]]),color=colors[i],fmt="o",ms=4,capsize=2,label=call)
        ax.set(xticks=np.arange(8),xticklabels=pattern_names,xlabel="Pattern (head, vocal, approach)",ylabel="Group probability",title="Ising posterior, 8 commuting birds at 100 m")
        ax.legend();finish(fig)
        fig,axes=plt.subplots(1,3,figsize=(10.6,3.6),sharey=True)
        for ax,ctx in zip(axes,["commuting","after","searching"]):
            t=raw.query("group_size==8 and outcome=='any' and context==@ctx")
            for i,call in enumerate(CALLS):
                g=t[t.call.eq(call)].sort_values("distance")
                ax.plot(g.distance,g["median"],"o-",label=call,color=colors[i]);ax.fill_between(g.distance,g.lo,g.hi,color=colors[i],alpha=.12)
            ax.set(xlabel="Playback distance (m)",title=ctx,ylim=(0,1))
        axes[0].set_ylabel("Probability of any response");axes[-1].legend(fontsize=8);finish(fig)
        fig,axes=plt.subplots(1,3,figsize=(10.6,3.6))
        t=lat.query("context=='commuting' and distance==100 and group_size==8")
        for ax,col,xlab in zip(axes,["p60_median","t_given_event_median","rmst_median"],["Event by 60 s","Median onset if observed (s)","Restricted mean wait (s)"]):
            for j,beh in enumerate(BEHAVIORS):
                g=t[t.behavior.eq(beh)].set_index("call").loc[CALLS]
                ax.plot(np.arange(4),g[col],"o-",label=beh)
            ax.set(xticks=np.arange(4),xticklabels=CALLS,title=xlab);ax.tick_params(axis="x",labelrotation=20)
        axes[0].legend(fontsize=8);finish(fig)
        conf=read("date_cv_calibration")
        fig,axes=plt.subplots(1,2,figsize=(9.0,3.6))
        axes[0].plot([0,1],[0,1],"--",color=".65")
        for _,g in conf.groupby("model"):
            axes[0].plot(g.predicted_any,g.observed_any,"o-",label=g.model.iloc[0],ms=3)
        axes[0].set(xlim=(0,1),ylim=(0,1),xlabel="Predicted any-response probability",ylabel="Observed fraction")
        axes[0].legend(fontsize=7)
        for i,call in enumerate(CALLS):
            g=pp[pp.call.eq(call)];x=np.arange(8)+(i-1.5)*.12
            axes[1].vlines(x,g.lo,g.hi,color=colors[i],alpha=.7)
            axes[1].scatter(x,g.observed,c=colors[i],s=11,label=call)
        axes[1].set(xticks=np.arange(8),xticklabels=pattern_names,ylabel="Observed counts / 95% predictive interval");axes[1].tick_params(axis="x",labelrotation=45)
        finish(fig)
    main=diag[~diag.model.str.contains("datefold")]
    chosen=cent.query("outcome in ['any','multiple','all']").pivot(index="call",columns="outcome",values="median").loc[CALLS,["any","multiple","all"]].reset_index()
    ltable=lat.query("context=='commuting' and distance==100 and group_size==8")[["call","behavior","events","p60_median","t_given_event_median","rmst_median"]]
    s_table=strength.query("context=='commuting' and distance==100 and group_size==8 and model=='hurdle'")[["call","measure","unit","positive_mean_median","overall_mean_median"]]
    check=read("date_cv_prediction_sets").query("nominal_mass==.90")
    cvsec=sec[sec.metric.isin(["conditional_median_MAE_s","intensity_log_loss"])].pivot(index=["behavior","metric"],columns="model",values="value").dropna(axis=1,how="all").reset_index()
    diff=read("date_cv_joint_comparisons").query("metric=='log_loss' and reference=='previous_Bayesian_chain'").iloc[0]
    outliers=diag.loc[(diag.rhat_max>1.01)|(diag.divergences>0)|(diag.depth_limit>0),"model"].tolist()
    tscore=scores.set_index("model").joint_log_loss
    rank="低于" if tscore.Ising < tscore.previous_Bayesian_chain else "高于"
    report=f"""# 第三问　海上回放后的群体反应

139 个企鹅群各接受一次自然叫声和一次海浪对照。自然声后 90 群在 60 秒内出现行为，对照后有 18 群。只响应自然声、只响应对照、两种都响应、两种都无响应分别为 74、2、16、47 群。受试单位是企鹅群，每种动作可能由不同成员发起。

## 自然声相对海浪的增量

配对比例差为 {paired.difference[0]:.3f}，2,000 次实验对重采样的 95% 区间为 [{paired.bootstrap_low[0]:.3f}, {paired.bootstrap_high[0]:.3f}]，精确 McNemar p={paired.mcnemar_exact[0]:.3g}。用 Dirichlet(½,½,½,½) 先验拟合同群两次刺激的四格联合分布，对应总体风险差的后验中位数为 {paired.bayes_median[0]:.3f}，95% 可信区间为 [{paired.bayes_low[0]:.3f}, {paired.bayes_high[0]:.3f}]。八种行为组合的 Jensen–Shannon 散度为 {js.JS_bits[0]:.3f} bit。逐组随机交换自然声与对照标签，在 9,999 次置换中得到 p={js.paired_permutation_p[0]:.4f}。分声型比较均使用同一批群的对照，三个置换检验另作 Holm 校正。

## 哪些行为共同出现

分别拟合三项行为的混合 Logistic，再用含三条边的条件 Ising 模型估计完整联合分布。各行为的场参数以及三条关联参数包含自然声、声型、活动情境及其交互、对数距离和对数群规模。较弱识别的边及交互接受更强的零中心正态收缩。概率由八个状态的能量精确归一。单次实验及自然录音素材的高斯随机截距处理重复测量，Ising 中同一截距同时作用于三项场参数。唯一的海浪录音由对照截距表示。新群、新自然录音的预测使用 13 点 Gauss–Hermite 积分。边系数是给定协变量、第三种行为及随机效应后的条件对数优势比。

下表为 100 米、8 只、通行情境的后验中位数。multiple 为至少两项行为，all 为三项同时在该群出现。

{md_table(chosen)}

同一条件下，与海浪对照比较，平直声使“抬头和发声、没有靠近”概率升高约 0.178，双声部使“仅发声”升高约 0.235。调制声的“三项均出现”增量约 0.079。每个结果的逐项区间及跨自然声型比较分别见 ising_control_contrasts.csv 和 ising_call_contrasts.csv。由于三类自然声在不同群测试，比较自然声型需共同标准化，八种组合之差也不能解释成同一只企鹅的行为顺序。

## 强度和首次响应

Hurdle 的第一部分拟合行为是否发生，第二部分拟合正强度，两部分各自含实验群和自然声素材随机效应。四条 VocalYesNo=0 且有叫声的记录按反应标志计零，并在发声两个方程中加入 log(1+播放前叫声数)。鸣叫次数用零截断负二项，并与零截断 Poisson 对照。抬头和靠近时长以整数秒记录，用零截断负二项描述潜在秒数，预测与似然均将 60 秒视为顶码。四条抬头和七条靠近记录位于这一上界。该建模选择允许潜在持续时间超窗。时长指群内观测到的行为跨度，计数指叫声个数。

下表固定 8 只、通行、100 米、播放前鸣叫数为全表中位数，列出发生该行为时的正强度均值及含零的总体均值。对照未记录靠近，因此其条件正强度留空。

{md_table(s_table)}

混合治愈 Weibull 模型令 π 为易响应群体比例，易响应者的时间尺度和 π 各由声型、距离、规模和情境解释。形状参数按行为估计。由 S(t)=1−π+π exp[−(t/λ)^k] 得 60 秒事件率 1−S(60)。临近 0 的九次即时抬头按 [0,0.5] 秒区间处理，未响应记录于 60 秒右删失。输出同时给出一个群在窗内已响应时的首个事件中位数，以及 ∫₀⁶⁰S(t)dt。有限观察窗无法单独验证“永久不响应”或窗外时间分布。该生存回归未额外加入群/音轨随机截距，配对结构通过主要效应估计与整日期留出评估。

{md_table(ltable)}

表中 events 为同声型、情境、精确距离下所有规模的实测事件数。样本不足时模型通过其他条件共享信息。cure_latency_scenarios.csv 分别标出原始零事件和未测试条件，含三种情境、三种群规模和 50、100、150 米的完整区间。海浪在全数据中从未引发靠近，其条件时延留空。

## 日期外预测

12 个实验日整体分成 5 折，每对实验始终在同折。所有贝叶斯比较模型在各训练折重新采样，包括用相同日期重跑的原条件链。岭条件链和按声型平滑的经验先验在相同训练折估计。两种贝叶斯联合模型均积分预测新群、新自然声素材。联合对数损失与 Brier 均以小为优。Ising 的联合对数损失{rank}原条件链。固定折外预测、按日期整簇重采样，两者每次试验损失差的 95% 区间为 [{diff.lo_date_bootstrap:.3f}, {diff.hi_date_bootstrap:.3f}]。区间仅反映这 12 个留出日期的组成变化。

{md_table(scores)}

八种组合按预测概率降序累加至 90% 形成预测集合，平均集合长度受行为组合类别数及其离散性影响。

{md_table(check)}

不同模型按相同观察单位比较窗内事件的条件中位数误差、含零计数/秒数的预测对数损失；所有误差和样本数保存在 date_cv_secondary_scores.csv。表中留空代表该度量未用于相应模型。

{md_table(cvsec)}

## 核验及使用范围

全数据的 {len(main)} 个模型及 {len(diag)-len(main)} 个日期留出拟合均使用 4 链，每链预热 1,000 次，正式采样至少 1,000 次。主拟合最大 R-hat 为 {main.rhat_max.max():.5f}，最小 bulk ESS 为 {main.bulk_ess_min.min():.0f}，主拟合发散合计 {main.divergences.sum()}。全部拟合中的诊断例外为 {", ".join(outliers) if outliers else "无"}。32 个声型×模式计数中 {pp.covered.sum()} 个落于 95% 后验预测区间内。强度和生存模型有 {pp2.covered.sum()}/{len(pp2)} 项样本内检查覆盖观测值，各项列于 intensity_survival_ppc.csv。分支正强度均值以当前模型假定的顶码和零截断为条件。行为组合和响应率均为群级观测，海区和季节外的预测仍缺独立数据。

第四问使用 ising_grid.npz 的 1,000 组共同后验抽样，轴为抽样、情境、规模、声型、距离、HVA 位码。原始参数在 ising_draws.npz，函数 ising_predict.predict 支持其他正距离和规模。全部结果表和图集 behavior_figures.pdf 位于本目录。"""
    (RESULTS/"第三问建模结果.md").write_text(report,encoding="utf-8")


if __name__=="__main__":
    publish()
