"""Assemble manuscript tables, the English research draft and the Chinese results from one results directory."""
import json
from pathlib import Path
from string import Template
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
R=HERE/"results"
DEST=HERE.parent
CALLS=["flat","mod","tv"]
LABEL={"flat":"Flat","mod":"Modulated","tv":"Two-voice","control":"Waves",
       "published":"Published","regenerated":"Regenerated","new_track":"New","existing_track":"Reusable",
       "commuting":"Commuting","after":"After feeding","searching":"Searching","standardized":"Standardized",
       "prior":"Training prior","ridge":"Ridge","random_forest":"Random forest","shrinkage_LDA":"Shrinkage LDA","Bayesian_multinomial":"Bayesian multinomial"}


def csv(key):
    return pd.read_csv(R/(key+".csv"))


def table(columns, rows):
    return "\n".join("| "+" | ".join(map(str,r))+" |" for r in [columns,["---"]*len(columns),*rows])


def triplet(frame, key, digits=1):
    t=frame.set_index("call").loc[CALLS,key]
    return " / ".join(f"{v:.{digits}f}" for v in t)


def manuscript_values():
    d={}
    tests=csv("q1_permutation_tests")
    specs=["raw6_primary","derived6_new","derived6_legacy"]
    rows=[]
    for name,label in zip(specs,["Raw six · primary","Derived six · sensitivity","Derived six · legacy"]):
        v=tests[tests.version==name].set_index("test")
        p=v.loc["PERMANOVA"]; t=v.loc["PERMDISP"]
        rows.append([label,f"{int(p.n_permutations):,}",f"{p.F:.4f}",f"{p.p:.4f}",f"{p.R_squared:.4f}",f"{t.p:.4f}"])
    d["versions"]=table(["Space and implementation","Permutations","Pseudo-F","Permutation p","R²","Dispersion p"],rows)
    raw=tests.query("version=='raw6_primary'").set_index("test")
    d.update(q1p=f"{raw.loc['PERMANOVA','p']:.4f}",q1r2=f"{raw.loc['PERMANOVA','R_squared']*100:.2f}%",q1disp=f"{raw.loc['PERMDISP','p']:.3f}")
    basic=csv("q1_descriptive").set_index(["call","feature"])
    entries=[]
    for f,units in [("Duration","s"),("F01","Hz"),("Fpeak","Hz"),("Q25","Hz"),("Q50","Hz"),("Q75","Hz"),("F02","Hz"),("PulseRate","pulses/s")]:
        line=[f+" ("+units+")"]
        counts=[]
        for c in CALLS:
            v=basic.loc[(c,f)]
            precision=2 if f=="Duration" else 1
            line.append(f"{v['median']:.{precision}f} [{v.q25:.{precision}f}, {v.q75:.{precision}f}]" if v.n else "Unmeasured")
            counts.append(str(int(v.n)))
        entries.append([*line, "/".join(counts)])
    d["descriptive"]=table(["Feature","Flat","Modulated","Two-voice","n (F/M/T)"],entries)
    metrics=csv("q1_classifier_metrics")
    d["classification"]=table(["Model","Accuracy","Bal. acc.","Macro-F1","Log loss","Recall F / M / T"],[
        [LABEL[r.model],f"{r.accuracy:.3f}",f"{r.balanced_accuracy:.3f}",f"{r.macro_f1:.3f}",f"{r.log_loss:.3f}",
         " / ".join(f"{x:.2f}" for x in (r.flat,r.mod,r.tv))] for r in metrics.itertuples()])
    univ=csv("q1_univariate")
    peak=univ.query("feature=='Fpeak' and contrast=='flat-mod'").iloc[0]
    d.update(peakp=f"{peak.holm:.4f}",peakdelta=f"{peak.effect:.3f}")
    coef=csv("q1_bayes_coefficients")
    def ci(row):
        return f"{row['median']:.2f} [{row.low:.2f}, {row.high:.2f}]"
    d["peakcoef"]=ci(coef.query("feature=='Fpeak' and vs_flat=='mod'").iloc[0])
    d["f01coef"]=ci(coef.query("feature=='F01' and vs_flat=='tv'").iloc[0])
    q2=csv("q2_cv_metrics")
    names=["isotonic","weibull","exponential"]; show=["Isotonic","Weibull","Exponential"]
    rows=[]
    for name,label in zip(names,show):
        t=q2[q2.model==name].set_index(["scope","target"])
        vals=[label]
        for scope,targ in [("all","channel"),("all","equal_arithmetic"),("interior","equal_arithmetic"),("endpoints","equal_arithmetic")]:
            m=t.loc[(scope,targ)]
            vals.append(f"{m.mae:.4f} / {m.rmse:.4f}")
        rows.append(vals)
    d["q2metrics"]=table(["Model","63 channel means","21 fused means","15 interior fused","6 endpoint fused"],rows)
    d["q2rmses"]=" / ".join(f"{v:.4f}" for v in q2.query("target=='channel' and scope=='all'").set_index("model").loc[names,"rmse"])
    # All three scopes use the same call-by-distance target and acoustic weights.
    fused = q2.query("target == 'equal_arithmetic' and model in ['isotonic','weibull']").copy()
    fused["sse"] = fused.n * fused.rmse**2
    sums = fused.pivot(index="scope", columns="model", values="sse")
    excess = sums["isotonic"] - sums["weibull"]
    d["endpoint_share"] = f"{100 * excess['endpoints'] / excess['all']:.1f}%"
    for scope, tag in [("interior","interior_rmse"), ("endpoints","endpoint_rmse")]:
        m = fused[fused.scope == scope].set_index("model")
        d[tag] = " / ".join(f"{m.loc[k,'rmse']:.4f}" for k in ["isotonic","weibull"])
    ranges=csv("q2_ranges"); rows=[]
    for tau in [.5,.6,.7]:
        for name,label in zip(names[:2],show):
            g=ranges[(ranges.threshold==tau)&(ranges.model==name)].set_index("call")
            rows.append([f"{tau:.2f}",label,*[f"{g.loc[c,'range_m']:.1f} [{g.loc[c,'lower_m']:.1f}, {g.loc[c,'upper_m']:.1f}]" for c in CALLS]])
    d["q2ranges"]=table(["Threshold","Curve","Flat (m)","Modulated (m)","Two-voice (m)"],rows)
    for model in names[:2]:
        for tau,lab in [(.5,"lo"),(.7,"hi")]:
            d[f"{model}_{lab}"]=triplet(ranges[(ranges.model==model)&(ranges.threshold==tau)],"range_m")
    pair=csv("q3_paired_effects").query("outcome=='ResponseYesNo'").iloc[0]
    d.update(risk=f"{100*pair.difference:.1f}",risklo=f"{100*pair.bootstrap_low:.1f}",riskhi=f"{100*pair.bootstrap_high:.1f}",
             bayesrisk=f"{100*pair.bayes_median:.1f} [{100*pair.bayes_low:.1f}, {100*pair.bayes_high:.1f}]",
             mcnemar=f"{pair.mcnemar_exact:.2g}")
    beh=csv("q3_cv_scores").query("subset=='all'")
    rows=[]
    for scheme in ["published","regenerated"]:
        s=beh[beh.scheme==scheme].set_index(["model","target"])
        for model,label in [("empirical","Empirical"),("ridge_chain","Ridge chain"),("chain","Hierarchical chain"),("ising","Ising")]:
            new=s.loc[(model,"new_track")]
            known=s.loc[(model,"existing_track")]
            rows.append([LABEL[scheme],label,f"{new.joint_log_loss:.4f}",f"{known.joint_log_loss:.4f}",f"{new.brier_joint:.4f}",f"{new.brier_any:.4f}"])
    d["q3cv"]=table(["Date partition","Model","Loss, new track","Loss, reuse if seen","Joint Brier, new","Any Brier, new"],rows)
    cmp=csv("q3_cv_comparisons").query("model=='ising' and reference=='chain' and target=='new_track' and metric=='log_loss'").set_index("scheme")
    for scheme in cmp.index:
        m=cmp.loc[scheme]
        d["diff_"+scheme]=f"{m.difference:.4f} [{m.lo_date_boot:.4f}, {m.hi_date_boot:.4f}]"
    orders=csv("q3_order_scores").query("scheme=='published' and order=='HVA'").set_index("interaction")
    d.update(common=f"{orders.loc[False,'joint_log_loss']:.4f}",interaction=f"{orders.loc[True,'joint_log_loss']:.4f}")
    scenarios=csv("q3_scenario_probabilities").query("context=='commuting' and group_size==8 and distance_m==100")
    names=["control",*CALLS]
    rows=[]
    for c in names:
        sel=scenarios[scenarios.call==c].set_index("measure")
        rows.append([LABEL[c],*[f"{sel.loc[f'p{k:03b}','mean']:.3f}" for k in range(8)],str(int(sel.n_call_context_distance.iloc[0]))])
    d["patterns"]=table(["Stimulus",*[f"{k:03b}" for k in range(8)],"Trials"],rows)
    latency=csv("q3_chain_latency").query("context=='commuting' and group_size==8")
    rows=[]
    for c in CALLS:
        for dist in [50,100,150]:
            s=latency[(latency.call==c)&(latency.distance_m==dist)].set_index("behavior")
            cells=[f"{s.loc[k,'p60_mean']:.2f} / {s.loc[k,'rmst_mean_s']:.1f}" for k in ["HeadsUp","Vocal","Approach"]]
            rows.append([LABEL[c],dist,*cells,int(s.n_context_distance.iloc[0]),
                         "/".join(str(int(s.loc[k,"observed_events"])) for k in ["HeadsUp","Vocal","Approach"])])
    d["latency"]=table(["Call","Distance (m)","Head-up","Vocal","Approach","Trials","H/V/A events"],rows)
    cond=latency.dropna(subset=["modeled_conditional_mean_s"]).drop_duplicates("behavior").set_index("behavior")
    d["condmeans"]=" / ".join(f"{cond.loc[b,'modeled_conditional_mean_s']:.2f}" for b in ["HeadsUp","Vocal","Approach"])
    aux=csv("q3_secondary_cv")
    a=aux[aux.metric.eq("conditional_median_MAE_s")].pivot(index="behavior",columns="model",values="value")
    d["mae"]="; ".join(f"{b} {a.loc[b,'cure_AFT']:.2f} vs {a.loc[b,'call_incidence_pooled_time']:.2f}" for b in ["HeadsUp","Vocal","Approach"]).replace("; ",", ")
    hc=aux.query("behavior=='Vocal' and metric=='intensity_log_loss'").set_index("model")
    d["countloss"]=f"{hc.loc['hurdle','value']:.3f} and {hc.loc['hurdle_poisson','value']:.3f}"
    hs=csv("q3_hurdle_scenarios").query("context=='commuting' and group_size==8 and distance==100 and model=='hurdle' and pre_vocal==0")
    rows=[]
    for c in names:
        g=hs[hs.call==c].set_index("measure")
        rows.append([LABEL[c],*[f"{g.loc[b,'overall_mean_median']:.2f}" for b in ["HeadsUpDuration","VocalNcalls","ApproachDuration"]]])
    d["intensity"]=table(["Stimulus","Head-up duration (s)","Vocal calls","Approach duration (s)"],rows)
    edge=csv("q3_ising_edges").query("group_size==8 and context=='commuting' and distance==100 and call=='tv' and pair=='H_V'").iloc[0]
    d["edge"]=f"{edge.logOR_median:.2f} [{edge.logOR_lo:.2f}, {edge.logOR_hi:.2f}]"
    rr=csv("q4_radius_summary").query("utility=='ecological' and group_size==8 and floor==.08")
    ss=csv("q4_scenario_scores").query("utility=='ecological' and group_size==8 and distance_m==100")
    base="propagation=='isotonic_blocks' and threshold==.5 and loss==0 and behavior_mapping=='fixed'"
    def radii(m,t,loss,mode,ctx="standardized"):
        return rr[(rr.propagation==m)&(rr.threshold==t)&(rr.loss==loss)&(rr.behavior_mapping==mode)&(rr.context==ctx)]
    d["rbase"]=triplet(rr.query(base+" and context=='standardized'"),"radius_m_median")
    d["rloss"]=triplet(radii("isotonic_blocks",.5,.2,"fixed"),"radius_m_median")
    d["rcontract"]=triplet(radii("isotonic_blocks",.5,.2,"contract"),"radius_m_median")
    d["rwbase"]=triplet(radii("weibull_posterior",.5,0,"fixed"),"radius_m_median")
    d["rstrict"]=triplet(radii("isotonic_blocks",.7,0,"fixed"),"radius_m_median")
    d["rwstrict"]=triplet(radii("weibull_posterior",.7,0,"fixed"),"radius_m_median")
    d["near"]="/".join(f"{100*v:.1f}%" for v in radii("isotonic_blocks",.5,0,"fixed").set_index("call").loc[CALLS,"pr_near_fail"])
    rows=[]
    for name,model,t,loss,mode in [("Reference / isotonic","isotonic_blocks",.5,0,"fixed"),("Reference / Weibull","weibull_posterior",.5,0,"fixed"),
          ("Strict / isotonic","isotonic_blocks",.7,0,"fixed"),("Strict / Weibull","weibull_posterior",.7,0,"fixed"),
          ("20% loss / acoustic only","isotonic_blocks",.5,.2,"fixed"),("20% loss / contraction","isotonic_blocks",.5,.2,"contract")]:
        g=radii(model,t,loss,mode).set_index("call")
        rows.append([name,*[f"{g.loc[c,'radius_m_median']:.1f} [{g.loc[c,'radius_m_p025']:.1f}, {g.loc[c,'radius_m_p975']:.1f}]" for c in CALLS]])
    d["rtable"]=table(["Scenario","Flat (m)","Modulated (m)","Two-voice (m)"],rows)
    g=ss.query(base)
    rows=[]
    for ctx in ["commuting","searching","after","standardized"]:
        sub=g[g.context==ctx]
        rows.append([LABEL[ctx],triplet(sub,"p_any_median",2),triplet(sub,"ace_median",3),triplet(sub,"pr_best",2),triplet(sub,"pr_pareto",2)])
    d["ctx"]=table(["Activity","P(any)","ACE","P(best score)","P(Pareto)"],rows)
    d["scores100"]=triplet(g[g.context=="standardized"],"ace_median",3)
    d["best100"]=triplet(g[g.context=="standardized"],"pr_best",3)
    d["front100"]=triplet(g[g.context=="standardized"],"pr_pareto",3)
    d["lossresponse"]=triplet(ss.query("propagation=='isotonic_blocks' and context=='standardized' and threshold==.5 and loss==.2 and behavior_mapping=='contract'"),"p_any_median",3)
    d["baseresponse"]=triplet(g[g.context=="standardized"],"p_any_median",3)
    d["participants"]=triplet(csv("q4_participants").query(base+" and group_size==8 and utility=='ecological' and context=='standardized' and share==.5 and distance_m==100"),"individuals_median",2)
    policy = csv("q4_policy").query("utility=='ecological' and group_size==8 and threshold==0.7 and floor==0.08 and loss==0 and behavior_mapping=='fixed' and propagation=='isotonic_blocks'").policy_id.item()
    eligible = csv("q4_eligible_ranks").query("policy_id==@policy and context=='standardized' and distance_m==100").set_index("call")
    strict_tv = ss.query("propagation=='isotonic_blocks' and context=='standardized' and threshold==.7 and loss==0 and behavior_mapping=='fixed' and call=='tv'").iloc[0]
    for key, value in {"strict_none":eligible.loc["tv","pr_none_eligible"], "strict_tv_front":strict_tv.pr_pareto,
                       "strict_tv_best":strict_tv.pr_best, "strict_tv_eligible":eligible.loc["tv","pr_best_eligible"]}.items():
        d[key] = f"{100*value:.1f}%"
    checks = json.loads((R / "q4_independent_verification.json").read_text())
    d.update(verify_main=f"{checks['all_draw_radii']:,}", verify_supp=f"{checks['supplementary_radii']:,}",
             verify_total=f"{checks['all_draw_radii'] + checks['supplementary_radii']:,}",
             verify_rows=f"{checks['radius_summary_rows']:,}")
    dr=csv("q3_diagnostics"); dp=csv("q2_fold_diagnostics"); dg=csv("q1_bayes_diagnostics")
    d.update(q3rhat=f"{dr.rhat_max.max():.4f}",q3ess=f"{dr.bulk_ess_min.min():.0f}",q3tail=f"{dr.tail_ess_min.min():.0f}",
             q2rhat=f"{dp.max_rhat.max():.4f}",q1rhat=f"{dg.max_rhat.max():.4f}")
    mc=csv("q4_monte_carlo")
    d.update(mcse=f"{100*mc.shuffle_mcse.max():.2f}",half=f"{100*mc.absolute_half_sample_difference.max():.2f}")
    return d


def build():
    d=manuscript_values()
    for template,output in [("manuscript_en.md.in","Integrated_paper.md"),("findings_zh.md.in","四问综合报告.md")]:
        (DEST/output).write_text(Template((HERE/template).read_text()).substitute(d).strip()+"\n",encoding="utf-8")


if __name__=="__main__":
    build()
