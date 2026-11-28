"""Reconstruct scores and ranges from saved upstream draws without importing Q4 model code."""
from hashlib import sha256
from itertools import product
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.special import expit

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent


def verify():
    acp,=ROOT.glob("问题2*/results/propagation_posterior.npz")
    bep,=ROOT.glob("问题3*/results/ising_grid.npz")
    q4,=ROOT.glob("问题4*/results/posterior_decisions.npz")
    status={}
    with np.load(acp) as a, np.load(bep) as b, np.load(q4) as d:
        bits=np.array(list(product([0,1],repeat=3)))
        g=b["distances"]
        modes=pd.read_csv(q4.parent/"ace_draw_keys.csv")
        keys=pd.read_csv(q4.parent/"radius_draw_keys.csv")
        saved=d["scores"]
        saved_r=d["radii"]
        ai,bi=d["acoustic_index"],d["behavior_grid_index"]
        assert len(set(ai))==len(ai) and len(set(bi))==len(bi)
        assert np.array_equal(d["behavior_draw_index"], b["draw_index"][bi])
        mu=np.take(a["mu"][ai],pd.Index(a["distance_m"]).get_indexer(g),axis=-1)
        f=np.prod(mu.astype(float)**a["weights"].reshape(1,1,3,1),axis=2)
        callidx = [list(b["calls"]).index(c) for c in ["control","flat","mod","tv"]]
        p=b["probability"][bi,list(b["contexts"]).index("commuting"),list(b["sizes"]).index(8)][:,callidx].astype(float)
        expected=p @ (bits@np.array([.2,.35,.45]))
        gain=expected[:,1:]-expected[:,:1]
        err=0.
        mismatches=0
        for key, cases in modes.groupby(["threshold","loss","mode"]):
            tau,loss,mode=key
            adjusted=(1-loss)*f
            frac=1 if mode=="acoustic_only" else np.minimum(1,expit((adjusted-tau)/.06)/expit((f-.5)/.06))
            score=adjusted*np.maximum(gain*frac,0)
            for i, row in cases.iterrows():
                k=np.where(g==row.distance)[0].item()
                err=max(err,float(np.max(abs(score[:,:,k]-saved[i]))))
            group=keys[(keys.threshold==tau)&(keys.loss==loss)&(keys["mode"]==mode)]
            for i,row in group.iterrows():
                passed=(adjusted>=tau)&(score>=row.floor)
                # Direct first failure, independent of the production cumulative-product algorithm.
                failures=np.concatenate((~passed,np.ones((*passed.shape[:2],1),bool)),axis=2)
                j=np.argmax(failures,axis=2)
                radius=np.choose((j>0).astype(int),[np.zeros_like(j),g[np.maximum(0,j-1)]])
                mismatches+=int((radius!=saved_r[i]).sum())
        assert err<1.e-6 and mismatches==0
        status.update(draws=len(ai),score_max_absolute_error=err,radius_draw_mismatches=mismatches,
                      representative_score_draw_values=int(saved.size),representative_radius_draw_values=int(saved_r.size))
        reference = pd.read_csv(q4.parent/"ace_scenarios.csv")
        t = reference.query("context=='commuting' and size==8 and mode=='acoustic_only' and distance==100 and threshold==.5 and loss==0").set_index("call").loc[["flat","mod","tv"]]
        count_table = pd.read_csv(q4.parent/"participants.csv").query("context=='commuting' and size==8 and distance==100 and mode=='acoustic_only' and threshold==.5 and loss==0 and conditional_fraction==.50").set_index("call").loc[t.index]
        k = int(np.flatnonzero(g==100)[0])
        any_p=1-p[:,1:,k,0]
        multi=p[:,1:,k,:][...,bits.sum(axis=1)>=2].sum(-1)
        obj=np.stack([f[:,:,k],any_p,multi],axis=-1)
        front=np.ones((len(ai),3),bool)
        for left in range(3):
            for right in range(3):
                if left!=right:
                    front[:,right] &= ~((obj[:,left]>=obj[:,right]).all(-1) & (obj[:,left]>obj[:,right]).any(-1))
        np.testing.assert_allclose(front.mean(0),t.pr_pareto,atol=1e-9)
        np.testing.assert_allclose(4*np.median(any_p,axis=0),count_table.expected_individuals_median,atol=2e-7)
        score=f[:,:,k]*np.maximum(gain[:,:,k],0)
        eligible=(f[:,:,k]>=.5)&(score>=.08)
        share=np.zeros_like(score)
        for i in range(len(ai)):
            if eligible[i].any():
                candidates=np.flatnonzero(eligible[i])
                top=score[i,candidates].max()
                winners=candidates[np.abs(score[i,candidates]-top)<=1e-12]
                share[i,winners]=1/len(winners)
        np.testing.assert_allclose(share.mean(0), t.pr_best_eligible, atol=1e-9)
        status.update(recomputed_pareto=True,recomputed_eligible_ranking=True,recomputed_participant_medians=True)
        diagnostic=[]
        mask=(modes.distance==100)&(modes["mode"]=="acoustic_only")&(modes.loss==0)
        for i,row in modes[mask].iterrows():
            sc=saved[i].astype(float)
            ties=np.isclose(sc,sc.max(1,keepdims=True),atol=1e-12,rtol=0)
            wins=ties/ties.sum(1,keepdims=True)
            for c,v in zip(["flat","mod","tv"],wins.T):
                diagnostic.append(dict(threshold=row.threshold,call=c,mean=v.mean(),
                                       split1=v[::2].mean(),split2=v[1::2].mean(),
                                       mc_se=v.std(ddof=1)/np.sqrt(len(v))))
        pd.DataFrame(diagnostic).to_csv(OUT/"rank_monte_carlo.csv",index=False)
    frame=pd.read_csv(q4.parent/"ace_scenarios.csv")
    group=["context","size","distance","threshold","loss","mode"]
    dec=frame.groupby(group)
    assert np.allclose(dec.pr_best.sum(),1)
    assert np.allclose(dec.pr_best_eligible.sum()+dec.pr_none_eligible.first(),1)
    assert frame.pr_pareto.between(0,1).all()
    assert ((frame.ace_lo>=0)&(frame.ace_hi<=1)&(frame.ace_lo<=frame.ace_median)&(frame.ace_median<=frame.ace_hi)).all()
    raw=pd.read_csv(next((ROOT/"data").glob("Data02*")))
    pair=raw.pivot(index="expID",columns="Type",values="ResponseYesNo")
    assert len(pair)==139 and int(pair["call"].sum())==90 and int(pair.control.sum())==18
    rad=pd.read_csv(q4.parent/"connected_radii.csv")
    for _,r in rad.groupby(["context","call","size","mode","floor","threshold"]):
        assert np.all(np.diff(r.sort_values("loss").radius_m_median)<=0)
    participant=pd.read_csv(q4.parent/"participants.csv")
    valid=participant.feasible
    assert (valid==(participant["size"]*participant.conditional_fraction>=1)).all()
    assert participant.loc[~valid,"expected_individuals_median"].isna().all()
    status.update(scenario_rows=len(frame),radius_rows=len(rad),paired_difference=(pair["call"]-pair.control).mean(),
                  unpaired_experiments=True,input_sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in [acp,bep]})
    (OUT/"independent_checks.json").write_text(json.dumps(status,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(status,indent=2,ensure_ascii=False))


if __name__=="__main__":
    verify()
