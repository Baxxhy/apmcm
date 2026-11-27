from integrate import *
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.special import ndtr,logit
def read(name):return pd.read_csv(root/(name+'.csv'))
def table(df):
    def fmt(x):return f'{x:.3f}' if isinstance(x,(float,np.floating)) else str(x)
    return '\n'.join(['| '+' | '.join(map(str,df.columns))+' |','|'+'---|'*len(df.columns)]+['| '+' | '.join(map(fmt,row))+' |' for row in df.itertuples(index=False,name=None)])
t=read('decision');r=read('cei_radius');noise=read('noise_behavior_scenario')
main=t.query("size==8 and scheme=='uncertain' and loss==0")
ex=main.query("context=='commuting' and distance==100 and threshold==0.5")
src=[]
def record(q,measure,key,value,unit,file):
    src.append([q,measure,key,value,unit,file])
q1,q2,q3=paths
for row in pd.read_csv(q1/'kw.csv').query("feature in ['Fpeak','F01']").itertuples():record(1,'Holm omnibus p',row.feature,row.holm,'p','kw.csv')
for row in pd.read_csv(q1/'validation.csv').query("model=='repeated RF'").itertuples():record(1,'two-voice recall',row.model,row.tv,'probability','validation.csv')
for row in pd.read_csv(q2/'ranges.csv').query("weights=='equal' and threshold in ['0.5','0.7']").itertuples():record(2,'fidelity crossing '+row.threshold,row.call,row.median,'m','ranges.csv')
for row in pd.read_csv(q3/'paired_bootstrap.csv').itertuples():record(3,'paired natural-control risk difference',row.outcome,row.paired_difference,'probability difference','paired_bootstrap.csv')
lat=pd.read_csv(q3/'latency.csv')
for row in lat.query("distance==100 and context=='commuting'").itertuples():record(3,'conditional median latency',row.call+' '+row.behavior,row.latency_median,'s','latency.csv')
pd.DataFrame(src,columns='question measure stratum estimate unit source_file'.split()).to_csv(root/'前三问结果汇总.csv',index=False)
# Optional utility for prompt vocal contact: event incidence times the conditional 5-second CDF.
tf=np.load(q3/'latency.npz');ti=rng.choice(len(tf['b']),S,replace=False);rapid=[]
for d,ctx,c in product(distances,contexts,calls):
    row=pd.DataFrame(dict(CallType=[c],Context=[ctx],Distance=[d],Npenguins=[8]))
    pp=outcome(c,ctx,d,8)@patterns
    xx=design(row,1,np.zeros(1),np.zeros(1))[0,:8]
    timely=pp[:,1]*ndtr((logit(5/60)-tf['b'][ti,:,1]@xx)/tf['sigma'][ti,1])
    rapid.append([c,d,ctx,*quant(timely)])
pd.DataFrame(rapid,columns='call distance context lo median hi'.split()).to_csv(root/'vocal_within_5s.csv',index=False)
palette=['#377580','#ad692c','#79559b']
with PdfPages(root/'第四问图集.pdf') as pdf:
    def save(fig):
        fig.tight_layout();pdf.savefig(fig);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(11,3.8),sharey=True)
    for ax,tau in zip(axes,taus):
        dat=main[(main.context=='commuting')&(main.threshold==tau)]
        for c,color in zip(calls,palette):
            g=dat[dat.call==c];ax.plot(g.distance,g['median'],'o-',label=c,color=color);ax.fill_between(g.distance,g.lo,g.hi,color=color,alpha=.14)
        ax.set(title=f'Threshold {tau:.2f}',xlabel='Distance (m)',ylim=(-.02,.8))
    axes[0].set_ylabel('Communication effectiveness index');axes[-1].legend();save(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=True)
    for ax,ctx in zip(axes,contexts):
        g=main[(main.context==ctx)&(main.threshold==.5)]
        for c,color in zip(calls,palette):
            v=g[g.call==c];ax.plot(v.distance,v.Pr_best,'o-',color=color,label=c);ax.plot(v.distance,v.Pr_pareto,'--',color=color)
        ax.set(title=ctx,xlabel='Distance (m)',ylim=(0,1.02))
    axes[0].set_ylabel('Best (solid) / nondominated (dashed)');axes[-1].legend();save(fig)
    fig,axes=plt.subplots(1,3,figsize=(11,4),sharey=True)
    for ax,ctx in zip(axes,contexts):
        for c,color in zip(calls,palette):
            g=r[(r.context==ctx)&(r.threshold==.5)&(r.target==.25)&(r.call==c)]
            ax.plot(g.loss*100,g['median'],'o-',color=color,label=c);ax.fill_between(g.loss*100,g.lo,g.hi,color=color,alpha=.12)
        ax.set(title=ctx,xlabel='Assumed fidelity loss (%)')
    axes[0].set_ylabel('Connected radius (m; capped at 200)');axes[-1].legend();save(fig)
    fig,ax=plt.subplots(figsize=(7,4)); xx=np.arange(3)
    ax.vlines(xx,ex.joint_lower_mean,ex.joint_upper_mean,color=palette,lw=5)
    ax.scatter(xx,ex.joint_product_mean,color='black',label='Conditional independence')
    ax.set_xticks(xx,calls);ax.set_ylabel('Joint probability in the tolerance scenario');ax.set_title('Fréchet interval, 100 m, eight commuting birds');ax.legend();save(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    sel=t.query("context=='commuting' and size==8 and threshold==0.5 and loss==0 and distance==100")
    for c,color in zip(calls,palette):
        g=sel[sel.call==c];ax.plot(g.scheme,g.Pr_best,'o-',color=color,label=c)
    ax.set_ylabel('Posterior best probability');ax.tick_params(axis='x',rotation=15);ax.legend();save(fig)
radius=r.query("context=='commuting' and threshold==0.5 and target==0.25 and loss in [0,0.2]")
ctx_table=main.query("distance==100 and threshold==0.5").pivot(index='context',columns='call',values='Pr_best').reset_index()
bs=read('bootstrap_check').query("distance==100 and threshold==0.5")
report=f'''# When does a penguin call retain acoustic structure and elicit group behavior?

## Scope and design

Question 4 asks for an effectiveness index with explicit ecological weights, a radius for a typical group or a responder-count estimate, environmental sensitivity and habitat-management implications. We used three call types, three contexts and the observed median group size of eight. Sizes two and twenty represent smaller and larger groups within the observed overall range; some context-specific combinations and distance cells are sparsely sampled. We reused posterior draws without refitting earlier models. Q1's class signatures describe the emitted signal. Classifier recall was excluded from the score because human annotation recovery and penguin perception have different endpoints. Q2 estimates water-surface signal similarity. Q3 estimates behavior of encountered groups, including the probability of a reaction to the control.

## Model and partial identification

Let f_m(d,c) be the Q2 Weibull fidelity for spectrogram, linear amplitude spectrum and amplitude envelope. For each posterior draw, compute F=Σ w_m f_m. A stress fraction L gives F_L=(1−L)F. These correlations describe relative structure and have no sound-pressure units. The strict trend-passage probability is the fraction of posterior draws with F_L≥τ.

For an operational decision with tolerance, let T be uniform on [τ−0.05,τ+0.05]. Then q=P(T≤F_L | F_L)=clip((F_L−τ+0.05)/0.10,0,1). The tolerance is an analyst-specified spread in the acceptable threshold. In particular q is not an observed receiver detection probability. Hard thresholds use the indicator directly and provide a sensitivity comparison.

For pattern y=(head,vocal,approach), assign u(y)=0.5 I(any)+0.5 Σ v_j y_j. The first term rewards contact through any visible response; the second values the repertoire elicited. The weights encode an ecological objective. Vigilance emphasizes head raising; recruitment emphasizes approach. The expected utility U=Σ P(y)u(y) uses all eight Q3 pattern probabilities and allows several actions to arise within one encounter. We separately report marginal behaviors, multi-action probability, conditional latency and probability of prompt vocal contact. For the latter we combine the vocal incidence with the fitted conditional time CDF at five seconds. The control is a behavioral baseline; it has no fitted call-specific propagation curve.

Define CEI=qU. It lies between zero and one. It is a decision score. Interpreting the product as the expected utility of a jointly qualified behavioral encounter requires transporting the marginals to the same conditions and assuming the latent qualification and response are conditionally independent. For the binary any-response probability p, a transported joint event has lower and upper limits max(0,q+p−1) and min(q,p), since the overlap cannot exceed either marginal and their union cannot exceed one. We compute both bounds draw by draw. The reported mean endpoints average identification limits over parameter uncertainty; they are distinct from 95% posterior intervals. Unpaired studies cannot identify the dependence within this interval.

We independently sampled 4,000 unique parameter draws from each experiment, retained dependencies among all calls within a model draw, and shared each weight vector across calls. The acoustic and action weights are independent Dirichlet(4,4,4) sensitivity distributions (mean one third), not learned sensory preferences. Equal and emphasized weights and a zero-tolerance rule were evaluated separately. Draw medians and 2.5th/97.5th percentiles summarize the combined model and preference uncertainty. Rank probabilities split exact ties equally. Pareto membership requires absence of a competitor at least as good on fidelity, any response and multiple actions with one strict improvement. These objectives do not require a utility scale but do not generally select a single strategy.

## Results

For eight commuting birds at 100 m and τ=0.50, the default uncertain-weight results are:

{table(ex[['call','lo','median','hi','Pr_best','Pr_pareto','joint_lower_mean','joint_product_mean','joint_upper_mean']])}

Two-voice tends to retain high spectral fidelity; modulated often scores comparably and can benefit from envelope weighting. The difference in estimated behavior alone has weak support. At the same distance and τ=0.70, {main.query("context=='commuting' and distance==100 and threshold==0.7").Pr_all_zero.iloc[0]:.1%} of draws put all three CEIs at zero. Fractional tie credit can then look like a meaningful best probability. The all-zero column is essential when reading the ranking.

Best probabilities across contexts at 100 m, τ=0.50 and size eight:

{table(ctx_table)}

## Radius, count and stress scenarios

We evaluated the CEI on a 5-m grid from 5 to 200 m, the overlap of the two overall experimental distance ranges. The connected radius is the last consecutive grid point from the inner boundary with CEI≥0.25. The cutoffs 0.15 and 0.35 assess decision sensitivity. Zero denotes failure at the first supported distance; 200 denotes right-censoring at the grid boundary. Candidate radius draws use a deterministic quarter subsample of the posterior (1,000 draws). These are model-based interpolations within the overall domain; local call/context support is weaker. Purely acoustic crossing radii, including flags for extrapolation past 256 m, are reported separately.

{table(radius[['call','loss','lo','median','hi','right_censored']])}

The observational unit is a group. Conditional on a qualified responding group of n, let one individual respond plus a fraction ρ of the other n−1 individuals. A scenario mean effective responder count is qp[1+(n−1)ρ] with ρ in 0.25, 0.5 and 1. This sensitivity spans partial to full group participation, under the same conditional-independence coupling. The raw data measure the first responder and group actions; they cannot estimate ρ.

For a response-probability stress scenario we assumed baseline responses in the fraction losing qualification were suppressed, giving p_L=p[1−(q_0−q_L)]. This preserves measured-condition model probability at L=0, is bounded and nonincreasing in degradation. The full range from no suppression to that assumed here is plausible; no intervention effect is identified. The 5%, 10% and 20% losses apply uniformly to correlations. They cannot be converted to vessel noise levels or distances.

## Checks

We recovered the earlier posterior predictive summaries and checked reconstruction of behavior probabilities from raw parameter draws. The baseline joint experiments were unpaired, so no held-out observation can verify the full CEI. See the validation report for model checks, split Monte Carlo results, block bootstrap and scope. The posterior Pareto vs scalar ranking comparison describes different objectives. Uncertainty in the acoustic threshold and weights dominates some close comparisons; weakly supported behavioral rankings should not be interpreted as specialized biological functions.

## Conservation and future experiments

Prioritize quiet intervals around observed foraging aggregations and assess vessel-route or timing changes with comparison sites. Record above-surface background spectra, received call levels, sea state, traffic, group size, context and time-to-response before and after changes. Use monitored search and transit periods to distinguish disturbance from habitat use. Test whether call-band masking and behavior recover following a reversible intervention. Our radius estimates describe similarity and behavior under specified criteria and do not establish a regulatory setback or vessel speed.

A matched study should replay multiple source individuals per type, randomize treatment order and noise conditions, calibrate received signals across distances, and pair each receiver recording with the corresponding group video and trial ID. Record individual responders where feasible, distinguish repeated sightings, balance call/context/distance cells, and measure baseline spontaneous behavior. Predefine perceptual validation of acoustic thresholds and include sites and days held out of validation. These measurements can distinguish masking, detection, behavioral choice and actual recruitment.

[Source experiment](https://ore.eu/article/view/1538) and [archived data](https://zenodo.org/records/21376649).
'''
(root/'第四问英文论文.md').write_text(report)
