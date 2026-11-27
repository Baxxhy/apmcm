from predictions import *
def fmt(v):
    return f'{v:.3f}' if isinstance(v,(float,np.floating)) else str(v)
def md(frame):
    return '\n'.join(['| '+' | '.join(map(str,frame.columns))+' |','|'+'---|'*len(frame.columns)]+['| '+' | '.join(map(fmt,row))+' |' for row in frame.itertuples(index=False,name=None)])
def read(n):return pd.read_csv(root/(n+'.csv'))
q=read('probabilities')
ref=q.query("distance==100 & group_size==8 & context=='commuting'")
coef=read('coefficients')
lat=read('latency')
diag=read('diagnostics')
cv=read('cv').groupby('model')[['logloss','brier_any']].mean().reset_index()
cv.to_csv(root/'cv_scores.csv',index=False)
tc=read('time_cv');tc['absolute_error']=(tc.observed-tc['median']).abs()
tm=tc.groupby('behavior').absolute_error.agg(['size','mean','median']).reset_index()
main=ref.pivot(index='call',columns='outcome',values='median').reset_index()
stable=read('sensitivity').query("outcome=='Any'").pivot(index='call',columns='model',values='median').reset_index()
p=read('joint_ppc');inside=((p.observed>=p.lo)&(p.observed<=p.hi)).sum()
lcheck=read('latency_ppc')
ct=read('contrasts').query("distance==100 and context=='commuting'")
natural=ct[(ct.reference!='control')&ct.outcome.isin(labels)]
strict=natural[(natural.lo>0)|(natural.hi<0)]
combs=ct[ct.outcome.astype(str).str.match('^[01]{3}$') & ((ct.lo>0)|(ct.hi<0))]
rank=ref[ref.outcome=='Multiple'].sort_values('median',ascending=False)
edges=read('coupling').query("model=='main'")
tab=lat.query("context=='commuting'")[['call','distance','behavior','observed_n','observed_events','latency_lo','latency_median','latency_hi','no_response_median']]
context=q.query("distance==100 and group_size==8 and outcome=='Any'").pivot(index='call',columns='context',values='median').reset_index()
dist=q.query("group_size==8 and context=='commuting' and outcome=='Any'").pivot(index='call',columns='distance',values='median').reset_index()
group=q.query("distance==100 and context=='commuting' and outcome=='Any'").pivot(index='call',columns='group_size',values='median').reset_index()
pair=read('paired_bootstrap')
positive=coef.query("model=='main' and (coefficient=='distance50' or coefficient=='log2_size')")
f=read('sensitivity'); cc=read('conditions') if False else None
txt=f'''# Responses of foraging penguin groups to sound playback at sea

## Experimental question and estimands

We compared the frequency, combinations and timing of head raising (H), vocalizing (V) and approaching (A) within 60 seconds of playback. The unit is the encountered group. Each of 139 encounters contributed one natural-call and one control presentation. The three natural stimuli were assigned to different groups. Their comparisons therefore rely on measured-context adjustment. Distances and group sizes can change between paired presentations. Group sizes ranged from 1 to 40; the requested reference size was eight. A recorded event refers to the first responding bird, so a probability refers to the group. Different birds may perform different behaviors.

Natural calls induced 90 responses in 139 presentations compared with 18 in 139 controls. Seventy-four pairs responded only to calls and two only to controls. The 5,000-resample paired bootstrap, drawing entire encounters, gave the following absolute differences:

{md(pair)}

Observed combination counts (HVA order):

{md(pd.read_csv(root/'patterns.csv',dtype=str))}

## Response occurrence and pattern likelihood

For binary responses y=(H,V,A), use the exact chain factorization P(y|x,u,v)=P(H|x,u,v) P(V|H,x,u,v) P(A|H,V,x,u,v). Each factor is Bernoulli with logit equal to a behavior-specific linear predictor plus encounter and natural-track intercepts. Fixed predictors are a constant, natural vs control, modulated and two-voice deviations from flat, context contrasts with commuting, (distance−100)/50 and log2(group size/8). Add natural-by-context and type-by-distance terms; the later factors include preceding behaviors and their interactions with natural playback. The order defines a probability factorization only. Summing the eight pattern probabilities gives any desired marginal. The baseline codes constrain the natural/control distance slopes to agree for flat and control; natural-type distance deviations are estimated for modulated and two-voice. A common group and track propensity is a parsimonious dependence assumption. Conditional group and track effects follow centered Gaussians with half-normal SD priors (0.7 and 0.5). The single fixed control track has no random intercept. Population predictions integrate both applicable Gaussian intercepts by nine-point Gauss–Hermite quadrature before combining draws.

All coefficient priors are zero-centered Gaussian; SDs are 2 for intercepts, 1.6 for the natural effect, 0.8 for natural-type deviations, 1 for the two contexts and preceding behaviors, 0.55 for distance, size and natural-by-context, 0.35 for type-by-distance and 0.5 for natural-by-preceding-behavior interactions. Shrinkage preserves estimability with zero control approaches. Priors are set on the physical predictor units specified above. The streamlined baseline shrinks interactions to near zero. The prior sensitivity fit multiplies non-intercept scales by 0.65.

For a new group of eight commuting birds at 100 m, posterior median probabilities are:

{md(main)}

Multiple denotes at least two of the three behaviors. The highest point estimate for multiple behaviors belongs to {rank.iloc[0].call}; the estimate is {rank.iloc[0]['median']:.3f}. We obtained {len(strict)} natural–natural marginal risk differences whose pointwise 95% intervals excluded zero across the five outcomes at this setting. These are exploratory contrasts with no multiplicity adjustment. Significant-by-interval pattern contrasts at this setting, if present, are shown below. All comparisons and intervals are available in contrasts.csv.

{md(combs[['call','reference','outcome','lo','median','hi']])}

Edges of the exploratory association graph are conditional log odds ratios calculated from the joint probabilities, with the third behavior fixed absent, after marginalizing shared random effects. Sparse patterns produce wide intervals. The graph summarizes group-level co-occurrence across a stimulus and has no within-bird or causal interpretation. Control combinations involving approach have no empirical support. Our model estimates natural/control differences in coupling but pools the interaction of each preceding behavior across natural types. Stimulus-specific conditional coupling among the three natural types cannot be precisely separated with these data.

## Context, group size and distance

Estimated probabilities of any behavior for eight birds at 100 m:

{md(context)}

For commuting groups of eight by distance (m):

{md(dist)}

For commuting groups at 100 m by group size:

{md(group)}

The pointwise log-odds coefficients below report the baseline distance term per 50 m and size term per doubling of group size. The vocal equation conditions on head raising; the approach equation conditions on head raising and vocalizing. The marginal probabilities above integrate this association.

{md(positive[['behavior','coefficient','lo','median','hi']])}

## Finite-window latency

All trials ended at the same 60-s horizon. A biological never-response fraction and an unrestricted late-response tail are weakly identified. We instead estimate the window event probability p_j from the joint occurrence model and the first response time conditional on an event within the window. Specifically log(T/(60−T))=xβ_j+σ_j ε, ε standard normal. Its conditional median is 60 logistic(xβ_j). This accelerated model acts on time odds; exp(β) multiplies time odds, not seconds. On 0<t<60 the group event-free curve is 1−p_j Φ((logit(t/60)−xβ_j)/σ_j). At the horizon its left limit is 1−p_j. No permanent cure fraction is extrapolated. Positive times are modeled at their recorded resolution, and recorded zero latencies contribute interval likelihood P(T≤0.5 s), an explicit rounding assumption. Time coefficients have priors N(−2,1.5²) for intercepts and N(0,0.55²) for slopes; σ has a half-normal(0,1.5) prior. Separate occurrence and conditional time fits factor the finite-window likelihood. The time component pools across encounters conditional on recorded covariates. Few paired trials have two positive times for the same behavior. This simplification can understate between-group timing uncertainty.

Representative conditional predictions in seconds, with pointwise 95% posterior intervals:

{md(tab.fillna('unobserved'))}

The complete latency.csv includes all three contexts, observed support, probabilities of no response with intervals and the alternative coding of nine discrepant event records. observed_n is the count at the exact context, stimulus and distance, across observed group sizes. A zero-event cell remains marked as such even if partial pooling permits a conditional model estimate. Control approaches had zero events throughout; the latency is indeterminate. Vocal counts and behavior durations quantify intensity; descriptive summaries by stimulus and context are in intensities.csv. A silent or still group may nevertheless have perceived the playback.

## Checks and scope

Four chains per fit used 800 warmup and 1,300 retained draws. Across all fits maximum R-hat was {diag.Rhat.max():.4f}, minimum bulk/tail ESS {diag.bulkESS.min():.0f}/{diag.tailESS.min():.0f}, with {diag.divergences.sum():.0f} divergent transitions. The occurrence check replicated group and track effects with the observed membership and sequentially sampled all three behaviors; {inside}/32 observed pattern counts fell in pointwise 95% replication intervals. Conditional latency checks follow.

{md(lcheck)}

All presentations of an encounter were held together in four validation folds. Lower joint log loss and any-response Brier score are preferable. Group and natural-track effects were integrated at prediction, including for previously seen tracks. Scores concern predictions of individual presentation outcomes in a new encounter.

{md(cv)}

Held-out conditional latency absolute errors in seconds:

{md(tm)}

Interaction and prior sensitivity at the reference scenario, probability of any response:

{md(stable)}

KM steps and fitted event-free curves are compared over covariates actually observed within each stimulus in figures.pdf. All administrative censoring is at 60 s, so the empirical KM curve before that point equals one minus the cumulative event count divided by the number of presentations. Priors and partial pooling permit finite occurrence estimates for sparse cells. These should be interpreted alongside empirical counts and grouped predictive error.

## Integrating the three experiments

Question 1 identified peak frequency as a flat/modulated discriminator but found limited two-voice recall using shared features. Question 2 estimated similar-sound ranges under calm surface conditions. For the 0.50 composite threshold, flat, modulated and two-voice median ranges were 104, 147 and 160 m, while at 0.70 their medians were 42, 62 and 51 m. Our 50–150 m behavior scenarios span several of these crossings. The field outcome varies with context, and a threshold crossing does not imply a corresponding disappearance of response. The experiments lack matched receiver spectra, trial-specific fidelity and animal IDs. They support modular comparison of patterns, not a causal mediation coefficient, an auditory threshold estimate or a claim about Fpeak-band persistence. Future work could calibrate received sound at the animals' position, measure background sound and extend follow-up, with source and group identifiers shared between acoustic and behavioral records.

[Experimental methods and observation window](https://ore.eu/article/view/1538)
'''
(root/'第三问英文论文.md').write_text(txt)
