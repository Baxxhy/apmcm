from features import *
from scipy.special import logit
import matplotlib.pyplot as plt
def fmt(v):
    return f'{v:.3f}' if isinstance(v,(float,np.floating)) else str(v)
def md(d):
    return '\n'.join(['| '+' | '.join(d.columns)+' |','|'+'---|'*len(d.columns)]+['| '+' | '.join(map(fmt,row))+' |' for row in d.itertuples(index=False,name=None)])
scores=pd.read_csv(root/'scores.csv')
name=scores.loc[scores.rmse.idxmin(),'model']
fit=np.load(root/(name+'.npz'))
obs=np.stack([wide.loc[c].values.T for c in types]).reshape(9,7)
lo,hi=np.quantile(fit['rep'],[.025,.975],axis=0)
ppc=pd.DataFrame({'call':np.repeat(types,3),'dimension':dims*3,'covered_of_7':((lo<=obs)&(obs<=hi)).sum(1),'mean_residual':(obs-np.median(fit['mu'],0)).mean(1)})
ppc.to_csv(root/'ppc.csv',index=False)
ranges=pd.read_csv(root/'ranges.csv')
params=pd.read_csv(root/'parameters.csv')
diag=pd.read_csv(root/'diagnostics.csv')
waic=pd.read_csv(root/'waic.csv')
boot=pd.read_csv(root/'bootstrap.csv')
coverage=int(ppc.covered_of_7.sum())
text=fr"""# How far does a penguin contact call retain its acoustic structure?

## Data and estimand

We estimated the distance at which **typical acoustic fidelity** falls through a specified threshold. The experiment replayed three exemplars per call type above calm inland water. The baseline recording at 1 m was compared with repeated recordings at seven distances from 4 to 256 m. For each exemplar, comparisons reused ten reference recordings and up to ten receiver recordings. We summarized 17,550 available coefficients into 63 call-type, representation and distance means. Shared references preclude treating these coefficients as independent animal observations. The available identifiers permit validation by distance. They do not support validation on held-out source animals or estimation of a population variance among identifiable sources.

A spectrogram correlation summarizes time–frequency pattern retention, amplitude-spectrum correlation summarizes the relative distribution of amplitude among frequencies, and envelope correlation describes the temporal modulation of amplitude. All three quantities are dimensionless. At 256 m, two-voice calls have the highest mean spectral correlations but the lowest envelope correlation. A whole-spectrum correlation is invariant to a positive rescaling of amplitude in a normalized comparison. It cannot identify an absolute acoustic attenuation coefficient in dB/m. The first question's Fpeak and F01 markers motivate analysis of specific bands; reconstructing their band energy, trajectories or spectral quartile shifts requires frequency-resolved receiving data. Our supplementary WAV examples have no distance series. Playback responses from Data02 belong to separate field trials and provide no per-recording recognition labels.

## Model

For call c, representation m, and distance d in metres, define

$$
μ_{{cm}}(d)=a_{{cm}}\,2^{{-[(d-4)/h_{{cm}}]^{{k_m}}}},\qquad d\ge4.
$$

The intercept is relative to the 1-m reference but estimated at 4 m, allowing decorrelation already at the first receiver. The additional distance h halves the 4-m fidelity. A shape k above one permits an initially shallow decline followed by faster loss; k=1 yields an exponential comparison. Both are effective decorrelation laws under the observed conditions. Signal energy, spherical spreading and auditory detection thresholds are unobserved.

For the observed cell mean r, logit(r) follows a normal distribution centered at logit(μ) with representation-specific residual SD. Equal weight per cell avoids assigning artificial precision to a reused comparison. Conditional residual independence is a working assumption. Dependence among distances and acoustic representations, as well as unobserved source heterogeneity, limits the interpretation of posterior intervals. They describe conditional trend uncertainty for this experiment.

For each representation, the baseline logit has prior N(1.5,1²) with independent call offsets of SD 0.4. Log h has prior N(log 128,0.8²) with independent call offsets of SD 0.5. Log k has prior N(0,0.4²), shared across calls within representation. These centers put half-distances within the experimental order of magnitude and allow variation on the log scale. Residual SD has a normal(0,0.45²) prior truncated below 0.05 logit units. This floor regularizes sparse distance cells. The initial model allowed additional call-specific shape deviations; its 256-m holdout reached R-hat 1.60, motivating shared shapes. This adaptive simplification makes validation internal rather than a prospective external test.

## Prediction and posterior checks

Both models used four chains with 800 warmup and 1,100 retained draws per chain. Each of seven validation folds removed all nine means for one receiver distance. Predictions concern a new distance-specific mean, not an individual call. The end folds test boundary prediction; the middle folds test interpolation. On pooled held-out predictions:

{md(scores)}

We retained **{name}** by lowest held-distance RMSE. The correlated outcomes within a distance were grouped when scoring WAIC. With only seven blocks, the WAIC warning limits its evidential weight.

{md(waic)}

The 95% posterior predictive intervals cover {coverage}/63 fitted cells. Model diagnostics over full and held-distance fits follow.

{md(diag.groupby('model',as_index=False).agg(max_Rhat=('Rhat','max'),min_bulk=('ESSbulk','min'),min_tail=('ESStail','min'),divergent=('divergences','sum'),depth_hits=('depth_hits','sum')))}

## Functional distances

Our default fidelity is the equal-weight mean of the three modeled correlations. Weighted values remain in the original similarity units. The levels 0.50, 0.60 and 0.70 represent possible, intermediate and reliable acoustic resemblance. They are operational assumptions; they have no direct behavioral calibration. For each posterior draw we numerically inverted the monotone fused curve. Median and central 95% intervals are reported in metres. Crossings below the first receiver are censored at 4 m; crossings beyond 256 m are extrapolations. A relative half-distance targets half the fitted 4-m level and consequently differs from an absolute threshold of 0.5.

{md(ranges.loc[ranges.weights=='equal',['threshold','call','lo','median','hi','above_256']])}

## Sensitivity and interpretation

The CRITIC weight for metric m is proportional to its cell-mean SD times the summed dissimilarity (1−correlation) to all metrics. Full-series weights are 0.302, 0.282 and 0.416 in spectrogram, spectrum and envelope order. We also tested spectral emphasis, envelope emphasis and uncertainty about the common weights via Dirichlet(2,2,2). These scenarios evaluate decision sensitivity. Physical propagation curves were fit separately before fusion. The weights have no behavioral supervision. With only three summaries per call-distance and a shared distance trend, a fitted latent-factor loading would mainly reflect covariance along distance and would need measurement-invariance and error-dependence assumptions to represent perceptual importance. Independent sensory calibration would allow a meaningful test of that interpretation.

Median 0.50 crossing distances by fusion scenario:

{md(ranges[(ranges.threshold=='0.5')&ranges.weights.isin(['equal','critic','spectrum emphasis','envelope emphasis','uncertain'])].pivot(index='weights',columns='call',values='median').reset_index())}

The broad result is earlier loss of composite resemblance for flat calls. For the remaining two types, the leading call depends on the recognition criterion and emphasis on frequency versus envelope. A longest-range label should always specify both. The raw 256-m endpoint and the fitted crossing are different estimands.

To stress-test the individual attenuation scales we applied all 128 sign patterns of a distance-block wild residual bootstrap in logit space. Within each distance, the same sign perturbs every representation and call, retaining the residual vector's cross-component pattern. Each pseudo-dataset is refit by penalized nonlinear least squares per curve. This auxiliary fit allows a separate shape per curve; its percentiles quantify scale sensitivity to distance-level deviations under a symmetric residual assumption, not a Bayesian interval or between-animal sampling error. Seven blocks give limited resolution.

{md(boot[boot.parameter=='half_scale_m'])}

The data support comparisons of acoustic persistence under the tested playback conditions. Recognition by a live penguin may depend on context, masking and which features carry the message. The most informative next measurement would pair calibrated receiver WAVs at each distance with recorded source and repetition IDs, then record perceptual responses to the same received stimuli.

**Sources.** [Original experiment](https://ore.eu/article/view/1538) and [archived data](https://zenodo.org/records/21376649). Numerical results above are our analysis of the supplied competition files.
"""
(root/'第二问论文.md').write_text(text)
