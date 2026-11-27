from analysis import *
def table(df):
    return '\n'.join(['| '+' | '.join(map(str,df.columns))+' |','|'+'---|'*len(df.columns)]+['| '+' | '.join(f'{x:.3f}' if isinstance(x,float) else str(x) for x in row)+' |' for row in df.itertuples(index=False,name=None)])
v=pd.concat([pd.read_csv('validation.csv'),pd.read_csv('bayes_validation.csv')])
v=v[~v.model.str.contains('minus')]
p=pd.read_csv('posterior.csv')
diag=pd.read_csv('diagnostics.csv')
pp=pd.read_csv('ppc.csv')
section='''## Out-of-sample performance and posterior uncertainty

Each row reports pooled held-out predictions. The repeated design includes 324 predictions for 108 calls; date holdout includes one prediction per call.

'''+table(v)+'''

Each log-odds contrast below compares one standard deviation of the named predictor with all other features fixed. The baseline is flat. The final fit used four chains with 400 warmup and 600 retained draws per chain.

'''+table(p)+'''

The full-fit convergence diagnostics are shown below. Across all fits the largest R-hat was %.4f, the smallest bulk ESS was %.0f and the total number of divergent transitions was %d.

'''%(diag.max_Rhat.max(),diag.min_bulkESS.min(),diag.divergences.sum())+table(diag.tail(1))+'''

Posterior predictive checks compare observed class totals against simulated totals conditioned on the measured features. Coverage of these totals checks aggregate class frequencies; individual discrimination is evaluated by the held-out confusion matrices.

'''+table(pp)
path=Path('第一问论文.md')
path.write_text(path.read_text().split('## Out-of-sample performance')[0].rstrip()+'\n\n'+section+'\n')
fig,ax=plt.subplots(figsize=(7,4))
for j,(c,g) in enumerate(p.groupby('vs_flat')):
    yy=np.arange(len(g))+.16*j
    ax.errorbar(g['mean'],yy,xerr=[g['mean']-g.lo95,g.hi95-g['mean']],fmt='o',label=c+' vs flat')
ax.axvline(0,color='gray',lw=1);ax.set(yticks=np.arange(len(features))+.08,yticklabels=features,xlabel='Standardized log-odds contrast (95% credible interval)');ax.legend();savefig('posterior_effects')
