from predictions import *
from scipy.stats import binomtest
rows=[];diffs=[]
for model in ['main','simple','tight']:
    f=draws(model)
    for c in types:
        vals={}
        for dist in [50,100,150]:
            vals[dist]=outcomes(distribution(f,scenario(c,'commuting',dist,8))[:,0])
        for k,l in enumerate(labels):
            rows.append([model,c,l,*interval(vals[150][:,k]-vals[50][:,k])])
        if model=='main':
            # Explore the range from Q2 by comparing the closest representative distances.
            for k,l in enumerate(labels):
                diffs.append([c,l,*interval(vals[100][:,k]-vals[50][:,k]),*interval(vals[150][:,k]-vals[100][:,k])])
summary(rows,'model call outcome','distance_contrasts')
pd.DataFrame(diffs,columns='call outcome lo50_100 median50_100 hi50_100 lo100_150 median100_150 hi100_150'.split()).to_csv(root/'distance_steps.csv',index=False)
# Independent audit of assumptions and extraction of potential size/distance extrapolation.
conditions=[]
for c,ctx in product(types,contexts):
    g=d[(d.CallType==c)&(d.Context==ctx)]
    for dist in [50,100,150]:
        conditions.append([c,ctx,dist,dist<g.Distance.min() or dist>g.Distance.max(),g.Npenguins.min()<=8<=g.Npenguins.max()])
pd.DataFrame(conditions,columns='call context distance beyond_observed_dist size_within_range'.split()).to_csv(root/'scenario_support.csv',index=False)
