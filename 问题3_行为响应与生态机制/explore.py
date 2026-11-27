from audit import *
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
rng=np.random.default_rng(2026)
with PdfPages(root/'exploration.pdf') as pdf:
    for col in ['CallType','Context','Distance']:
        d.groupby(col)[flags].mean().plot(marker='o',ylabel='Observed fraction',ylim=(0,1))
        plt.tight_layout();pdf.savefig();plt.close()
    tab=pd.crosstab(d.CallType,d.pattern,normalize='index')
    plt.imshow(tab,aspect='auto');plt.yticks(range(len(tab)),tab.index);plt.xticks(range(8),tab.columns);plt.colorbar(label='Observed proportion');plt.xlabel('Pattern (head, vocal, approach)');plt.tight_layout();pdf.savefig();plt.close()
    for b in beh:
        v=d.loc[d[b+'YesNo'].eq(1),b+'Latency'].sort_values()
        plt.step(v,np.arange(1,len(v)+1)/len(v),label=b)
    plt.legend();plt.xlabel('Seconds until first response');plt.ylabel('Cumulative fraction among responders');plt.tight_layout();pdf.savefig();plt.close()
rows=[]
for b in ['ResponseYesNo',*flags]:
    w=d.pivot(index='expID',columns='Type',values=b)
    delta=(w.call-w.control).values
    v=rng.choice(delta,(5000,len(delta))).mean(1)
    rows.append([b,delta.mean(),*np.quantile(v,[.025,.975])])
pd.DataFrame(rows,columns=['outcome','paired_difference','lo','hi']).to_csv(root/'paired_bootstrap.csv',index=False)
d.groupby(['CallType','Context'])[['VocalNcalls','HeadsUpDuration','ApproachDuration']].agg(['mean','median','max']).to_csv(root/'intensities.csv')
