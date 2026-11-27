from predictions import *
from itertools import combinations
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
from scipy.stats import binomtest
def run():
    # Conditional associations marginal over new random effects, conditional on third behavior absent.
    effects=[];sensitivity=[]
    for tag in ['main','simple','tight']:
        f=draws(tag);ps={}
        for c in types:
            row=scenario(c,'commuting',100,8);p=distribution(f,row)[:,0];ps[c]=p
            for j,k in combinations(range(3),2):
                idx1=4>>j;idx2=4>>k
                edge=np.log(p[:,idx1+idx2]*p[:,0]/(p[:,idx1]*p[:,idx2]))
                effects.append([tag,c,beh[j],beh[k],*interval(edge)])
            for label,v in zip(labels,outcomes(p).T):
                sensitivity.append([tag,c,label,*interval(v)])
    summary(effects,'model call first second','coupling')
    summary(sensitivity,'model call outcome','sensitivity')
    # Matched KM and model mixture curves averaged over the conditions actually observed.
    rows=[]
    f={k:v[::10] for k,v in draws('main').items()}
    tf={k:v[::10] for k,v in draws('latency').items()}
    for c in types:
        sub=d[d.CallType==c]
        p=distribution(f,sub)@patterns
        xx=design(sub,0,sub.Distance*0,sub.Distance*0)[:,:8]
        for j,b in enumerate(beh):
            if not sub[flags[j]].any():continue
            mu=tf['b'][:,:,j]@xx.T
            for t in np.linspace(.5,59.9,61):
                observed=1-(sub[flags[j]].eq(1)&sub[b+'Latency'].le(t)).mean()
                sf=(1-p[:,:,j]*ndtr((logit(t/60)-mu)/tf['sigma'][:,j,None])).mean(1)
                rows.append([c,b,t,observed,*interval(sf)])
    summary(rows,'call behavior time km','km_check')
def figures():
    q=pd.read_csv(root/'probabilities.csv')
    ref=q.query("distance==100 and group_size==8 and context=='commuting'")
    joint=pd.read_csv(root/'joint.csv',dtype={'pattern':str})
    cmap=['#3c5365','#288b83','#c56e32','#8362a4']
    with PdfPages(root/'figures.pdf') as pdf:
        def done(fig):
            fig.tight_layout();pdf.savefig(fig);plt.close(fig)
        def bars(ax,sub,x='call'):
            xx=np.arange(len(sub));v=sub['median']
            ax.errorbar(xx,v,yerr=[v-sub.lo,sub.hi-v],fmt='o',capsize=3,color='#286f75');ax.set_xticks(xx,sub[x],rotation=20)
        fig,axes=plt.subplots(1,3,figsize=(10,3.8))
        for ax,b in zip(axes,beh):
            bars(ax,ref[ref.outcome==b]);ax.set(title=b,ylim=(0,1),ylabel='60 s probability')
        fig.suptitle('Matched settings: commuting, eight birds, 100 m');done(fig)
        for axis in ['distance','group_size']:
            fig,axes=plt.subplots(1,3,figsize=(11,3.7))
            for ax,b in zip(axes,beh):
                sub=q[(q.context=='commuting')&(q.outcome==b)&((q.group_size==8) if axis=='distance' else (q.distance==100))]
                for color,(c,g) in zip(cmap,sub.groupby('call',sort=False)):
                    ax.plot(g[axis],g['median'],'o-',label=c,color=color);ax.fill_between(g[axis],g.lo,g.hi,color=color,alpha=.1)
                ax.set(title=b,xlabel=axis,ylabel='60 s probability',ylim=(0,1))
            axes[-1].legend(fontsize=7);done(fig)
        fig,ax=plt.subplots();tab=q.query("distance==100 and group_size==8 and outcome=='Any'").pivot(index='call',columns='context',values='median');im=ax.imshow(tab,vmin=0,vmax=1);ax.set_xticks(range(3),tab.columns);ax.set_yticks(range(4),tab.index);fig.colorbar(im,label='Any response probability');done(fig)
        fig,ax=plt.subplots(figsize=(8,4));tab=joint.query("distance==100 and context=='commuting'").pivot(index='call',columns='pattern',values='median');im=ax.imshow(tab,aspect='auto',vmin=0,vmax=1);ax.set_xticks(range(8),tab.columns);ax.set_yticks(range(4),tab.index);fig.colorbar(im,label='Joint probability');done(fig)
        fig,axes=plt.subplots(1,4,figsize=(12,3))
        edges=pd.read_csv(root/'coupling.csv').query("model=='main'")
        pos=np.array([[0,1],[-.9,-.6],[.9,-.6]])
        for ax,c in zip(axes,types):
            for row in edges[edges.call==c].itertuples():
                i,k=beh.index(row.first),beh.index(row.second);points=pos[[i,k]];ax.plot(*points.T,lw=1+abs(row.median),color='#326d75' if row.median>0 else '#bd6a43');ax.text(*points.mean(0),f'{row.median:.1f}',bbox=dict(facecolor='white',edgecolor='none',pad=1))
            for p,l in zip(pos,['H','V','A']):ax.text(*p,l,ha='center',bbox=dict(facecolor='white',edgecolor='gray'))
            ax.axis('off');ax.set(title=c,xlim=(-1.2,1.2),ylim=(-1,1.4))
        fig.suptitle('Conditional log odds ratios; third behavior absent');done(fig)
        km=pd.read_csv(root/'km_check.csv')
        fig,axes=plt.subplots(1,3,figsize=(12,4))
        for ax,b in zip(axes,beh):
            for c,color in zip(types,cmap):
                g=km[(km.call==c)&(km.behavior==b)]
                if len(g):
                    ax.step(g.time,g.km,where='post',alpha=.55,color=color);ax.plot(g.time,g['median'],color=color,label=c)
            ax.set(title=b,xlabel='Seconds',ylabel='Fraction without response',ylim=(0,1.04))
        axes[0].legend(fontsize=7);fig.suptitle('Observed Kaplan–Meier steps and fitted window survival');done(fig)
        lat=pd.read_csv(root/'latency.csv').query("distance==100 and context=='commuting'")
        fig,axes=plt.subplots(1,3,figsize=(11,4))
        for ax,b in zip(axes,beh):
            g=lat[lat.behavior==b].dropna(subset=['latency_median']).rename(columns=dict(latency_median='median',latency_lo='lo',latency_hi='hi'))
            bars(ax,g);ax.set(title=b,ylabel='Conditional median latency (s)')
        done(fig)
        fig,ax=plt.subplots()
        g=ref[ref.outcome=='Any'].copy();ax.bar(g.call,1-g['median'],color=cmap);ax.set(ylabel='Probability of no behavior in 60 s',ylim=(0,1),title='Commuting, eight birds, 100 m');done(fig)
        fig,ax=plt.subplots(figsize=(11,3));ax.axis('off')
        boxes=['Source phenotype\nMedian Fpeak (Hz)\n916 / 831 / 830','Acoustic persistence\n0.50 crossing (m)\n104 / 147 / 160','Observed group response\nAny response (%)\n60 / 64 / 69']
        for i,t in enumerate(boxes):
            ax.text(.18+.32*i,.55,t,transform=ax.transAxes,ha='center',va='center',bbox=dict(boxstyle='round',facecolor='#e8f2ef'))
            if i<2:ax.annotate('',xy=(.37+i*.32,.55),xytext=(.29+i*.32,.55),xycoords='axes fraction',arrowprops=dict(arrowstyle='->',linestyle='dashed'))
        ax.set_title('Flat / modulated / two-voice; separate experiments, no trial linkage');done(fig)
if __name__=='__main__':run();figures()
