from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats, signal
from scipy.io import wavfile
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RepeatedStratifiedKFold,LeaveOneGroupOut
from sklearn.metrics import confusion_matrix,f1_score,accuracy_score,balanced_accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
def holm(p):
    p=np.asarray(p); order=np.argsort(p); adjusted=np.empty_like(p); adjusted[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1))); return adjusted
data=Path('../data')
d=pd.read_csv(next(data.glob('Data01*')))
classes=['flat','mod','tv']
d['Bandwidth']=d.Q75-d.Q25
d['Asymmetry']=(d.Q75+d.Q25-2*d.Q50)/d.Bandwidth
features=['Duration','F01','Fpeak','Q50','Bandwidth','Asymmetry']
X=d[features].values
y=np.array([classes.index(k) for k in d.CallType])
splits=list(RepeatedStratifiedKFold(n_splits=5,n_repeats=3,random_state=26).split(X,y))
groups=list(LeaveOneGroupOut().split(X,y,d.Date))
def savefig(name):
    plt.tight_layout()
    plt.savefig(name+'.pdf',bbox_inches='tight')
    plt.close()
def metrics(name,truth,pred):
    m=confusion_matrix(truth,pred,labels=range(3))
    return dict(model=name,accuracy=accuracy_score(truth,pred),balanced=balanced_accuracy_score(truth,pred),macroF1=f1_score(truth,pred,average='macro'),**dict(zip(classes,m.diagonal()/m.sum(1))),confusion=m.tolist())
def run():
    numeric=d.select_dtypes('number')
    d.groupby('CallType')[numeric.columns].describe().to_csv('descriptive.csv')
    flags=[]
    for k,g in d.groupby('CallType'):
        for f in numeric:
            v=g[f].dropna()
            lo,hi=v.quantile([.25,.75])
            out=v[(v<lo-1.5*(hi-lo))|(v>hi+1.5*(hi-lo))]
            flags.append([k,f,len(g)-len(v),len(out),list(out.index+2)])
    pd.DataFrame(flags,columns=['type','feature','missing','IQR_flags','csv_lines']).to_csv('audit.csv',index=False)
    print('invalid quartiles',sum((d.Q25>d.Q50)|(d.Q50>d.Q75)), 'nonpositive', (numeric.iloc[:,:8]<=0).sum().sum())
    tests=[]; pairs=[]
    for f in numeric:
        sub=d.dropna(subset=[f]).copy()
        gr=list(sub.groupby('CallType'))
        if len(gr)<2: continue
        H,p=stats.kruskal(*(g[f] for _,g in gr))
        tests.append([f,len(gr),H,p])
        r=stats.rankdata(sub[f]); n=len(r)
        for (a,g),(b,h) in combinations(gr,2):
            z=(r[sub.CallType==a].mean()-r[sub.CallType==b].mean())/np.sqrt(np.var(r,ddof=1)*(1/len(g)+1/len(h)))
            pairs.append([f,a,b,z,2*stats.norm.sf(abs(z))])
    for rows,cols,name in [(tests,['feature','groups','H','p'],'kw'),(pairs,['feature','first','second','z','p'],'dunn')]:
        t=pd.DataFrame(rows,columns=cols); t['holm']=holm(t.p); t.to_csv(name+'.csv',index=False)
    fig,axes=plt.subplots(2,5,figsize=(14,6))
    for ax,f in zip(axes.flat,numeric):
        for j,k in enumerate(classes):
            v=d.loc[d.CallType==k,f].dropna()
            if len(v): ax.violinplot(v,[j],showmedians=True)
        ax.set(xticks=range(3),xticklabels=classes,title=f)
    savefig('distributions')
    corr=numeric.corr(method='spearman'); corr.to_csv('correlations.csv')
    plt.imshow(corr,vmin=-1,vmax=1,cmap='coolwarm');plt.xticks(range(len(corr)),corr,rotation=90);plt.yticks(range(len(corr)),corr);plt.colorbar();savefig('correlation')
    pc=PCA(2).fit(StandardScaler().fit_transform(X)); scores=pc.transform(StandardScaler().fit_transform(X))
    fig,axs=plt.subplots(1,2,figsize=(9,4))
    for j,k in enumerate(classes):
        mask=y==j
        axs[0].scatter(d.F01[mask],d.Duration[mask],label=k,alpha=.7)
        axs[1].scatter(*scores[mask].T,label=k,alpha=.7)
    axs[0].set(xlabel='First fundamental (Hz)',ylabel='Duration (s)');axs[0].legend()
    axs[1].set(xlabel='PC1 (%.1f%%)'%(100*pc.explained_variance_ratio_[0]),ylabel='PC2 (%.1f%%)'%(100*pc.explained_variance_ratio_[1]))
    savefig('scatter_pca')
    fig,axs=plt.subplots(3,2,figsize=(10,7))
    for axes,file in zip(axs,sorted(data.glob('*.wav'))):
        fs,v=wavfile.read(file);v=v.astype(float)
        if v.ndim==2:v=v.mean(1)
        v/=np.max(abs(v));axes[0].plot(np.arange(len(v))/fs,v,lw=.4);axes[0].set(ylabel=file.stem.split('_')[-1],xlabel='Time (s)')
        freq,t,p=signal.spectrogram(v,fs,nperseg=512,noverlap=448); mask=freq<=5000
        axes[1].pcolormesh(t,freq[mask],10*np.log10(np.maximum(p[mask]/p.max(),1e-8)),vmin=-60,vmax=0,cmap='magma',rasterized=True);axes[1].set(xlabel='Time (s)',ylabel='Hz')
    savefig('audio')
    rows=[]
    for label,cv in [('repeated',splits),('date',groups)]:
        for name in ['L1','RF']+(['L1-minus-'+f for f in features] if label=='repeated' else []):
            truth=[]; pred=[]
            xx=X if '-' not in name else np.delete(X,features.index(name.split('-')[-1]),1)
            for tr,te in cv:
                scale=StandardScaler().fit(xx[tr])
                model=RandomForestClassifier(n_estimators=150,min_samples_leaf=3,random_state=26) if name=='RF' else LogisticRegression(solver='saga',l1_ratio=1,C=1,max_iter=3000,random_state=26)
                model.fit(scale.transform(xx[tr]),y[tr]);pred.extend(model.predict(scale.transform(xx[te])));truth.extend(y[te])
            rows.append(metrics(label+' '+name,truth,pred))
    pd.DataFrame(rows).to_csv('validation.csv',index=False)
if __name__=='__main__':run()
