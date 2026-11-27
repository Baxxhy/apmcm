from audit import *
from scipy.special import expit,logit,ndtr
from itertools import product
from numpy.polynomial.hermite import hermgauss
types=['control','flat','mod','tv']
contexts=['commuting','after','searching']
patterns=np.array(list(product([0,1],repeat=3)))
names=['intercept','natural','mod_vs_flat','tv_vs_flat','after','searching','distance50','log2_size','natural_after','natural_search','mod_distance','tv_distance','head','vocal','head_natural','vocal_natural']
def design(df,j,h,v):
    c=df.CallType.to_numpy();ctx=df.Context.to_numpy();natural=(c!='control');dist=(df.Distance.to_numpy()-100)/50
    return np.column_stack([np.ones(len(df)),natural,c=='mod',c=='tv',ctx=='after',ctx=='searching',dist,np.log2(df.Npenguins/8),natural*(ctx=='after'),natural*(ctx=='searching'),(c=='mod')*dist,(c=='tv')*dist,h*(j>=1),v*(j==2),natural*h*(j>=1),natural*v*(j==2)])
def distribution(fit,df):
    # Marginalise shared group and track intercept for a new group/track.
    nodes,w=hermgauss(9)
    b=fit['b'];sd=np.hypot(fit['sg'][:,None],fit['st'][:,None]*(df.CallType.values!='control'))
    offset=sd[:,:,None]*nodes[None,None,:]*np.sqrt(2)
    probs=[]
    cache={}
    for pattern in patterns:
        joint=1
        for j,outcome in enumerate(pattern):
            key=(j,*pattern[:j])
            if key not in cache:
                xx=design(df,j,pattern[0]*np.ones(len(df)),pattern[1]*np.ones(len(df)))
                cache[key]=expit((b[:,:,j]@xx.T)[:,:,None]+offset)
            p=cache[key]
            joint=joint*(p if outcome else 1-p)
        probs.append(joint@(w/np.sqrt(np.pi)))
    return np.stack(probs,axis=-1)
