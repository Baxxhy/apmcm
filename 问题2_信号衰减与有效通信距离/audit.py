from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parent
files=sorted((root.parent/'data').glob('Data*.csv'))
cells=[]; dictionaries=[]; masks={}
for i,path in enumerate(files[1:],2):
    d=pd.read_csv(path)
    if i==2:
        print(d.Distance.describe(),d.Type.value_counts(),d.groupby('expID').Type.nunique().value_counts())
        for col,v in d.items():
            dictionaries.append([path.name,col,len(v),v.isna().sum(),v.nunique(),str(v.min()) if v.dtype!='object' else '',str(v.max()) if v.dtype!='object' else '',','.join(map(str,v.dropna().unique()[:8]))])
        continue
    call=['Flat','Modulated','Two-voice'][(i-3)%3]
    dimension=['spectrogram','amplitude spectrum','envelope'][(i-3)//3]
    mask=d.isna()
    if call in masks: assert mask.equals(masks[call])
    masks[call]=mask
    for col,v in d.items():
        q1,q3=v.quantile([.25,.75])
        out=(v<q1-1.5*(q3-q1))|(v>q3+1.5*(q3-q1))
        cells.append([path.name,call,dimension,int(col[:-1]),len(v),v.count(),v.isna().sum(),v.min(),v.mean(),v.median(),v.max(),out.sum(),(v.abs()>1).sum(),d.duplicated().sum()])
pd.DataFrame(dictionaries,columns='file field rows missing distinct min max examples'.split()).to_csv(root/'playback_fields.csv',index=False)
t=pd.DataFrame(cells,columns='file call dimension distance_m rows valid missing min mean median max IQR_flags outside_range duplicate_profiles_in_file'.split())
t.to_csv(root/'propagation_cells.csv',index=False)
print(t[['valid','missing','outside_range','IQR_flags']].sum(),t['min'].min(),t['max'].max())
print(t[t.distance_m==256].iloc[:,1:10].to_string(index=False))
