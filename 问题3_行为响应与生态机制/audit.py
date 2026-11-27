from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parent
d=pd.read_csv(next((root.parent/'data').glob('Data02*')))
beh=['HeadsUp','Vocal','Approach']
flags=[b+'YesNo' for b in beh]
d['pattern']=d[flags].astype(str).agg(''.join,axis=1)
if __name__=='__main__':
    d.describe(include='all').T.to_csv(root/'field_audit.csv')
    d.groupby(['CallType','Context']).agg(n=('expID','size'),tracks=('PlaybackTrack','nunique'),dist_min=('Distance','min'),dist_max=('Distance','max'),size_med=('Npenguins','median'),any_response=('ResponseYesNo','sum')).to_csv(root/'conditions.csv')
    pd.crosstab(d.CallType,d.pattern).reindex(columns=[format(i,'03b') for i in range(8)],fill_value=0).to_csv(root/'patterns.csv')
    issues=[]
    for b,intensity in zip(beh,['HeadsUpDuration','VocalNcalls','ApproachDuration']):
        y=d[b+'YesNo'];t=d[b+'Latency'];v=d[intensity]
        for label,mask in [('positive_missing_time',y.eq(1)&t.isna()),('negative_recorded_time',y.eq(0)&t.notna()),('positive_zero_time',y.eq(1)&t.eq(0)),('flag_intensity_disagree',y.ne(v.gt(0))),('time_outside_window',(t<0)|(t>60))]:
            issues.append([b,label,int(mask.sum()),','.join(map(str,d.index[mask]+2))])
    pd.DataFrame(issues,columns=['behavior','check','n','csv_lines']).to_csv(root/'coding_checks.csv',index=False)
    print(d.groupby('Type')[['ResponseYesNo',*flags]].sum(), d.Npenguins.median(),d.duplicated().sum())
    print(pd.crosstab(d.CallType,d.pattern), 'any mismatch',d.ResponseYesNo.ne(d[flags].max(axis=1)).sum())
    print(d.groupby('expID')[['Context','Distance','Npenguins','Date']].nunique().max(),d.Date.nunique())
    print(d.pivot(index='expID',columns='Type',values='ResponseYesNo').value_counts())
