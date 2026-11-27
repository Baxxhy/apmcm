from pathlib import Path
import hashlib
import pandas as pd
import numpy as np
from subprocess import check_output
root=Path(__file__).resolve().parent
base=root.parent
paths=[next(base.glob('问题1*')),next(base.glob('问题2*')),next(base.glob('问题3_行为*'))]
if __name__=='__main__':
    rows=[]
    for path in paths:
        for f in sorted(path.iterdir()):
            if f.suffix not in ['.csv','.npz','.md','.py','.stan','.pdf']:continue
            if f.suffix=='.csv':info=str(pd.read_csv(f).shape)
            elif f.suffix=='.npz':
                with np.load(f) as z:info=str({k:z[k].shape for k in z.files})
            elif f.suffix=='.pdf':info=check_output(['pdfinfo',f]).decode().split('Pages:')[1].splitlines()[0].strip()+' pages'
            else:info=str(len(f.read_text().splitlines()))+' lines'
            rows.append([path.name,f.name,info,hashlib.sha256(f.read_bytes()).hexdigest()])
    pd.DataFrame(rows,columns=['module','file','contents','sha256']).to_csv(root/'source_inventory.csv',index=False)
