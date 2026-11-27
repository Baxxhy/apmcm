from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent
types=['Flat','Modulated','Two-voice']
dims=['spectrogram','amplitude spectrum','envelope']
table=pd.read_csv(root/'propagation_cells.csv')
wide=table.pivot(index=['call','distance_m'],columns='dimension',values='mean')[dims]
def weights(training):
    # CRITIC: variation times sum of pairwise nonredundancy, on common r scale.
    contrast=training.std()*(1-training.corr()).sum()
    return contrast/contrast.sum()
if __name__=='__main__':
    w=weights(wide)
    result=wide.assign(equal=wide.mean(axis=1),critic=wide@w)
    result.to_csv(root/'observed_fidelity.csv')
    print(w, result.loc[(slice(None),256),:])
