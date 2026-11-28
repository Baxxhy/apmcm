"""Independent Q1 score and probability-calibration audit of the saved date holdouts."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, log_loss, f1_score, accuracy_score


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
CLASSES = ["flat", "mod", "tv"]


def verify_dates():
    source = pd.read_csv(next((ROOT/"data").glob("Data01*")))
    folder, = ROOT.glob("问题1*/results")
    predictions = pd.concat([pd.read_csv(folder/name) for name in ["bayes_oof.csv","classical_oof.csv"]])
    score, calibration = [], []
    for model, block in predictions.groupby("model"):
        block=block.set_index("row_id").sort_index()
        assert np.array_equal(block.index,source.index)
        assert np.array_equal(block.held_date,source.Date)
        assert np.array_equal(block.actual,source.CallType)
        p=block[CLASSES].to_numpy()
        assert (p>=0).all() and np.allclose(p.sum(1),1)
        predicted=np.array(CLASSES)[p.argmax(1)]
        obs=source.CallType.to_numpy()
        onehot=obs[:,None]==np.array(CLASSES)
        score.append(dict(model=model,accuracy=accuracy_score(obs,predicted),
                          balanced_accuracy=balanced_accuracy_score(obs,predicted),
                          macro_f1=f1_score(obs,predicted,average="macro"),log_loss=log_loss(obs,p,labels=CLASSES),
                          multiclass_brier=((p-onehot)**2).sum(1).mean(),
                          **{c+"_recall":np.mean(predicted[obs==c]==c) for c in CLASSES}))
        for j,c in enumerate(CLASSES):
            # Three equal-count bins retain enough observations in this small dataset.
            for i, ix in enumerate(np.array_split(np.argsort(p[:,j],kind="stable"),3),1):
                calibration.append(dict(model=model,call=c,bin=i,n=len(ix),
                                        predicted=p[ix,j].mean(),observed=onehot[ix,j].mean()))
    scores=pd.DataFrame(score)
    scores.to_csv(OUT/"classification_date_metrics.csv",index=False)
    pd.DataFrame(calibration).to_csv(OUT/"classification_calibration.csv",index=False)
    return scores


if __name__=="__main__":
    print(verify_dates().to_string(index=False))
