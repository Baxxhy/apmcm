"""Two-gate Elastic Net and forest under nested leave-one-recording-date-out CV."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss

from call_features import FEATURES, CLASSES, OUT, SEED, design, datesplits, combine, predictions
from explain import explain_fold


class GatedModel:
    def __init__(self, learner="elastic", strength=1.0, l1_ratio=.5):
        self.learner, self.strength, self.l1_ratio = learner, strength, l1_ratio

    def fit(self,x,y):
        self.scale = StandardScaler().fit(x)
        x = self.scale.transform(x)
        self.gates = []
        for ix,target in [(np.ones(len(y),bool), y==2), (y!=2,y==1)]:
            if self.learner == "elastic":
                est = LogisticRegression(C=self.strength, l1_ratio=self.l1_ratio, solver="saga",
                                         max_iter=5000,tol=1e-6,random_state=SEED)
            else:
                est = RandomForestClassifier(n_estimators=200,min_samples_leaf=4,
                                             max_features="sqrt",random_state=SEED,n_jobs=1)
            self.gates.append(est.fit(x[ix],target[ix].astype(int)))
        return self

    def predict_proba(self,x):
        scaled = self.scale.transform(x)
        return combine(*(g.predict_proba(scaled)[:,1] for g in self.gates))


def tune(x,y,dates):
    settings = [(c,r) for c in [.1,1.,10.] for r in [.25,.75]]
    folds = list(GroupKFold(n_splits=4).split(x,y,dates))
    scores = []
    for c,r in settings:
        predictions = np.empty((len(y),3))
        for tr,te in folds:
            if set(dates[tr]) & set(dates[te]):
                raise ValueError("Inner date leakage")
            predictions[te] = GatedModel(strength=c,l1_ratio=r).fit(x[tr],y[tr]).predict_proba(x[te])
        scores.append(log_loss(y,predictions,labels=[0,1,2]))
    return settings[np.argmin(scores)], min(scores)


def run():
    calls,x,y = design()
    all_pred, choice, shap_rows, importance = [],[],[],[]
    for date,train,test in datesplits(calls):
        dates = calls.Date.to_numpy()[train]
        if date in dates:
            raise ValueError("Outer date leakage")
        (c,r), score = tune(x[train],y[train],dates)
        model = GatedModel(strength=c,l1_ratio=r).fit(x[train],y[train])
        forest = GatedModel(learner="forest").fit(x[train],y[train])
        prior = np.bincount(y[train],minlength=3)/len(train)
        for name,p in [("Training prior",np.tile(prior,(len(test),1))),
                       ("Elastic Net gates",model.predict_proba(x[test])),
                       ("RF gates",forest.predict_proba(x[test]))]:
            all_pred.append(predictions(name,date,test,y,p))
        phi,impact,baseline,err = explain_fold(model.predict_proba,x[train],x[test],y[test])
        choice.append([date,len(test),len(train),len(set(dates)),c,r,score,err])
        for i,row in enumerate(test):
            for j,f in enumerate(FEATURES):
                importance.append([date,row,f,impact[i,j]])
                for k,lab in enumerate(CLASSES):
                    shap_rows.append([date,row,f,lab,phi[i,j,k],baseline[i,k]])
    pd.concat(all_pred).to_csv(OUT/"classical_oof.csv",index=False)
    pd.DataFrame(choice,columns=["held_date","test_n","train_n","training_dates","C","l1_ratio",
                                "inner_log_loss","SHAP_additivity_error"]).to_csv(OUT/"nested_folds.csv",index=False)
    pd.DataFrame(shap_rows,columns=["held_date","row_id","feature","class","SHAP","background_probability"]).to_csv(OUT/"shap_values.csv",index=False)
    pd.DataFrame(importance,columns=["held_date","row_id","feature","permutation_loss_increase"]).to_csv(OUT/"oof_permutation.csv",index=False)


if __name__ == "__main__":
    run()
