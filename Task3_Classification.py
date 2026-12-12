"""AI305 Task 3: Classification of Gear_Type and Fuel_Type."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, ConfusionMatrixDisplay)

BASE = Path(__file__).resolve().parent
IN = BASE / 'task1_outputs'
OUT = BASE / 'task3_outputs'
OUT.mkdir(exist_ok=True)

# For MLP, oversample only inside each training fold using an imblearn pipeline.
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as BalancedPipeline

NUM = ['Year', 'Engine_Size', 'Mileage']
CAT = ['Make', 'Type', 'Origin', 'Color', 'Options', 'Fuel_Type', 'Gear_Type', 'Region']
TARGETS = ['Gear_Type', 'Fuel_Type']
# These vehicle attributes describe the car; the other target is a valid input
# when known. Link is an identifier, Condition is constant, and Price/Negotiable
# are excluded so predictions also work for cars without a known price.
# Missing target labels are removed, never imputed. Missing inputs are imputed
# within each CV fold. Class weights or fold-local oversampling address imbalance.

def main():
    train = pd.read_csv(IN / 'train.csv')
    test = pd.read_csv(IN / 'test.csv')
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    all_results = []
    winners = []
    for target in TARGETS:
        cats = [c for c in CAT if c != target]
        features = NUM + cats
        tr = train.dropna(subset=[target]); te = test.dropna(subset=[target])
        X, y = tr[features], tr[target]
        Xt, yt = te[features], te[target]
        print(f'\n{target}: train={len(y)}, test={len(yt)}', flush=True)
        print(y.value_counts().to_string(), flush=True)
        prep = ColumnTransformer([
            ('num', Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), NUM),
            ('cat', Pipeline([('impute', SimpleImputer(strategy='most_frequent')), ('encode', OneHotEncoder(handle_unknown='ignore'))]), cats)
        ])
        models = {
            'LogisticRegression': (LogisticRegression(max_iter=1500, class_weight='balanced'), {'model__C':[0.1,1,10]}),
            'DecisionTree': (DecisionTreeClassifier(random_state=42, class_weight='balanced'), {'model__max_depth':[10,20,None], 'model__min_samples_leaf':[2,5]}),
            'RandomForest': (RandomForestClassifier(random_state=42, class_weight='balanced', n_jobs=1), {'model__n_estimators':[100,200], 'model__max_depth':[15,None]}),
            'SVM': (SVC(class_weight='balanced'), {'model__C':[1,10], 'model__gamma':['scale',0.01]}),
            'MLP': (MLPClassifier(random_state=42, max_iter=250, early_stopping=True), {'model__hidden_layer_sizes':[(32,16),(64,32)], 'model__alpha':[0.001,0.01]})
        }
        results = []; fitted = {}; labels = sorted(y.unique())
        for name, (model, params) in models.items():
            steps = [('prep', clone(prep))]
            if name == 'MLP':
                steps.append(('balance', RandomOverSampler(random_state=42)))
            steps.append(('model', model))
            pipe = BalancedPipeline(steps) if name == 'MLP' else Pipeline(steps)
            grid = GridSearchCV(pipe, params, cv=cv, scoring='f1_macro', n_jobs=2, error_score='raise')
            grid.fit(X,y)
            fitted[name] = grid.best_estimator_
            pred = grid.predict(Xt)
            row = {'Target':target,'Model':name,'CV_F1_macro':grid.best_score_,
                   'Accuracy':accuracy_score(yt,pred), 'Precision_macro':precision_score(yt,pred,average='macro',zero_division=0),
                   'Recall_macro':recall_score(yt,pred,average='macro',zero_division=0), 'F1_macro':f1_score(yt,pred,average='macro',zero_division=0),
                   'Best_Params':json.dumps(grid.best_params_)}
            results.append(row)
            print(name, {k:round(v,4) for k,v in row.items() if isinstance(v,float)}, flush=True)
            pd.DataFrame(classification_report(yt,pred,labels=labels,output_dict=True,zero_division=0)).T.to_csv(OUT/f'{target}_{name}_report.csv')
            ConfusionMatrixDisplay.from_predictions(yt,pred,labels=labels,cmap='Blues',xticks_rotation=30)
            plt.title(f'{target} - {name}'); plt.tight_layout(); plt.savefig(OUT/f'{target}_{name}_confusion.png',dpi=150); plt.close()
        table = pd.DataFrame(results).sort_values('CV_F1_macro',ascending=False)
        table.to_csv(OUT/f'{target}_comparison.csv',index=False)
        all_results.extend(results)
        best = table.iloc[0]; name = best['Model']; estimator = fitted[name]
        joblib.dump(estimator,OUT/f'best_{target}_model.joblib')
        pred = estimator.predict(Xt)
        errors = Xt.copy(); errors['Actual']=yt.to_numpy(); errors['Predicted']=pred
        errors[errors.Actual != errors.Predicted].to_csv(OUT/f'{target}_errors.csv',index=False)
        ax = table.set_index('Model')[['CV_F1_macro','F1_macro','Accuracy']].plot.bar(figsize=(9,5),rot=20)
        ax.set_ylim(0,1); ax.set_title(f'{target} model comparison'); plt.tight_layout(); plt.savefig(OUT/f'{target}_comparison.png',dpi=150); plt.close()
        winners.append((float(best['CV_F1_macro']),target,name,estimator,features,labels))
        print(f'Best for {target}: {name} (selected by CV macro F1)',flush=True)
    pd.DataFrame(all_results).to_csv(OUT/'classification_comparison.csv',index=False)
    # Deployment uses one classifier as requested. Choose the higher CV macro F1
    # as a simple deployment rule; scores across different targets are not strictly comparable.
    score,target,name,estimator,features,labels = max(winners,key=lambda x:x[0])
    joblib.dump(estimator,OUT/'best_classification_model.joblib')
    (OUT/'classification_metadata.json').write_text(json.dumps({'target':target,'model':name,'features':features,'classes':labels,'cv_f1_macro':score},indent=2))
    print(f'Deployment model: {target} / {name}',flush=True)

if __name__ == '__main__':
    main()
