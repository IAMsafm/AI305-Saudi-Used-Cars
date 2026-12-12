from pathlib import Path
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
IN_DIR = BASE / 'task1_outputs'
OUT_DIR = BASE / 'task2_outputs'
OUT_DIR.mkdir(exist_ok=True)
NUM_COLS = ['Year', 'Engine_Size', 'Mileage']
CAT_COLS = ['Make', 'Type', 'Origin', 'Color', 'Options', 'Fuel_Type', 'Gear_Type', 'Region']
FEATURES = NUM_COLS + CAT_COLS

# Year and mileage describe age and usage; engine size describes capacity.
# Make and Type identify the brand and model; options describe equipment.
# Origin, color, fuel, gear and region may capture market preferences.
# Link is an identifier, Condition is constant, and Negotiable may reveal
# whether a price is available. They are excluded from the predictors.

def load_data(filename):
    df = pd.read_csv(IN_DIR / filename)
    df['Price_num'] = pd.to_numeric(df['Price'], errors='coerce')
    # Zero, negative and unknown prices are not reliable regression labels.
    valid = np.isfinite(df['Price_num']) & (df['Price_num'] > 0)
    print(f'{filename}: retained {valid.sum()} of {len(df)} rows')
    return df.loc[valid, FEATURES], df.loc[valid, 'Price_num']


def main():
    X_train, y_train = load_data('train.csv')
    X_test, y_test = load_data('test.csv')
    print(f'Regression train: {X_train.shape}, test: {X_test.shape}')
    # All learned preprocessing is fitted separately inside each CV fold.
    num_pipe = Pipeline([('imputer', SimpleImputer(strategy='median')),
                         ('scaler', StandardScaler())])
    cat_pipe = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                         ('encoder', OneHotEncoder(handle_unknown='ignore'))])
    prep = ColumnTransformer([('num', num_pipe, NUM_COLS),
                              ('cat', cat_pipe, CAT_COLS)])
    models = {
        'LinearRegression': (LinearRegression(), {'model__fit_intercept': [True, False]}),
        'DecisionTree': (DecisionTreeRegressor(random_state=42),
                         {'model__max_depth': [10, 20, None], 'model__min_samples_leaf': [2, 5, 10]}),
        'RandomForest': (RandomForestRegressor(random_state=42, n_jobs=1),
                         {'model__n_estimators': [100, 200], 'model__max_depth': [15, None], 'model__min_samples_leaf': [1, 3]}),
        'SVR': (SVR(), {'model__C': [1, 10, 100], 'model__kernel': ['rbf'], 'model__epsilon': [0.01, 0.1]}),
        'MLP': (MLPRegressor(random_state=42, max_iter=300, early_stopping=True),
                {'model__hidden_layer_sizes': [(64, 32), (128, 64)], 'model__alpha': [0.001, 0.01]})
    }
    cv = KFold(n_splits=3, shuffle=True, random_state=42)
    jobs = min(4, os.cpu_count() or 1)
    searches = {}
    # Select the winner using training CV only, before evaluating test data.
    for name, (estimator, params) in models.items():
        print(f'\nTraining {name}...', flush=True)
        if name in ('MLP', 'SVR'):
            estimator = TransformedTargetRegressor(regressor=estimator, transformer=StandardScaler())
            params = {k.replace('model__', 'model__regressor__', 1): v for k, v in params.items()}
        pipe = Pipeline([('prep', prep), ('model', estimator)])
        grid = GridSearchCV(pipe, params, cv=cv, scoring='r2', n_jobs=jobs, error_score='raise')
        grid.fit(X_train, y_train)
        searches[name] = grid
        print(f'CV R2: {grid.best_score_:.4f}; parameters: {grid.best_params_}', flush=True)
    best_name = max(searches, key=lambda name: searches[name].best_score_)
    best_model = searches[best_name].best_estimator_
    results = []
    for name, grid in searches.items():
        pred = grid.predict(X_test)
        mse = mean_squared_error(y_test, pred)
        results.append({'Model': name, 'Best_Params': str(grid.best_params_),
                        'CV_R2': grid.best_score_, 'MAE': mean_absolute_error(y_test, pred),
                        'MSE': mse, 'RMSE': np.sqrt(mse), 'R2': r2_score(y_test, pred)})
    res = pd.DataFrame(results).sort_values('CV_R2', ascending=False)
    res.to_csv(OUT_DIR / 'regression_comparison.csv', index=False)
    print('\nFINAL COMPARISON (ranked by training CV R2)')
    print(res.drop(columns='Best_Params').round(4).to_string(index=False))
    joblib.dump(best_model, OUT_DIR / 'best_regression_model.joblib')
    print(f'\nSelected {best_name}: highest mean training CV R2.')
    print('Test metrics describe generalization; lower MAE/RMSE and higher R2 are preferable.')
    pred = best_model.predict(X_test)
    errors = X_test.copy()
    errors['Actual_Price'] = y_test.to_numpy()
    errors['Predicted_Price'] = pred
    errors['Absolute_Error'] = abs(errors['Actual_Price'] - errors['Predicted_Price'])
    errors = errors.sort_values('Absolute_Error', ascending=False)
    errors.to_csv(OUT_DIR / 'regression_error_analysis.csv', index=False)
    print('\nTop 10 prediction errors:')
    print(errors[['Make','Type','Year','Mileage','Actual_Price','Predicted_Price','Absolute_Error']].head(10).to_string(index=False))
    ax = res.set_index('Model')[['CV_R2','R2']].plot.bar(figsize=(9,5))
    ax.set_ylabel('R2 score'); ax.set_title('Regression model comparison')
    ax.axhline(0, color='black', linewidth=0.8)
    plt.xticks(rotation=25, ha='right'); plt.tight_layout()
    plt.savefig(OUT_DIR / 'regression_comparison.png', dpi=150); plt.close()
    plt.figure(figsize=(7,6)); plt.scatter(y_test, pred, alpha=0.4)
    low = min(y_test.min(), pred.min()); high = max(y_test.max(), pred.max())
    plt.plot([low, high], [low, high], 'r--')
    plt.xlabel('Actual price (SAR)'); plt.ylabel('Predicted price (SAR)')
    plt.title(f'Actual vs predicted: {best_name}'); plt.tight_layout()
    plt.savefig(OUT_DIR / 'actual_vs_predicted.png', dpi=150); plt.close()
    print(f'Outputs saved to {OUT_DIR}')

if __name__ == '__main__':
    main()
