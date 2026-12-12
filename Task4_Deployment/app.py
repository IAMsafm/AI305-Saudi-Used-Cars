from pathlib import Path
import json
import math
import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify

BASE = Path(__file__).resolve().parent
app = Flask(__name__)
regression = joblib.load(BASE / 'models/best_regression_model.joblib')
classification = joblib.load(BASE / 'models/best_classification_model.joblib')
metadata = json.loads((BASE / 'models/classification_metadata.json').read_text())
NUM = {'Year', 'Engine_Size', 'Mileage'}

def prepare(model):
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ValueError('Send a JSON object.')
    features = list(model.feature_names_in_)
    missing = [f for f in features if f not in data]
    if missing:
        raise ValueError('Missing fields: ' + ', '.join(missing))
    row = {}
    for f in features:
        v = data[f]
        if v is None:
            row[f] = np.nan
        elif f in NUM:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError(f'{f} must be a finite number or null.')
            if v < 0 or (f in {'Year', 'Engine_Size'} and v == 0):
                raise ValueError(f'Invalid value for {f}.')
            row[f] = float(v)
        elif not isinstance(v, str) or not v.strip():
            raise ValueError(f'{f} must be a nonempty string or null.')
        else:
            row[f] = v.strip()
    if all(pd.isna(v) for v in row.values()):
        raise ValueError('Provide at least one known feature.')
    return pd.DataFrame([row], columns=features)

@app.post('/predict-price')
def predict_price():
    try:
        X = prepare(regression)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    raw = float(regression.predict(X)[0])
    if not math.isfinite(raw):
        return jsonify(error='Non-finite model prediction'), 500
    app.logger.info('Regression prediction completed; clipped=%s', raw < 0)
    return jsonify(model='MLP', predicted_price=round(max(0, raw), 2), currency='SAR', clipped=raw < 0)

@app.post('/classify')
def classify():
    try:
        X = prepare(classification)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    prediction = str(classification.predict(X)[0])
    app.logger.info('Classification prediction completed: %s', prediction)
    return jsonify(model=metadata['model'], target=metadata['target'], prediction=prediction)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
