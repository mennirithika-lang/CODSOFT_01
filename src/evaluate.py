import argparse
import os
import sys
import joblib
import json
import pandas as pd
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.utils import preprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--out-metrics', default='metrics.json')
    args = parser.parse_args()

    artifact = joblib.load(args.model)
    model = artifact['model']
    scaler = artifact['scaler']
    feature_columns = artifact['feature_columns']
    numeric_columns = artifact.get('numeric_columns', [])

    df = pd.read_csv(args.data_path)
    has_target = 'Survived' in df.columns

    df = preprocess(df)

    X = df.reindex(columns=feature_columns, fill_value=0)
    if numeric_columns:
        X[numeric_columns] = scaler.transform(X[numeric_columns])

    preds = model.predict(X)

    results = {'predictions': preds.tolist()}

    if has_target:
        y = df['Survived']
        acc = accuracy_score(y, preds)
        report = classification_report(y, preds, output_dict=True)
        cm = confusion_matrix(y, preds).tolist()
        results.update({'accuracy': acc, 'report': report, 'confusion_matrix': cm})

    with open(args.out_metrics, 'w') as f:
        json.dump(results, f, indent=2)

    print('Saved metrics to', args.out_metrics)


if __name__ == '__main__':
    main()
