import argparse
import os
import sys
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score

# Ensure project root is on sys.path so `from src.*` imports work when running
# this file as a script (python src/train.py)
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.utils import preprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', required=True)
    parser.add_argument('--model-out', default='models/model.joblib')
    parser.add_argument('--test-size', type=float, default=0.2)
    parser.add_argument('--random-state', type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.data_path)
    if 'Survived' not in df.columns:
        raise RuntimeError('Dataset must contain a Survived column')

    df = preprocess(df)

    feature_columns = [c for c in df.columns if c != 'Survived']
    X = df[feature_columns]
    y = df['Survived']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
    )

    numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    scaler = StandardScaler()
    scaler.fit(X_train[numeric_cols])

    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[numeric_cols] = scaler.transform(X_train[numeric_cols])
    X_test_scaled[numeric_cols] = scaler.transform(X_test[numeric_cols])

    clf = RandomForestClassifier(n_estimators=100, random_state=args.random_state)
    clf.fit(X_train_scaled, y_train)

    preds = clf.predict(X_test_scaled)
    acc = accuracy_score(y_test, preds)
    print('Test accuracy:', acc)
    print(classification_report(y_test, preds))

    model_artifact = {
        'model': clf,
        'scaler': scaler,
        'feature_columns': feature_columns,
        'numeric_columns': numeric_cols,
    }

    out_dir = os.path.dirname(args.model_out)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    joblib.dump(model_artifact, args.model_out)
    print('Saved model to', args.model_out)


if __name__ == '__main__':
    main()
