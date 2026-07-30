import argparse
import pandas as pd
import mlflow
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score


def load_data(path):
    df = pd.read_csv(path)
    train = df[df["split"] == "train"].drop(columns=["split"])
    test = df[df["split"] == "test"].drop(columns=["split"])
    X_train, y_train = train.drop(columns=["Outcome"]), train["Outcome"]
    X_test, y_test = test.drop(columns=["Outcome"]), test["Outcome"]
    return X_train, X_test, y_train, y_test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_path",
        type=str,
        default="namadataset_preprocessing/diabetes_preprocessing.csv",
    )
    args = parser.parse_args()

    mlflow.sklearn.autolog()

    X_train, X_test, y_train, y_test = load_data(args.data_path)

    with mlflow.start_run():
        model = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        print(f"Test accuracy: {accuracy_score(y_test, preds):.4f}")
        print(f"Test F1-score: {f1_score(y_test, preds):.4f}")


if __name__ == "__main__":
    main()