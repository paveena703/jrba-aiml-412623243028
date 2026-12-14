# AI-assisted (ChatGPT), checked by me.
import pandas as pd
import json
import os

from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold, cross_val_score

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix


# Number columns
NUMERIC = [
    "tenure_months",
    "monthly_fee",
    "avg_speed_mbps",
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m"
]

# Text columns
CATEGORICAL = ["plan", "payment_mode"]

FEATURES = NUMERIC + CATEGORICAL

TARGET = "churned"


# Split data into training and testing
# AI-assisted (ChatGPT), checked by me.

def split_data(df, features=FEATURES):

    X = df[features]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=42
    )

    return X_train, X_test, y_train, y_test


# Build preprocessing and model pipeline
# AI-assisted (ChatGPT), checked by me.

def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):

    number_process = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    text_process = Pipeline([
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("number", number_process, numeric),
        ("text", text_process, categorical)
    ])

    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    return pipe


# Evaluate model performance
# AI-assisted (ChatGPT), checked by me.

def evaluate(pipe, X_test, y_test):

    pred = pipe.predict(X_test)

    results = {
        "accuracy": round(accuracy_score(y_test, pred), 3),
        "precision": round(precision_score(y_test, pred, zero_division=0), 3),
        "recall": round(recall_score(y_test, pred, zero_division=0), 3),
        "f1": round(f1_score(y_test, pred, zero_division=0), 3),
        "confusion": confusion_matrix(
            y_test, pred, labels=[0, 1]
        ).tolist()
    }

    return results


# Check model performance for each group
# AI-assisted (ChatGPT), checked by me.

def group_report(y_true, y_pred, groups):

    data = pd.DataFrame({
        "actual": list(y_true),
        "predicted": list(y_pred),
        "group": list(groups)
    })

    rows = []

    for name, group in data.groupby("group"):

        customers = len(group)

        actual_churn = group["actual"].mean() * 100
        predicted_churn = group["predicted"].mean() * 100

        actual_positive = group["actual"] == 1

        if actual_positive.sum() == 0:
            recall = 0.0
        else:
            recall = (
                ((group["actual"] == 1) &
                 (group["predicted"] == 1)).sum()
                / actual_positive.sum()
            )

        rows.append({
            "group": name,
            "customers": customers,
            "actual_churn_pct": round(actual_churn, 1),
            "predicted_churn_pct": round(predicted_churn, 1),
            "recall": round(recall, 3)
        })

    return pd.DataFrame(rows).set_index("group").sort_index()


# Main program
# AI-assisted (ChatGPT), checked by me.

def main():

    # Load cleaned customer data
    df = pd.read_csv("out/customers_clean.csv")

    # Split data
    X_train, X_test, y_train, y_test = split_data(df)

    print("Train rows:", len(X_train))
    print("Test rows:", len(X_test))

    # Four models
    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),

        "logistic": LogisticRegression(max_iter=1000),

        "logistic_balanced": LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ),

        "tree": DecisionTreeClassifier(
            max_depth=4,
            random_state=42
        )
    }

    results = {}
    trained_models = {}

    # Train and evaluate models
    for name, model in models.items():

        pipe = build_pipeline(model)

        pipe.fit(X_train, y_train)

        result = evaluate(pipe, X_test, y_test)

        results[name] = result
        trained_models[name] = pipe

        print(name, result)

    # Cross-validation
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    balanced_model = build_pipeline(
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )
    )

    scores = cross_val_score(
        balanced_model,
        X_train,
        y_train,
        cv=cv,
        scoring="f1"
    )

    print(
        "CV F1:",
        round(scores.mean(), 3),
        "+/-",
        round(scores.std(), 3)
    )

    # Leakage experiment
    leakage_features = FEATURES + ["final_bill_raised"]

    X_train_leak, X_test_leak, y_train_leak, y_test_leak = split_data(
        df, leakage_features
    )

    leakage_pipe = build_pipeline(
        LogisticRegression(max_iter=1000),
        categorical=CATEGORICAL + ["final_bill_raised"]
    )

    leakage_pipe.fit(X_train_leak, y_train_leak)

    leakage_result = evaluate(
        leakage_pipe,
        X_test_leak,
        y_test_leak
    )

    results["leakage"] = leakage_result

    print("leakage", leakage_result)

    # Fairness report
    balanced_pipe = trained_models["logistic_balanced"]

    predictions = balanced_pipe.predict(X_test)

    groups = df.loc[X_test.index, "area_type"]

    report = group_report(
        y_test,
        predictions,
        groups
    )

    print("Group Report:")
    print(report)

    # Save model results
    os.makedirs("out", exist_ok=True)

    with open("out/metrics.json", "w") as file:
        json.dump(results, file, indent=4)


if __name__ == "__main__":
    main()
