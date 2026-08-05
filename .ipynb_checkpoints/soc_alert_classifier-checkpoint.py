"""
AI Alert Triage Classifier - NSL-KDD
--------------------------------------
Trains a RandomForest classifier to label network traffic as
normal (0) or attack (1), simulating a SOC alert triage use case:
reducing false positives / analyst alert fatigue while still
catching real attacks (recall).

Dataset: NSL-KDD (KDDTrain+.txt / KDDTest+.txt)
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report


# ---------------------------------------------------------------------
# 1. COLUMN NAMES
# NSL-KDD's raw .txt files have no header row, so we supply the
# official 41 feature names + label + difficulty (43 total).
# ---------------------------------------------------------------------
col_names = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
    "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty"
]


def load_data(path):
    """Load a raw NSL-KDD .txt file and attach proper column names."""
    return pd.read_csv(path, header=None, names=col_names)


def preprocess(df, encoder_columns=None):
    """
    Prepare a raw NSL-KDD dataframe for modeling.

    Steps:
      - Collapse the 23-value 'label' column into binary:
        0 = normal, 1 = any attack type.
      - One-hot encode categorical columns (protocol_type, service, flag)
        into 0/1 dummy columns, since RandomForest needs numeric input.
      - Drop columns that shouldn't be model inputs:
          'label'        -> replaced by 'label_binary'
          'difficulty'   -> metadata about the dataset, not a real
                            network feature (would leak info about
                            the answer indirectly)

    encoder_columns: pass the TRAIN set's dummy-encoded column list
    when preprocessing the TEST set, so both end up with identical
    columns in the same order (test data may not contain every
    'service'/'flag' value seen in train, or vice versa).
    """
    df = df.copy()

    # Binary label: normal -> 0, every attack name -> 1
    df["label_binary"] = df["label"].apply(lambda x: 0 if x == "normal" else 1)

    # One-hot encode the 3 categorical columns
    df_encoded = pd.get_dummies(df, columns=["protocol_type", "service", "flag"])

    # Separate features (X) from the answer (y)
    y = df_encoded["label_binary"]
    X = df_encoded.drop(columns=["label", "label_binary", "difficulty"])

    # Align train/test columns so both have the exact same feature set
    if encoder_columns is not None:
        X = X.reindex(columns=encoder_columns, fill_value=0)

    return X, y


def train_model(X_train, y_train):
    """Train a RandomForest classifier - a solid, low-tuning baseline
    for tabular data like this."""
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """
    Print evaluation metrics that matter for a SOC triage tool:
      - Confusion matrix: raw counts of TP / FP / TN / FN
      - Classification report: precision, recall, f1 per class

    In this context:
      False Positive = flagged as attack but was normal -> alert fatigue
      False Negative = flagged as normal but was an attack -> missed breach (worse)
    """
    y_pred = model.predict(X_test)

    print("Confusion matrix ([[TN, FP], [FN, TP]]):")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=["normal", "attack"]))

    return y_pred


def show_top_features(model, feature_names, top_n=15):
    """Show which network features the model relied on most -
    useful talking point: 'which signals actually predict an attack'."""
    importances = pd.Series(model.feature_importances_, index=feature_names)
    print(f"\nTop {top_n} most important features:")
    print(importances.sort_values(ascending=False).head(top_n))


if __name__ == "__main__":
    # ---- Load ----
    train_raw = load_data("KDDTrain+.txt")
    test_raw = load_data("KDDTest+.txt")

    # ---- Preprocess ----
    # Fit encoding on train, then align test to the same columns
    X_train, y_train = preprocess(train_raw)
    X_test, y_test = preprocess(test_raw, encoder_columns=X_train.columns)

    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

    # ---- Train ----
    model = train_model(X_train, y_train)

    # ---- Evaluate ----
    evaluate_model(model, X_test, y_test)

    # ---- Inspect ----
    show_top_features(model, X_train.columns)
