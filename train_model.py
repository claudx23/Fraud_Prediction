import pandas as pd
import numpy as np
import os, joblib, json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

def train_models():
    print("🚀 Melatih model dengan optimasi akurasi...")

    df = pd.read_csv("bank-full.csv")
    df_holdout = pd.read_csv("bank-predict zero.csv")
    target_col = "class"

    def preprocess_pipeline(df_train, df_holdout, target_col='class'):
        df_train = df_train.copy()
        df_holdout = df_holdout.copy()

        for c in df_train.select_dtypes(include='object').columns:
            df_train[c] = df_train[c].replace('unknown', np.nan)
        df_train = df_train.infer_objects(copy=False)

        for c in df_holdout.select_dtypes(include='object').columns:
            df_holdout[c] = df_holdout[c].replace('unknown', np.nan)
        df_holdout = df_holdout.infer_objects(copy=False)

        y = df_train[target_col]
        X_train = df_train.drop(columns=[target_col])
        X_holdout = df_holdout.drop(columns=[target_col], errors='ignore')

        num_cols = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
        cat_cols = X_train.select_dtypes(include=['object']).columns.tolist()

        label_encoder = LabelEncoder()
        y_enc = label_encoder.fit_transform(y)

        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])

        preprocessor = ColumnTransformer([
            ('num', numeric_transformer, num_cols),
            ('cat', categorical_transformer, cat_cols)
        ])

        X_train_prep = preprocessor.fit_transform(X_train)
        X_holdout_prep = preprocessor.transform(X_holdout)

        return X_train_prep, X_holdout_prep, preprocessor, label_encoder, y_enc

    X_train, X_holdout, preprocessor, le, y = preprocess_pipeline(df, df_holdout)
    X_train_split, X_test_split, y_train_split, y_test_split = train_test_split(
        X_train, y, test_size=0.2, random_state=42, stratify=y
    )

    rf = RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train_split, y_train_split)

    mlp = MLPClassifier(
        hidden_layer_sizes=(512, 256, 128),
        activation='relu',
        solver='adam',
        alpha=1e-4,
        batch_size=256,
        learning_rate='adaptive',
        max_iter=300,
        random_state=42
    )
    mlp.fit(X_train_split, y_train_split)

    rf_pred = rf.predict(X_test_split)
    mlp_pred = mlp.predict(X_test_split)
    rf_proba = rf.predict_proba(X_test_split)[:, 1]
    mlp_proba = mlp.predict_proba(X_test_split)[:, 1]

    ensemble_proba = (rf_proba + mlp_proba) / 2
    ensemble_pred = (ensemble_proba > 0.5).astype(int)

    metrics = {
        "RandomForest": {
            "accuracy": round(accuracy_score(y_test_split, rf_pred), 4),
            "f1": round(f1_score(y_test_split, rf_pred), 4),
            "roc_auc": round(roc_auc_score(y_test_split, rf_proba), 4)
        },
        "MLP": {
            "accuracy": round(accuracy_score(y_test_split, mlp_pred), 4),
            "f1": round(f1_score(y_test_split, mlp_pred), 4),
            "roc_auc": round(roc_auc_score(y_test_split, mlp_proba), 4)
        },
        "Ensemble": {
            "accuracy": round(accuracy_score(y_test_split, ensemble_pred), 4),
            "f1": round(f1_score(y_test_split, ensemble_pred), 4),
            "roc_auc": round(roc_auc_score(y_test_split, ensemble_proba), 4)
        }
    }

    os.makedirs("model", exist_ok=True)
    joblib.dump(rf, "model/random_forest_large.joblib")
    joblib.dump(mlp, "model/deep_nn_large.joblib")
    joblib.dump(preprocessor, "model/preprocessor_large.joblib")
    joblib.dump(le, "model/label_encoder.joblib")

    with open("model/metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print("✅ Model berhasil disimpan dengan akurasi tinggi:")
    print(json.dumps(metrics, indent=4))

if __name__ == "__main__":
    train_models()
