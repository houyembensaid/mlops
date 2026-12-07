"""Fonctions du pipeline ML : Customer Churn (Churn_Modelling.csv) + suivi MLflow."""

import os

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

plt.switch_backend("Agg")  # pas de fenêtre graphique (WSL)

DATA_PATH = "Churn_Modelling.csv"
TARGET = "Exited"
DROP_COLS = ["RowNumber", "CustomerId", "Surname"]
MODEL_PATH = "model.joblib"
SCALER_PATH = "scaler.joblib"
CM_PATH = "confusion_matrix.png"

# ==================== Configuration MLflow ====================
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT_NAME = "Churn_Prediction"


def setup_mlflow():
    """Connecte le code au serveur MLflow et choisit l'expérience."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)


# ==================== Pipeline ====================
def prepare_data():
    """Charge, nettoie, encode, découpe et normalise les données."""
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Fichier introuvable : {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    df = df.dropna().drop_duplicates()
    df = pd.get_dummies(df, columns=["Geography", "Gender"], drop_first=True, dtype=int)

    x = df.drop(columns=[TARGET])
    y = df[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)
    joblib.dump(scaler, SCALER_PATH)

    print(f"Données prêtes : train={x_train.shape}, test={x_test.shape}")
    return x_train, x_test, y_train, y_test


def train_model(x_train, y_train, n_estimators=100, max_depth=None):
    """Entraîne un RandomForest et l'enregistre dans MLflow."""
    setup_mlflow()
    model = RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth, random_state=42
    )
    model.fit(x_train, y_train)
    print("Modèle entraîné")

    with mlflow.start_run(run_name=f"rf_{n_estimators}_{max_depth}") as run:
        # 1) Hyperparamètres
        mlflow.log_param("model_type", "RandomForestClassifier")
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("random_state", 42)
        mlflow.log_param("train_size", len(y_train))

        # 2) Modèle
        # (MLflow 3.18 sérialise avec skops : on déclare le type interne
        #  des arbres comme "de confiance", c'est notre propre modèle)
        mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=x_train[:5],
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        # 3) Artefact : le scaler utilisé
        if os.path.exists(SCALER_PATH):
            mlflow.log_artifact(SCALER_PATH, artifact_path="preprocessing")

    # On garde l'id du run dans le modèle pour que l'évaluation
    # ajoute ses métriques dans le MÊME run (même après save/load).
    model.mlflow_run_id_ = run.info.run_id
    print(f"Run MLflow : {run.info.run_id}")
    return model


def evaluate_model(model, x_test, y_test):
    """Calcule les métriques, les enregistre dans MLflow et renvoie l'accuracy."""
    y_pred = model.predict(x_test)
    acc = accuracy_score(y_test, y_pred)
    metrics = {
        "accuracy": acc,
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
    }

    print(f"Accuracy : {acc:.4f}")
    print(confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    # Matrice de confusion en image
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plt.title("Matrice de confusion")
    plt.savefig(CM_PATH)
    plt.close()

    setup_mlflow()
    run_id = getattr(model, "mlflow_run_id_", None)
    with mlflow.start_run(run_id=run_id, run_name=None if run_id else "evaluation"):
        for name, value in metrics.items():
            mlflow.log_metric(name, value)
        mlflow.log_artifact(CM_PATH, artifact_path="plots")

    return acc


def save_model(model, path=MODEL_PATH):
    """Sauvegarde le modèle (et l'ajoute aux artefacts MLflow)."""
    joblib.dump(model, path)
    print(f"Modèle sauvegardé dans {path}")

    run_id = getattr(model, "mlflow_run_id_", None)
    if run_id:
        setup_mlflow()
        with mlflow.start_run(run_id=run_id):
            mlflow.log_artifact(path, artifact_path="joblib")


def load_model(path=MODEL_PATH):
    """Charge le modèle."""
    model = joblib.load(path)
    print(f"Modèle chargé depuis {path}")
    return model
