"""Pipeline Prefect - Atelier 3 + suivi MLflow (Atelier 5) - Customer Churn."""

import argparse
import subprocess
import sys

from prefect import flow, task

from main import prepare_data, train_model, evaluate_model, save_model, load_model

FILES = ["main.py", "model_pipeline.py", "pipeline_prefect.py"]

# ==================== Docker ====================
DOCKER_USER = "houyembensaid"
IMAGE_NAME = "houyem_bensaid_4_dasi7_mlops"
REMOTE_IMAGE = f"{DOCKER_USER}/{IMAGE_NAME}:latest"


# ==================== Tasks : code ====================
@task
def install_dependencies():
    """Installe les dépendances du projet."""
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], check=True
    )


@task
def format_code():
    """Formate le code avec black."""
    subprocess.run([sys.executable, "-m", "black", *FILES], check=True)


@task
def check_quality():
    """Vérifie la qualité du code avec pylint."""
    subprocess.run([sys.executable, "-m", "pylint", *FILES, "--exit-zero"], check=True)


@task
def check_security():
    """Vérifie la sécurité du code avec bandit."""
    subprocess.run([sys.executable, "-m", "bandit", "-ll", *FILES], check=False)


@task
def run_tests():
    """Exécute les tests unitaires avec pytest."""
    subprocess.run([sys.executable, "-m", "pytest", "tests/", "-v"], check=True)


# ==================== Tasks : API ====================
@task
def launch_api():
    """Lance l'API FastAPI avec uvicorn."""
    subprocess.run(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
        ],
        check=True,
    )


# ==================== Tasks : Docker ====================
@task
def docker_build():
    """Construit l'image Docker de l'application."""
    subprocess.run(["docker", "build", "-t", IMAGE_NAME, "."], check=True)


@task
def docker_push():
    """Tague l'image puis la pousse sur Docker Hub."""
    subprocess.run(["docker", "tag", IMAGE_NAME, REMOTE_IMAGE], check=True)
    subprocess.run(["docker", "push", REMOTE_IMAGE], check=True)


@task
def docker_run():
    """Lance le conteneur (API sur http://127.0.0.1:8000/docs)."""
    subprocess.run(
        ["docker", "run", "--rm", "-p", "8000:8000", IMAGE_NAME], check=True
    )


# ==================== Tasks : données / modèle ====================
@task
def t_prepare_data():
    """Prépare les données."""
    return prepare_data()


@task
def t_train_model(data, n_estimators=100, max_depth=None):
    """Entraîne le modèle (paramètres + modèle enregistrés dans MLflow)."""
    x_train, _, y_train, _ = data
    return train_model(x_train, y_train, n_estimators=n_estimators, max_depth=max_depth)


@task
def t_save_model(model):
    """Sauvegarde le modèle."""
    save_model(model)


@task
def t_load_model():
    """Charge le modèle."""
    return load_model()


@task
def t_evaluate_model(model, data):
    """Évalue le modèle (métriques enregistrées dans MLflow)."""
    _, x_test, _, y_test = data
    return evaluate_model(model, x_test, y_test)


# ==================== Flows ====================
@flow(name="code")
def code_flow():
    """Formatage, qualité, sécurité et tests."""
    format_code()
    check_quality()
    check_security()
    run_tests()


@flow(name="train")
def train_flow(n_estimators=100, max_depth=None):
    """Préparation des données + entraînement + sauvegarde."""
    data = t_prepare_data()
    model = t_train_model(data, n_estimators, max_depth)
    t_save_model(model)


@flow(name="evaluate")
def evaluate_flow():
    """Chargement du modèle + évaluation."""
    data = t_prepare_data()
    model = t_load_model()
    t_evaluate_model(model, data)


@flow(name="all")
def all_flow(n_estimators=100, max_depth=None):
    """Pipeline complet."""
    install_dependencies()
    code_flow()
    data = t_prepare_data()
    model = t_train_model(data, n_estimators, max_depth)
    t_save_model(model)
    t_evaluate_model(model, data)


@flow(name="mlflow")
def mlflow_flow(n_estimators=100, max_depth=None):
    """Entraînement + évaluation suivis dans MLflow (sans l'étape code)."""
    data = t_prepare_data()
    model = t_train_model(data, n_estimators, max_depth)
    t_save_model(model)
    t_evaluate_model(model, data)


@flow(name="api")
def api_flow():
    """Lancement de l'API FastAPI."""
    launch_api()


@flow(name="cd")
def cd_flow():
    """Partie CD : build de l'image, push sur Docker Hub, lancement."""
    docker_build()
    docker_push()
    docker_run()


# ==================== Lancement ====================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect")
    parser.add_argument(
        "--flow",
        required=True,
        choices=["all", "train", "entrainement", "evaluate", "code", "mlflow", "api", "cd"],
    )
    parser.add_argument("--n_estimators", type=int, default=100)
    parser.add_argument("--max_depth", type=int, default=None)
    args = parser.parse_args()

    if args.flow == "all":
        all_flow(args.n_estimators, args.max_depth)
    elif args.flow in ("train", "entrainement"):
        train_flow(args.n_estimators, args.max_depth)
    elif args.flow == "evaluate":
        evaluate_flow()
    elif args.flow == "code":
        code_flow()
    elif args.flow == "mlflow":
        mlflow_flow(args.n_estimators, args.max_depth)
    elif args.flow == "api":
        api_flow()
    elif args.flow == "cd":
        cd_flow()
