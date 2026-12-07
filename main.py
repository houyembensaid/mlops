"""Point d'entrée : exécute toutes les étapes du pipeline."""

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


def main():
    """Prépare, entraîne, sauvegarde, recharge et évalue le modèle."""
    x_train, x_test, y_train, y_test = prepare_data()
    model = train_model(x_train, y_train)
    save_model(model)
    model = load_model()
    evaluate_model(model, x_test, y_test)


if __name__ == "__main__":
    main()
