from src.data_loader import load_data

from src.preprocessing import clean_data

from src.data_splitter import (
    select_features,
    split_data,
    verify_split
)

from classifiers.naive_bayes import get_naive_bayes
from classifiers.random_forest import get_random_forest
from classifiers.adaboost import get_adaboost

from src.model_selection import tune_model

from src.evaluation import (
    evaluate_model,
    compare_models
)


def main():

    print("=" * 60)
    print("STELLAR CLASSIFICATION PROJECT")
    print("=" * 60)

    # 1. Load and clean dataset

    df = load_data()

    cleaned_df = clean_data(df)

    # 2. Feature selection

    X, y, groups = select_features(cleaned_df)

    # 3. Dataset splitting

    (
        X_train,
        X_test,
        y_train,
        y_test,
        groups_train,
        groups_test
    ) = split_data(X, y, groups)

    verify_split(
        cleaned_df,
        X_train,
        X_test,
        y_train,
        y_test,
        groups_train,
        groups_test
    )

    # 4. Define classifiers

    classifiers = {

        "Naive_Bayes": get_naive_bayes(),

        "Random_Forest": get_random_forest(),

        "AdaBoost": get_adaboost()
    }

    # 5. Hyperparameter tuning

    trained_models = {}

    for name, (model, parameters) in classifiers.items():

        trained_models[name] = tune_model(
            name,
            model,
            parameters,
            X_train,
            y_train,
            groups_train
        )

    # 6. Final testing

    all_results = []

    for name, model_data in trained_models.items():

        (
            best_model,
            cv_score,
            best_params,
            training_time
        ) = model_data

        result = evaluate_model(
            name,
            best_model,
            X_test,
            y_test,
            cv_score,
            best_params,
            training_time
        )

        all_results.append(result)

    # 7. Compare algorithms

    compare_models(all_results)

    print("\nAll experiments completed successfully.")


if __name__ == "__main__":
    main()