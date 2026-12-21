import time
import pandas as pd

from sklearn.model_selection import (
    GridSearchCV,
    StratifiedGroupKFold
)

from config import (
    RANDOM_STATE,
    N_SPLITS,
    SCORING,
    TABLES_DIR
)


def tune_model(
    name,
    model,
    parameters,
    X_train,
    y_train,
    groups_train
):

    print("\n" + "=" * 60)
    print("TRAINING:", name)
    print("=" * 60)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    cv = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    search = GridSearchCV(
        estimator=model,
        param_grid=parameters,
        scoring=SCORING,
        cv=cv,
        n_jobs=-1,
        verbose=1,
        return_train_score=True,
        refit=True,
        error_score="raise"
    )

    start = time.perf_counter()

    search.fit(
        X_train,
        y_train,
        groups=groups_train
    )

    elapsed = time.perf_counter() - start

    results = pd.DataFrame(search.cv_results_)

    columns = [
        "params",
        "mean_train_score",
        "mean_test_score",
        "std_test_score",
        "mean_fit_time",
        "rank_test_score"
    ]

    results = results[columns].copy()

    results.columns = [
        "Hyperparameters",
        "Training_F1",
        "Validation_F1",
        "Validation_Std",
        "Mean_Fit_Time",
        "Rank"
    ]

    results = results.sort_values("Rank")

    results.to_csv(
        TABLES_DIR / f"{name}_hyperparameters.csv",
        index=False
    )

    print("\nHyperparameter comparison:")

    print(results.round(5).to_string(index=False))

    print("\nBest parameters:", search.best_params_)

    print("Best CV Macro F1:", round(search.best_score_, 6))

    print("Search time:", round(elapsed, 2), "seconds")

    return (
        search.best_estimator_,
        search.best_score_,
        search.best_params_,
        elapsed
    )