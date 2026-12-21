import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)

from config import (
    TABLES_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    CLASS_ORDER,
    FIGURE_DPI
)


def evaluate_model(
    name,
    model,
    X_test,
    y_test,
    cv_score,
    best_params,
    training_time
):

    print("\n" + "=" * 60)
    print("FINAL EVALUATION:", name)
    print("=" * 60)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Predictions

    y_pred = model.predict(X_test)

    # Evaluation metrics

    results = {

        "Model": name,

        "CV_Macro_F1": cv_score,

        "Accuracy": accuracy_score(
            y_test, y_pred
        ),

        "Precision": precision_score(
            y_test, y_pred,
            average="macro",
            zero_division=0
        ),

        "Recall": recall_score(
            y_test, y_pred,
            average="macro",
            zero_division=0
        ),

        "F1": f1_score(
            y_test, y_pred,
            average="macro",
            zero_division=0
        ),

        "Balanced_Accuracy": balanced_accuracy_score(
            y_test, y_pred
        ),

        "Search_Time_seconds": training_time,

        "Best_Parameters": str(best_params)
    }

    # Classification report

    print(
        classification_report(
            y_test,
            y_pred,
            labels=CLASS_ORDER,
            digits=5,
            zero_division=0
        )
    )

    report = classification_report(
        y_test,
        y_pred,
        labels=CLASS_ORDER,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).T.to_csv(
        TABLES_DIR / f"{name}_classification_report.csv"
    )

    # Confusion matrix

    fig, ax = plt.subplots(figsize=(7, 6))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        labels=CLASS_ORDER,
        cmap="Blues",
        values_format="d",
        colorbar=False,
        ax=ax
    )

    ax.set_title(
        f"{name} - Confusion Matrix",
        fontweight="bold"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / f"{name}_confusion_matrix.png",
        dpi=FIGURE_DPI,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Save trained model

    joblib.dump(
        model,
        MODELS_DIR / f"{name}.joblib"
    )

    return results


def compare_models(all_results):

    comparison = pd.DataFrame(all_results)

    comparison = comparison.sort_values(
        "F1",
        ascending=False
    )

    comparison.to_csv(
        TABLES_DIR / "model_comparison.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("FINAL MODEL COMPARISON")
    print("=" * 60)

    print(
        comparison.drop(
            columns=["Best_Parameters"]
        ).round(5).to_string(index=False)
    )

    # Comparison figure

    metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1"
    ]

    ax = comparison.set_index("Model")[metrics].plot(
        kind="bar",
        figsize=(12, 7),
        color=[
            "#4361EE",
            "#2A9D8F",
            "#F4A261",
            "#8B5CF6"
        ],
        width=0.75
    )

    for container in ax.containers:

        ax.bar_label(
            container,
            fmt="%.3f",
            padding=3,
            fontsize=9
        )

    ax.set_title(
        "Classification Model Performance",
        fontsize=16,
        fontweight="bold"
    )

    ax.set_ylabel("Score")

    ax.set_xlabel("Machine Learning Algorithm")

    ax.set_ylim(0, 1.15)

    ax.tick_params(axis="x", rotation=0)

    ax.legend(
        loc="upper center",
        ncol=4
    )

    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "model_comparison.png",
        dpi=FIGURE_DPI,
        bbox_inches="tight"
    )

    plt.close()

    return comparison