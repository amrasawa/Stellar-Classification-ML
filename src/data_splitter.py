import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from config import(
    FEATURES,
    PHOTOMETRIC_FEATURES,
    TARGET_COLUMN,
    ID_COLUMN,
    RANDOM_STATE,
    TEST_SIZE
)

#select features and class
def select_features(df):
    X=df[FEATURES].copy()
    y=df[TARGET_COLUMN].copy()

    groups=df[ID_COLUMN].copy()
    print("\n===== feature selection =====")
    print("\nselected features:", X.shape[1])
    print("\nfeature matrix shape:", X.shape)
    print("\ntarget vector shape:", y.shape)
    print("\ngrouping vector shape:", groups.shape)

    return X, y, groups

#split dataset

def split_data(X,y,groups):
    print("\n========== DATA SPLITTING ==========")

    holdout_folds = round(1 / TEST_SIZE)

    if not np.isclose(1 / holdout_folds, TEST_SIZE):
        raise ValueError(
            "TEST_SIZE must be the reciprocal of an integer."
        )

    splitter = StratifiedGroupKFold(
        n_splits=holdout_folds,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    train_indices, test_indices = next(
        splitter.split(X, y, groups)
    )

    # Create training and testing partitions

    X_train = X.iloc[train_indices].copy()
    X_test = X.iloc[test_indices].copy()

    y_train = y.iloc[train_indices].copy()
    y_test = y.iloc[test_indices].copy()

    groups_train = groups.iloc[train_indices].copy()
    groups_test = groups.iloc[test_indices].copy()

    print("Training samples:", len(X_train))

    print("Testing samples:", len(X_test))

    print(
        "Training percentage:",
        round(len(X_train) / len(X) * 100, 3)
    )

    print(
        "Testing percentage:",
        round(len(X_test) / len(X) * 100, 3)
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        groups_train,
        groups_test
    )


#VERIFY DATA SPLITTING

def verify_split(
        df,
        X_train,
        X_test,
        y_train,
        y_test,
        groups_train,
        groups_test
):
    print("\n========== SPLIT VERIFICATION ==========")

    print("X_train shape:", X_train.shape)

    print("X_test shape:", X_test.shape)

    print("y_train shape:", y_train.shape)

    print("y_test shape:", y_test.shape)

    # Compare class distributions

    distribution = pd.DataFrame({

        "Original": df[TARGET_COLUMN].value_counts(
            normalize=True
        ),

        "Training": y_train.value_counts(
            normalize=True
        ),

        "Testing": y_test.value_counts(
            normalize=True
        )

    })

    print("\nClass distribution (%):")

    print((distribution * 100).round(3))

    # Check overlapping row indices

    index_overlap = X_train.index.intersection(
        X_test.index
    )

    # Check overlapping object IDs

    group_overlap = set(groups_train).intersection(
        set(groups_test)
    )

    # Check overlapping coordinates and photometry

    matching_columns = (
            ["alpha", "delta"] + PHOTOMETRIC_FEATURES
    )

    train_objects = pd.MultiIndex.from_frame(
        df.loc[X_train.index, matching_columns]
    )

    test_objects = pd.MultiIndex.from_frame(
        df.loc[X_test.index, matching_columns]
    )

    object_overlap = train_objects.intersection(
        test_objects
    )

    print("\nOverlapping row indices:", len(index_overlap))

    print("Overlapping object IDs:", len(group_overlap))

    print(
        "Overlapping coordinates and photometry:",
        len(object_overlap)
    )

    # Validate the split

    if len(X_train) + len(X_test) != len(df):
        raise ValueError("Incorrect total sample count.")

    if len(index_overlap) > 0:
        raise ValueError("Overlapping rows detected.")

    if len(group_overlap) > 0:
        raise ValueError("Overlapping group IDs detected.")

    if len(object_overlap) > 0:
        raise ValueError("Repeated objects detected across sets.")

    print("\nData splitting verification passed.")

