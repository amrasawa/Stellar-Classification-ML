import numpy as np
from decimal import Decimal
from config import(
    FEATURES,
    PHOTOMETRIC_FEATURES,
    ID_COLUMN,
    TARGET_COLUMN,
    INVALID_MAGNITUDE
)

#investigate invalid values
def check_invalid_values(df):
    print("\n===invalid values===")
    invalid_mask=(
        df[PHOTOMETRIC_FEATURES]==INVALID_MAGNITUDE
    )
    print("\nInvalid values per feature:")
    print(invalid_mask.sum())
    invalid_rows=df.loc[invalid_mask.any(axis=1)]
    print("\nnumber of affected rows:", len(invalid_rows))
    print("\nAffected Observations:")
    print(invalid_rows.head(10).to_string())
    print("\nInfinite values per feature:")
    print(np.isinf(df[FEATURES]).sum())

#repeated object IDs

def check_repeated_ids(df):
    print("\n===object ID investigation===")
    id_counts=df[ID_COLUMN].value_counts()
    repeated_ids = id_counts[id_counts > 1]

    print("Total observations:", len(df))

    print("Unique IDs:", len(id_counts))

    print("Distinct repeated IDs:", len(repeated_ids))

    print(
        "Rows belonging to repeated IDs:",
        repeated_ids.sum()
    )

    print(
        "Maximum observations per ID:",
        id_counts.max()
    )

    print("\nID frequency distribution:")

    print(id_counts.value_counts().sort_index())

    # Investigate repeated observations

    repeated_rows = df[
        df[ID_COLUMN].duplicated(keep=False)
    ]

    grouped = repeated_rows.groupby(ID_COLUMN)

    # Check different class labels

    class_counts = grouped[TARGET_COLUMN].nunique()

    print(
        "\nIDs with different class labels:",
        (class_counts > 1).sum()
    )

    # Check different spatial coordinates

    coordinate_counts = grouped[
        ["alpha", "delta"]
    ].nunique()

    different_coordinates = (
            coordinate_counts > 1
    ).any(axis=1)

    print(
        "IDs with different coordinates:",
        different_coordinates.sum()
    )

    # Check different photometric measurements

    feature_counts = grouped[
        PHOTOMETRIC_FEATURES
    ].nunique()

    different_features = (
            feature_counts > 1
    ).any(axis=1)

    print(
        "IDs with different photometric values:",
        different_features.sum()
    )

    # Display examples

    example_ids = repeated_ids.head(3).index

    examples = df[
        df[ID_COLUMN].isin(example_ids)
    ]

    columns = [
        ID_COLUMN,
        "alpha",
        "delta",
        *FEATURES,
        TARGET_COLUMN
    ]

    print("\nExamples of repeated IDs:")

    print(
        examples[columns]
        .sort_values(ID_COLUMN)
        .groupby(ID_COLUMN)
        .head(5)
        .to_string()
    )

# ID precision Investigation
def check_id_precision(df):
    print("\n========== ID PRECISION ANALYSIS ==========")

    original_ids = df[ID_COLUMN].str.strip()

    # Detect scientific notation

    scientific_mask = original_ids.str.contains(
        r"[eE]",
        regex=True,
        na=False
    )

    print(
        "IDs in scientific notation:",
        scientific_mask.sum()
    )

    print(
        "IDs in regular notation:",
        (~scientific_mask).sum()
    )

    # Convert without introducing floating-point rounding

    ids = original_ids.map(
        lambda value: int(Decimal(value))
    )

    # Investigate numerical precision

    divisible_by_256 = (ids % 256 == 0)

    print(
        "\nIDs divisible by 256:",
        divisible_by_256.sum()
    )

    print(
        "Percentage divisible by 256:",
        round(divisible_by_256.mean() * 100, 2)
    )

    print("\nMost common remainders:")

    print((ids % 256).value_counts().head(10))

    # Check unique IDs after conversion

    print(
        "\nUnique IDs before conversion:",
        original_ids.nunique()
    )
    print(
        "Unique IDs after conversion:",
        ids.nunique()
    )

# DATA QUALITY REPORT

def investigate_data_quality(df):

    check_invalid_values(df)

    check_repeated_ids(df)

    check_id_precision(df)


#------------------------
#data set cleaning
def clean_data(df):

    print("\n========== DATA CLEANING ==========")

    # Preserve the original dataset

    cleaned_df = df.copy()

    original_rows = len(cleaned_df)

    # Standardize target labels

    cleaned_df[TARGET_COLUMN] = (
        cleaned_df[TARGET_COLUMN]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    # Replace invalid photometric measurements

    cleaned_df[PHOTOMETRIC_FEATURES] = (
        cleaned_df[PHOTOMETRIC_FEATURES]
        .replace(INVALID_MAGNITUDE, np.nan)
    )

    # Replace infinite values

    cleaned_df[FEATURES] = (
        cleaned_df[FEATURES]
        .replace([np.inf, -np.inf], np.nan)
    )

    # Remove incomplete observations

    required_columns = FEATURES + [TARGET_COLUMN]

    cleaned_df = cleaned_df.dropna(
        subset=required_columns
    )

    incomplete_rows = original_rows - len(cleaned_df)

    # Remove exact duplicate records

    rows_before_duplicates = len(cleaned_df)

    cleaned_df = cleaned_df.drop_duplicates()

    duplicate_rows = (
        rows_before_duplicates - len(cleaned_df)
    )

    # Reset row indices

    cleaned_df = cleaned_df.reset_index(drop=True)

    # Cleaning report

    print("Original rows:", original_rows)

    print("Incomplete rows removed:", incomplete_rows)

    print("Duplicate rows removed:", duplicate_rows)

    print("Total rows removed:", original_rows - len(cleaned_df))

    print("Remaining rows:", len(cleaned_df))

    print("Cleaned dataset shape:", cleaned_df.shape)

    return cleaned_df


# verify that the dataset is clean
def verify_cleaned_data(df):

    print("\n========== CLEANING VERIFICATION ==========")

    required_columns = FEATURES + [TARGET_COLUMN]

    missing_values = (
        df[required_columns].isna().sum().sum()
    )

    invalid_values = (
        df[PHOTOMETRIC_FEATURES] == INVALID_MAGNITUDE
    ).sum().sum()

    infinite_values = (
        np.isinf(df[FEATURES]).sum().sum()
    )

    duplicate_rows = df.duplicated().sum()

    print("Missing values:", missing_values)

    print("Invalid measurements:", invalid_values)

    print("Infinite values:", infinite_values)

    print("Duplicate rows:", duplicate_rows)

    print("\nClass distribution after cleaning:")

    print(df[TARGET_COLUMN].value_counts())

    print("\nFeature statistics after cleaning:")

    print(df[FEATURES].describe().T.to_string())

    # Investigate potentially repeated observations

    coordinate_columns = ["alpha", "delta"]

    repeated_coordinates = df.duplicated(
        subset=coordinate_columns
    ).sum()

    repeated_photometry = df.duplicated(
        subset=PHOTOMETRIC_FEATURES
    ).sum()

    repeated_observations = df.duplicated(
        subset=coordinate_columns + PHOTOMETRIC_FEATURES
    ).sum()

    print("\n========== OBSERVATION ANALYSIS ==========")

    print("Repeated coordinates:", repeated_coordinates)

    print("Repeated photometry:", repeated_photometry)

    print(
        "Repeated coordinates and photometry:",
        repeated_observations
    )

    # Validate cleaning results

    if any([
        missing_values,
        invalid_values,
        infinite_values,
        duplicate_rows
    ]):
        raise ValueError(
            "Data cleaning verification failed."
        )

    print("\nData cleaning verification passed.")

#inspect repeated observation
def inspect_repeated_observations(df):

    print("\n========== REPEATED OBSERVATIONS ==========")

    matching_columns = (
        ["alpha", "delta"] + PHOTOMETRIC_FEATURES
    )

    # Find all observations sharing the same
    # coordinates and photometric measurements

    repeated_mask = df.duplicated(
        subset=matching_columns,
        keep=False
    )

    repeated_df = df.loc[repeated_mask].copy()

    print(
        "Number of involved observations:",
        len(repeated_df)
    )

    if repeated_df.empty:

        print("No repeated observations found.")

        return

    # Display observations vertically

    print("\nRepeated observations:")

    print(repeated_df.T.to_string())

    # Identify differences between observations

    different_columns = repeated_df.columns[
        repeated_df.nunique(dropna=False) > 1
    ]

    print("\nColumns with different values:")

    print(different_columns.tolist())

    print("\nDifferences:")

    print(
        repeated_df[different_columns]
        .T
        .to_string()
    )