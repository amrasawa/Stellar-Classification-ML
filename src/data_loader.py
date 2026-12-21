import pandas as pd
from config import DATA_FILE, TARGET_COLUMN, ID_COLUMN

# load dataset

def load_data(file_path=DATA_FILE):
    if not file_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )
    df=pd.read_csv(
        file_path,
        dtype={ID_COLUMN: "string"}
    )
    return df

#inspect dataset

def inspect_data(df):
    print("\n====Dataset Shape====")
    print("Number of rows:", df.shape[0])
    print("Number of columns:", df.shape[1])

    print("\n========== COLUMN NAMES ==========")
    print(df.columns.tolist())

    print("\n========== FIRST FIVE ROWS ==========")
    print(df.head().to_string())

    print("\n========== DATASET INFORMATION ==========")
    df.info()

    print("\n========== MISSING VALUES ==========")
    print(df.isnull().sum())

    print("\n========== DUPLICATE ROWS ==========")
    print("Total duplicate rows:", df.duplicated().sum())

    print("\n========== REPEATED OBJECT IDs ==========")
    print("Unique object IDs:", df[ID_COLUMN].nunique())
    print("Repeated IDs:", df[ID_COLUMN].duplicated().sum())

    print("\n========== CLASS DISTRIBUTION ==========")
    print(df[TARGET_COLUMN].value_counts())

    print("\n========== CLASS PERCENTAGES ==========")

    percentages = (
        df[TARGET_COLUMN]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    print(percentages)

    print("\n========== DESCRIPTIVE STATISTICS ==========")
    print(df.describe().T.to_string())