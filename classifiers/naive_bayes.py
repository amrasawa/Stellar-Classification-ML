from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def get_naive_bayes():

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", GaussianNB())
    ])

    parameters = {
        "classifier__var_smoothing": [
            1e-11,
            1e-9,
            1e-7,
            1e-5,
            1e-3
        ]
    }

    return model, parameters