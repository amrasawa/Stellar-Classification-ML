from sklearn.ensemble import RandomForestClassifier

from config import RANDOM_STATE


def get_random_forest():

    model = RandomForestClassifier(
        random_state=RANDOM_STATE,
        n_jobs=1
    )

    parameters = {
        "n_estimators": [20, 50, 100],
        "max_depth": [None, 10, 20]
    }

    return model, parameters