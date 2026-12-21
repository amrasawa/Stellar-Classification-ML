from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

from config import RANDOM_STATE


def get_adaboost():

    base_tree = DecisionTreeClassifier(
        random_state=RANDOM_STATE
    )

    model = AdaBoostClassifier(
        estimator=base_tree,
        random_state=RANDOM_STATE
    )

    parameters = {
        "n_estimators": [20, 50, 100],
        "estimator__max_depth": [1, 2, 3],
        "learning_rate": [0.1, 1.0]
    }

    return model, parameters