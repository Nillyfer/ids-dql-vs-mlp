"""
rf.py - Random Forest baseline.

Hyperparameters follow Kara et al. (2025), Section V-D:
    n_estimators=100, criterion="gini", n_jobs=-1
The paper does not give max_depth, so we keep the default (None = full trees).
"""
from sklearn.ensemble import RandomForestClassifier


def build_rf(
    n_estimators=100,
    max_depth=None,
    criterion="gini",
    n_jobs=-1,          # use all CPU cores
    random_state=42
):
    # Create an untrained Random Forest
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        criterion=criterion,
        n_jobs=n_jobs,
        random_state=random_state
    )


def train_rf(X_train, y_train, **kwargs):
    # Build the model and fit it on the training data
    model = build_rf(**kwargs)
    model.fit(X_train, y_train)

    return model
