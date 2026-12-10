"""
train.py - Initialize and train the models.

Each model lives in its own file in src/models/ and has a train function
that takes (X_train, y_train) and returns a fitted model with .predict().
"""
import time

from models.mlp import train_mlp, train_mlp_cost, train_mlp_tuned
from models.rf import train_rf
from models.dql import train_dql, train_dql_gamma0, train_dql_tuned
from tune import load_tuned_config
from tune_dql import load_tuned_dql_config

# Training function for each model
MODELS = {
    "rf": train_rf,
    "mlp": train_mlp,
    "mlp_cost": train_mlp_cost,
    "mlp_tuned": train_mlp_tuned,   # needs results/<setup>/mlp_tuned.json from tune.py
    "dql": train_dql,
    "dql_g0": train_dql_gamma0,     # paper DQL with gamma = 0
    "dql_tuned": train_dql_tuned,   # needs results/<setup>/dql_tuned.json from tune_dql.py
}

# Models that also get the validation set (to watch the validation loss).
# RF uses the paper's fixed settings, so it does not need it.
# dql_tuned only uses it to set its threshold.
USES_VALIDATION = {"mlp", "mlp_cost", "mlp_tuned", "dql_tuned"}


def train_model(model_name, split, seed, setup="paper"):
    """Train one model on the training rows of a split.

    Returns the trained model and how long training took (seconds).
    """
    train_function = MODELS[model_name]

    extra = {}
    if model_name in USES_VALIDATION:
        extra = {"X_val": split.X_val, "y_val": split.y_val}
    if model_name == "mlp_tuned":
        # Settings tune.py picked for this held-out family
        extra["tuned_config"] = load_tuned_config(split.holdout, setup)
    if model_name == "dql_tuned":
        extra["tuned_config"] = load_tuned_dql_config(split.holdout, setup)

    start = time.time()
    model = train_function(split.X_train, split.y_train, random_state=seed, **extra)
    train_time = time.time() - start

    return model, train_time
