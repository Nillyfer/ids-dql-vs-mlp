"""
train.py - Initialize and train the models.

Each model lives in its own file in src/models/ and has a train function
that takes (X_train, y_train) and returns a fitted model with .predict().
"""
import time

from models.mlp import train_mlp, train_mlp_cost
from models.rf import train_rf

# Training function for each model (add dql here later)
MODELS = {
    "rf": train_rf,
    "mlp": train_mlp,
    "mlp_cost": train_mlp_cost,
}

# Models that also get the validation set (to watch the validation loss).
# RF uses the paper's fixed settings, so it does not need it.
USES_VALIDATION = {"mlp", "mlp_cost"}


def train_model(model_name, split, seed):
    """Train one model on the training rows of a split.

    Returns the trained model and how long training took (seconds).
    """
    train_function = MODELS[model_name]

    extra = {}
    if model_name in USES_VALIDATION:
        extra = {"X_val": split.X_val, "y_val": split.y_val}

    start = time.time()
    model = train_function(split.X_train, split.y_train, random_state=seed, **extra)
    train_time = time.time() - start

    return model, train_time
