"""
train.py - Initialize and train the models.

Each model lives in its own file in src/models/ and has a train function
that takes (X_train, y_train) and returns a fitted model with .predict().
"""
import time

from models.rf import train_rf
from models.dql import train_dql


# Training function for each model (add mlp and dql here later)
MODELS = {
    "rf": train_rf,
    "dql": train_dql,
}


def train_model(model_name, split, seed):
    """Train one model on the training rows of a split.

    Returns the trained model and how long training took (seconds).
    """
    train_function = MODELS[model_name]

    start = time.time()
    model = train_function(split.X_train, split.y_train, random_state=seed)
    train_time = time.time() - start

    return model, train_time
