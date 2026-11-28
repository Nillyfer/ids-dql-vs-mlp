import numpy as np

# testing and exploring the results of the splits (using 'Bot_seed0.npz' but all splits should be same format)
data = np.load("data/processed/splits/Bot_seed0.npz")

print(data.files)

print(data['train'][:5])
print(data['val'][:5])
print(data['test'][:5])
print(data['n_rows'])
print(data['test_size'])
print(data['val_size'])

