import numpy as np

# testing and exploring the results of the splits (using 'Bot_seed0.npz' but all splits should be same format)
data = np.load("data/processed/splits/extended/Bot_seed0.npz")

print(data.files)

print(data['train'][:5])
print(data['val'][:5])
print(data['test'][:5])
print(data['n_rows'])
print(data['n_used'])
print(data['test_size'])
print(data['val_size'])

data2 = np.load("data/processed/splits/paper/DDoS_seed0.npz")

print(data2.files)

print(data2['train'][:5])
print(data2['val'][:5])
print(data2['test'][:5])
print(data2['n_rows'])
print(data2['n_used'])
print(data2['test_size'])
print(data2['val_size'])