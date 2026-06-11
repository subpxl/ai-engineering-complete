import numpy as np

"""
Sinusoidal Positional Encoding
"""

MAX_POS=10
DIM=8

encoding = np.zeros((MAX_POS, DIM))

for pos in range(MAX_POS):
    for i in range(0, DIM, 2):
        encoding[pos, i] = np.sin(pos / (10000 ** (i / DIM)))
        encoding[pos, i + 1] = np.cos(pos / (10000 ** ((i + 1) / DIM)))

print("Sinusoidal Positional Encoding:")
print(np.round(encoding, 4))