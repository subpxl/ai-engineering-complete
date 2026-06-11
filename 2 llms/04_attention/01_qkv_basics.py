import numpy as np



# Input Matrix  

# Suppose we have three words:

# I love AI

# After embedding + positional encoding:
X = np.array([
    [1.0, 0.5, 0.2],
    [0.3, 1.2, 0.8],
    [1.1, 0.7, 1.5]
])

# Shape:

# (3,3)

# meaning:

# 3 tokens
# 3-dimensional embeddings

 

WQ = np.random.rand(3, 3)
WK = np.random.rand(3, 3)
WV= np.random.rand(3, 3)

Q=X @ WQ
K=X @ WK
V=X @ WV


print("Q")
print(Q)

print("K")
print(K)

print("V")
print(V)