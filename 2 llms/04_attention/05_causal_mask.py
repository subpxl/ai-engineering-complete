import numpy as np


def softmax(x):
    exp = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp / np.sum(exp, axis=-1, keepdims=True)

def create_causal_mask(seq_len):
    """
    Creates a lower-triangular mask.

    Example for seq_len=4:

    [[1 0 0 0]
     [1 1 0 0]
     [1 1 1 0]
     [1 1 1 1]]
    """

    return np.tril(np.ones((seq_len, seq_len)))

def attention(Q, K, V, mask=None):

    d_k = K.shape[-1]

    scores = Q @ K.T
    scores = scores / np.sqrt(d_k)

    if mask is not None:
        scores = np.where(mask == 0, -1e9, scores)

    weights = softmax(scores)

    output = weights @ V

    return output, weights


# -----------------------------------
# Example
# -----------------------------------

np.random.seed(42)

seq_len = 4
d_model = 4

# Dummy input
X = np.random.randn(seq_len, d_model)

# For learning, use X directly as Q,K,V
Q = X
K = X
V = X

# Create causal mask
mask = create_causal_mask(seq_len)

output, weights = attention(
    Q,
    K,
    V,
    mask
)

print("Input:")
print(X)

print("\nCausal Mask:")
print(mask)

print("\nAttention Weights:")
print(np.round(weights, 3))

print("\nOutput:")
print(np.round(output, 3))