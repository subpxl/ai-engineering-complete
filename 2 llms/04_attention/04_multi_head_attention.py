# # Up to now, we have built a complete attention mechanism:
# # X
# #  ↓
# # Q,K,V
# #  ↓
# # QKᵀ
# #  ↓
# # ÷ √dₖ
# #  ↓
# # Softmax
# #  ↓
# # Weights
# #  ↓
# # Weights × V
# #  ↓
# # Output

# # Output

# # This is called a single attention head.

# # The question is:

# # Why not just use one head?

# # Because language contains many different relationships simultaneously.

# # Motivation

# # Consider:

# # The scientist who wrote the paper won the award.

# # When processing:

# # won

# # one attention pattern may focus on:

# # scientist

# # to find the subject.

# # Another may focus on:

# # paper

# # to understand the relative clause.

# # Another may focus on:

# # award

# # to understand the object.

# # A single attention head has limited capacity.

# # The transformer therefore learns multiple attention patterns in parallel.

# Core Idea

# Instead of:

# 1 attention head

# use:

# Head 1
# Head 2
# Head 3
# ...
# Head h

# Each head gets its own:

# WQ
# WK
# WV

# matrices.

# So every head learns different queries, keys, and values.


#                 Head 1
#               ↙
# X ────────────
#               ↘
#                 Head 2

#                 Head 3

#                 ...

#                 Head h

import numpy as np

# -----------------------------
# Softmax
# -----------------------------
def softmax(x):
    exp = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp / np.sum(exp, axis=-1, keepdims=True)

# -----------------------------
# Single Head Attention
# -----------------------------
def attention(Q, K, V):
    d_k = K.shape[-1]

    scores = Q @ K.T
    scores = scores / np.sqrt(d_k)

    weights = softmax(scores)

    output = weights @ V

    return output, weights

# -----------------------------
# Multi Head Attention
# -----------------------------
class MultiHeadAttention:

    def __init__(self, d_model, num_heads):

        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Learnable weight matrices
        self.Wq = np.random.randn(d_model, d_model) * 0.1
        self.Wk = np.random.randn(d_model, d_model) * 0.1
        self.Wv = np.random.randn(d_model, d_model) * 0.1

        # Output projection
        self.Wo = np.random.randn(d_model, d_model) * 0.1

    def split_heads(self, x):
        """
        x shape: (seq_len, d_model)

        return:
        (num_heads, seq_len, d_k)
        """

        seq_len = x.shape[0]

        x = x.reshape(
            seq_len,
            self.num_heads,
            self.d_k
        )

        return x.transpose(1, 0, 2)

    def combine_heads(self, x):
        """
        x shape:
        (num_heads, seq_len, d_k)

        return:
        (seq_len, d_model)
        """

        x = x.transpose(1, 0, 2)

        seq_len = x.shape[0]

        return x.reshape(
            seq_len,
            self.d_model
        )

    def forward(self, x):
        """
        x shape:
        (seq_len, d_model)
        """

        # Linear projections
        Q = x @ self.Wq
        K = x @ self.Wk
        V = x @ self.Wv

        # Split into heads
        Q = self.split_heads(Q)
        K = self.split_heads(K)
        V = self.split_heads(V)

        head_outputs = []

        for h in range(self.num_heads):

            out, _ = attention(
                Q[h],
                K[h],
                V[h]
            )

            head_outputs.append(out)

        # Stack heads
        head_outputs = np.stack(head_outputs)

        # Concatenate heads
        combined = self.combine_heads(head_outputs)

        # Final projection
        output = combined @ self.Wo

        return output

# -----------------------------
# Example
# -----------------------------

np.random.seed(42)

seq_len = 4
d_model = 8
num_heads = 2

# Input embeddings
x = np.random.randn(seq_len, d_model)

mha = MultiHeadAttention(
    d_model=d_model,
    num_heads=num_heads
)

output = mha.forward(x)

print("Input shape :", x.shape)
print("Output shape:", output.shape)

print("\nOutput:")
print(output)