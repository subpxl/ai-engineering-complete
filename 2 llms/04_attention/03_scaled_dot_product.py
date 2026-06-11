# Recap: Self-Attention

# From the previous lesson:

# scores = Q @ Kᵀ
# weights = softmax(scores)
# output = weights @ V

# or

# Attention(Q,K,V)=Softmax(QK
# T
# )V

# This works, but there is a problem.
# The Problem

# Suppose:

# q = [1, 2]
# k = [3, 4]

# Dot product:

# q · k

# = 1×3 + 2×4

# = 11

# Not too large.

# Now imagine:

# q = 64-dimensional
# k = 64-dimensional

# The dot product becomes the sum of 64 terms.

# Typical values become much larger.

# For modern models:

# 64
# 128
# 256
# 512
# 1024

# dimensions are common.

# Large dimensions produce large attention scores.

# Why Large Scores Are Bad

# Softmax converts scores into probabilities.

# Example:

# scores = [1, 2, 3]

# Softmax:

# [0.09, 0.24, 0.67]

# Reasonable.

# Now consider:

# scores = [100, 200, 300]

# Softmax becomes approximately:

# [0, 0, 1]

# Almost all probability goes to one token.

# The model becomes overly certain.

# Gradient Problem

# Training relies on gradients.

# When softmax saturates:

# [0,0,1]

# gradients become very small.

# Learning slows down.

# Sometimes learning becomes unstable.

# This was observed in the original Transformer paper.

# The Fix

# Divide by:

# √dₖ

# This normalizes the scale.

# Transformer formula becomes:

# Attention(Q,K,V)=Softmax(
# d
# k
# 	​

# 	​

# QK
# T
# 	​

# )V

# This is called Scaled Dot-Product Attention.

import numpy as np

def softmax(x):
    exp = np.exp(x- np.max(x,axis=-1,keepdims=True) )
    return exp / np.sum(exp,axis=-1,keepdims=True   )


Q = np.array([
    [1,0],
    [0,1],
    [1,1]
])

K = np.array([
    [1,0],
    [0,1],
    [1,1]
])

V = np.array([
    [10,0],
    [0,20],
    [30,30]
])

d_k = K.shape[1]

scores = Q@K.T
scaled_scores = scores/np.sqrt(d_k)

weights = softmax(scaled_scores)

output = weights @ V
print("Scores:\n", scores)
print("Scaled Scores:\n", scaled_scores)
print("Weights:\n", weights)
print("Output:\n", output)

# X
#  ↓
# Q,K,V
#  ↓
# QKᵀ
#  ↓
# ÷ √dₖ
#  ↓
# Softmax
#  ↓
# Weights
#  ↓
# Weights × V
#  ↓
# Output