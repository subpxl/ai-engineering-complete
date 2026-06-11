# What is Self-Attention?

# "Self" means the sentence attends to itself.

# Example:

# The cat chased the mouse

# When processing:

# chased

# the model looks at:

# The
# cat
# chased
# the
# mouse

# and decides which words are most relevant.

# Step 1: Start with Q, K, V

# From the previous file:

import numpy as np

def softmax(x):
    exp = np.exp(x )
    return exp / np.sum(exp,axis=1,keepdims=True   )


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

scores = Q@K.T

weights = softmax(scores)

output = weights @ V

print("Scores:\n", scores)
print("Weights:\n", weights)
print("Output:\n", output)

# Intuition Using Language

# Sentence:

# The cat drank milk

# When processing:

# drank

# its Query might ask:

# Who performed the action?

# The Key from:

# cat

# matches strongly.

# Therefore:

# cat's Value

# gets a larger weight.

# The final representation of "drank" becomes enriched with information from "cat".
