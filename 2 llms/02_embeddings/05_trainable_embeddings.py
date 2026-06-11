import numpy as np

VOCAB_SIZE=10000
EMBED_DIM=128

embedding_matrix = np.random.rand(VOCAB_SIZE, EMBED_DIM)

token_id = 123

vector =embedding_matrix[token_id]

print("Shape")
print(embedding_matrix.shape)

print("\nEmbedding token")
print(token_id)

print("\nEmbedded vector")
print(vector)
