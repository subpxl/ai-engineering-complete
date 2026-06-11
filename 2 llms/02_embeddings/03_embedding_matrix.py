import numpy as np

vocab = {
    "cat": 0,
    "dog": 1,
    "car": 2
}

embedding_matrix = np.array([
    [0.1, 0.2, 0.9],
    [0.2, 0.3, 0.8],
    [0.9, 0.1, 0.2]
])


word="dog"

token_id = vocab[word]
vector = embedding_matrix[token_id]
print("Token ID:")
print(token_id)

print("\nVector:")
print(vector)
print(f"{word} -> {vector}")
