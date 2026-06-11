import numpy as np

embeddings = {
    "cat": np.array([0.1, 0.2, 0.9]),
    "dog": np.array([0.2, 0.3, 0.8]),
    "car": np.array([0.9, 0.1, 0.2])
}

target = embeddings["cat"]

for word ,vector in embeddings.items():
    similarity = np.dot(
        target, vector) / (np.linalg.norm(target) * np.linalg.norm(vector))
    print(f"Similarity between 'cat' and '{word}': {similarity:.4f}")

    print(
        word,
        round(similarity, 3)
    )