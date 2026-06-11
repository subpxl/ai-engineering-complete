"""
One-Hot Encoding

Every token becomes a sparse vector.
"""

vocab = {
    "cat":0,
    "dog"  :1,
    "car":2
}



size = len(vocab)

for word,idx in vocab.items():

    one_hot_vector = [0] * size
    one_hot_vector[idx] = 1

    print(f"{word} -> {one_hot_vector}")


