import numpy as np

"""
Embedding
+
Position
=
Input to Transformer
"""


word_embedding = np.array([[0.1, 0.2, 0.3],
                            [0.4, 0.5, 0.6],
                              [0.7, 0.8, 0.9]])

position_embedding = np.array([[0.01, 0.02, 0.03],
                                [0.04, 0.05, 0.06], 
                                    [0.07, 0.08, 0.09]])


final_vector = (word_embedding + position_embedding)

print("Word Embedding:")
print(word_embedding)
print()
print("Position Embedding:")
print(position_embedding)
print()