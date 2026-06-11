"""
Embedding Lookup
"""

embedding_table ={
    "cat":[0.1,0.2,0.3],
    "dog":[0.4,0.5,0.6],
    "car":[0.7,0.8,0.9]
}


word = "cat"
vector = embedding_table[word]
print("word")
print(word)
print("\nembedding")   
print(vector)

print(f"{word} -> {vector}")
