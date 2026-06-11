"""
Word-Level Tokenizer

Input:
    "the cat sat"

Output:
    ['the', 'cat', 'sat']
"""

class WordTokenizer:

    def tokenize(self, text):
        return text.lower().split()

    def build_vocab(self, texts):

        vocab = set()

        for text in texts:
            vocab.update(
                self.tokenize(text)
            )

        vocab = sorted(vocab)

        self.token_to_id = {
            word: idx
            for idx, word in enumerate(vocab)
        }

        self.id_to_token = {
            idx: word
            for word, idx in self.token_to_id.items()
        }

    def encode(self, text):

        return [
            self.token_to_id[token]
            for token in self.tokenize(text)
        ]

    def decode(self, ids):

        return " ".join(
            self.id_to_token[i]
            for i in ids
        )


corpus = [
    "the cat sat",
    "the dog ran",
    "the cat slept"
]

tokenizer = WordTokenizer()

tokenizer.build_vocab(corpus)

sentence = "the cat sat"

print("Vocabulary:")
print(tokenizer.token_to_id)

print("\nTokens:")
print(tokenizer.tokenize(sentence))

ids = tokenizer.encode(sentence)

print("\nIDs:")
print(ids)

print("\nDecoded:")
print(tokenizer.decode(ids))