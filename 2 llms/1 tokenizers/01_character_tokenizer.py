"""
Character-Level Tokenizer

Input:
    "cat"

Output:
    ['c', 'a', 't']

Every character becomes a token.
"""

class CharacterTokenizer:

    def tokenize(self, text):
        return list(text)

    def build_vocab(self, text):
        chars = sorted(set(text))

        self.token_to_id = {
            char: idx
            for idx, char in enumerate(chars)
        }

        self.id_to_token = {
            idx: char
            for char, idx in self.token_to_id.items()
        }

    def encode(self, text):
        return [
            self.token_to_id[c]
            for c in text
        ]

    def decode(self, ids):
        return "".join(
            self.id_to_token[i]
            for i in ids
        )


tokenizer = CharacterTokenizer()

text = "cat"

tokenizer.build_vocab(text)

print("Original Text:")
print(text)

tokens = tokenizer.tokenize(text)

print("\nTokens:")
print(tokens)

encoded = tokenizer.encode(text)

print("\nEncoded:")
print(encoded)

decoded = tokenizer.decode(encoded)

print("\nDecoded:")
print(decoded)