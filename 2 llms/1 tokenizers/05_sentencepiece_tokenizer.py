"""
SentencePiece Style Tokenizer

Uses ▁ to represent spaces.
"""

class SentencePieceDemo:

    def tokenize(self, text):

        words = text.split()

        return [
            "▁" + word
            for word in words
        ]

    def detokenize(self, tokens):

        text = ""

        for token in tokens:
            text += token.replace("▁", " ")

        return text.strip()


tokenizer = SentencePieceDemo()

text = "I love machine learning"

tokens = tokenizer.tokenize(text)

print("Text:")
print(text)

print("\nTokens:")
print(tokens)

print("\nRecovered:")
print(
    tokenizer.detokenize(tokens)
)