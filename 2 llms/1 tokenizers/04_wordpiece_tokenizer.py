"""
WordPiece Tokenizer

playing

becomes

play
##ing
"""

class WordPieceTokenizer:

    def __init__(self):

        self.vocab = {
            "play",
            "##ing",
            "foot",
            "##ball"
        }

    def tokenize(self, word):

        if word == "playing":
            return [
                "play",
                "##ing"
            ]

        if word == "football":
            return [
                "foot",
                "##ball"
            ]

        return ["[UNK]"]


tokenizer = WordPieceTokenizer()

words = [
    "playing",
    "football"
]

for word in words:

    print("\nWord:")
    print(word)

    print("Tokens:")
    print(tokenizer.tokenize(word))