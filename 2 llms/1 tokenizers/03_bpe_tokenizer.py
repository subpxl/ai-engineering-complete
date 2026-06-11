"""
Simplified BPE Tokenizer

Shows how:
l + o -> lo
lo + w -> low

are learned automatically.
"""

from collections import Counter


class BPEDemo:

    def get_stats(self, words):

        pairs = Counter()

        for word in words:

            for i in range(len(word)-1):

                pair = (
                    word[i],
                    word[i+1]
                )

                pairs[pair] += 1

        return pairs

    def merge_pair(self, pair, words):

        result = []

        for word in words:

            new_word = []

            i = 0

            while i < len(word):

                if (
                    i < len(word)-1 and
                    word[i] == pair[0] and
                    word[i+1] == pair[1]
                ):
                    new_word.append(
                        pair[0] + pair[1]
                    )
                    i += 2

                else:
                    new_word.append(word[i])
                    i += 1

            result.append(new_word)

        return result


corpus = [
    list("low"),
    list("lower"),
    list("lowest")
]

bpe = BPEDemo()

print("Initial Corpus")

for word in corpus:
    print(word)

stats = bpe.get_stats(corpus)

best_pair = stats.most_common(1)[0][0]

print("\nMost Common Pair:")
print(best_pair)

corpus = bpe.merge_pair(
    best_pair,
    corpus
)

print("\nAfter Merge")

for word in corpus:
    print(word)