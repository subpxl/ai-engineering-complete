# 04_mini_transformer.py

import numpy as np


# ---------------------------------
# Utilities
# ---------------------------------

def softmax(x):
    exp = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp / np.sum(exp, axis=-1, keepdims=True)


# ---------------------------------
# LayerNorm
# ---------------------------------

class LayerNorm:

    def __init__(self, d_model, eps=1e-5):

        self.gamma = np.ones(d_model)
        self.beta = np.zeros(d_model)
        self.eps = eps

    def forward(self, x):

        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)

        x_norm = (x - mean) / np.sqrt(var + self.eps)

        return self.gamma * x_norm + self.beta


# ---------------------------------
# Feed Forward
# ---------------------------------

class FeedForward:

    def __init__(self, d_model, d_ff):

        self.W1 = np.random.randn(d_model, d_ff) * 0.1
        self.b1 = np.zeros((1, d_ff))

        self.W2 = np.random.randn(d_ff, d_model) * 0.1
        self.b2 = np.zeros((1, d_model))

    def relu(self, x):
        return np.maximum(0, x)

    def forward(self, x):

        x = x @ self.W1 + self.b1
        x = self.relu(x)

        return x @ self.W2 + self.b2


# ---------------------------------
# Multi Head Attention
# ---------------------------------

class MultiHeadAttention:

    def __init__(self, d_model, num_heads):

        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.Wq = np.random.randn(d_model, d_model) * 0.1
        self.Wk = np.random.randn(d_model, d_model) * 0.1
        self.Wv = np.random.randn(d_model, d_model) * 0.1

        self.Wo = np.random.randn(d_model, d_model) * 0.1

    def split_heads(self, x):

        seq_len = x.shape[0]

        x = x.reshape(
            seq_len,
            self.num_heads,
            self.d_k
        )

        return x.transpose(1, 0, 2)

    def combine_heads(self, x):

        x = x.transpose(1, 0, 2)

        seq_len = x.shape[0]

        return x.reshape(
            seq_len,
            self.d_model
        )

    def causal_mask(self, seq_len):

        return np.tril(
            np.ones((seq_len, seq_len))
        )

    def attention(self, Q, K, V):

        scores = Q @ K.T
        scores = scores / np.sqrt(self.d_k)

        seq_len = scores.shape[0]

        mask = self.causal_mask(seq_len)

        scores = np.where(
            mask == 0,
            -1e9,
            scores
        )

        weights = softmax(scores)

        return weights @ V

    def forward(self, x):

        Q = x @ self.Wq
        K = x @ self.Wk
        V = x @ self.Wv

        Q = self.split_heads(Q)
        K = self.split_heads(K)
        V = self.split_heads(V)

        heads = []

        for h in range(self.num_heads):

            out = self.attention(
                Q[h],
                K[h],
                V[h]
            )

            heads.append(out)

        heads = np.stack(heads)

        concat = self.combine_heads(heads)

        return concat @ self.Wo


# ---------------------------------
# Transformer Block
# ---------------------------------

class TransformerBlock:

    def __init__(
        self,
        d_model,
        num_heads,
        d_ff
    ):

        self.attn = MultiHeadAttention(
            d_model,
            num_heads
        )

        self.ffn = FeedForward(
            d_model,
            d_ff
        )

        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)

    def forward(self, x):

        attn_out = self.attn.forward(x)

        x = self.norm1.forward(
            x + attn_out
        )

        ffn_out = self.ffn.forward(x)

        x = self.norm2.forward(
            x + ffn_out
        )

        return x


# ---------------------------------
# Mini GPT
# ---------------------------------

class MiniGPT:

    def __init__(
        self,
        vocab_size,
        max_seq_len,
        d_model,
        num_heads,
        d_ff,
        num_layers
    ):

        self.token_embedding = (
            np.random.randn(
                vocab_size,
                d_model
            ) * 0.1
        )

        self.position_embedding = (
            np.random.randn(
                max_seq_len,
                d_model
            ) * 0.1
        )

        self.blocks = [

            TransformerBlock(
                d_model,
                num_heads,
                d_ff
            )

            for _ in range(num_layers)
        ]

        self.final_norm = LayerNorm(
            d_model
        )

        self.lm_head = np.random.randn(
            d_model,
            vocab_size
        ) * 0.1

    def forward(self, token_ids):

        seq_len = len(token_ids)

        x = (
            self.token_embedding[token_ids]
            +
            self.position_embedding[:seq_len]
        )

        for block in self.blocks:
            x = block.forward(x)

        x = self.final_norm.forward(x)

        logits = x @ self.lm_head

        return logits


# ---------------------------------
# Example
# ---------------------------------

if __name__ == "__main__":

    np.random.seed(42)

    vocab_size = 100
    max_seq_len = 16

    model = MiniGPT(
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        d_model=32,
        num_heads=4,
        d_ff=64,
        num_layers=2
    )

    tokens = np.array([
        5,
        12,
        30,
        7
    ])

    logits = model.forward(tokens)

    print("Input tokens:")
    print(tokens)

    print("\nLogits shape:")
    print(logits.shape)

    print("\nNext-token probabilities:")
    probs = softmax(logits[-1])
    print(probs[:10])