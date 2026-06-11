# 03_layer_norm.py

import numpy as np


class LayerNorm:

    def __init__(self, d_model, eps=1e-5):

        # Learnable parameters
        self.gamma = np.ones(d_model)
        self.beta = np.zeros(d_model)

        self.eps = eps

    def forward(self, x):
        """
        x shape:
        (seq_len, d_model)
        """

        mean = np.mean(
            x,
            axis=-1,
            keepdims=True
        )

        variance = np.var(
            x,
            axis=-1,
            keepdims=True
        )

        x_norm = (
            x - mean
        ) / np.sqrt(
            variance + self.eps
        )

        output = (
            self.gamma * x_norm
            + self.beta
        )

        return output


# -------------------------
# Example
# -------------------------

if __name__ == "__main__":

    np.random.seed(42)

    seq_len = 4
    d_model = 8

    x = np.random.randn(
        seq_len,
        d_model
    )

    layer_norm = LayerNorm(
        d_model=d_model
    )

    output = layer_norm.forward(x)

    print("Input:")
    print(x)

    print("\nOutput:")
    print(output)

    print("\nMean per token:")
    print(np.mean(output, axis=-1))

    print("\nVariance per token:")
    print(np.var(output, axis=-1))