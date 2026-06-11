# Tokens
#   ↓
# Embeddings
#   ↓
# Positional Encoding
#   ↓
# Transformer Block
#   ↓
# Transformer Block
#   ↓
# Transformer Block
#   ↓
# ...
#   ↓
# Next Token Prediction


import numpy as np

def softmax(x):
    exp = np.exp(x-np.max(x, axis=-1, keepdims=True))
    return exp / np.sum(exp, axis=-1, keepdims=True)

class LayerNorm:
    def __init__(self,d_model,eps=1e-5):
        self.gamma = np.ones((d_model,))
        self.beta = np.zeros((d_model,))
        self.eps = eps  

    def forward(self,x):
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        normalized = (x - mean) / np.sqrt(var + self.eps)
        return self.gamma * normalized + self.beta
    
class MultiHeadAttention:
    def __init__(self,d_model,num_heads):
        assert d_model % num_heads==0

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model //num_heads

        self.Wq = np.random.randn(d_model,d_model)*0.1
        self.Wk = np.random.randn(d_model,d_model)*0.1
        self.Wv = np.random.randn(d_model,d_model)*0.1

        self.Wo = np.random.randn(d_model,d_model)*0.1

    def split_heads(self,x):
        seq_len = x.shape[0]

        x = x.reshape(seq_len,self.num_heads,self.d_k)

        return x.transpose(1,0,2)
    
    def combine_heads(self,x):
        x = x.transpose(1,0,2)

        seq_len = x.shape[0]

        return x.reshape(seq_len,self.d_model)
    
    def attention(self,Q,K,V):

        scores = Q@K.T
        scores = scores/np.sqrt(self.d_k)

        weghts = softmax(scores)
        return weghts@V
    
    def forward(self,x):
        Q=x@self.Wq
        K=x@self.Wk
        V=x@self.Wv


        Q=self.split_heads(Q)
        K=self.split_heads(K)
        V=self.split_heads(V)

        outputs = []

        for h in range(self.num_heads):
            out = self.attention(Q[h],K[h],V[h])
            outputs.append(out)

        outputs = np.stack(outputs)

        concat = self.combine_heads(outputs)
        return concat @self.Wo

class TransformerBlock:
    def __init__(self,d_model,num_heads):
        self.mha = MultiHeadAttention(d_model,num_heads)
        self.norm=LayerNorm(d_model)
    
    def forward(self,x):
        attention_output = self.mha.forward(x)
        
        # residual connection
        x =x+attention_output

        # layer normalization
        x = self.norm.forward(x)
        return x
    
# Example usage

if __name__ == "__main__":
    np.random.seed(42)

    seq_len = 4 
    d_model = 8
    num_heads = 2

    x = np.random.randn(seq_len, d_model)

    block=TransformerBlock(d_model,num_heads)

    output=block.forward(x)
    print("Input shape:", x.shape)
    print("Output shape:", output.shape)
    print("Output:", output)


    