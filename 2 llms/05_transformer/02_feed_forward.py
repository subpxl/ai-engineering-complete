import  numpy as np

class FeedForward:
    def __init__(self,d_model,d_ff):
        # frst layer
        self.W1=np.random.rand(d_model,d_ff)*0.1
        self.b1=np.zeros((1,d_ff))

        # second layer
        self.W2=np.random.rand(d_ff,d_model)*0.1
        self.b2=np.zeros((1,d_model))

    def forward(self,x):

        hidden = x@self.W1+self.b1
        hidden=self.relu(hidden)

        output =hidden@self.W2+self.b2
        return output
    

# example
if __name__=="__main__":
    np.random.seed(0)
    seq_len=4
    d_model=8
    d_ff=32
    
    x=np.random.randn(seq_len,d_model)

    ffn =FeedForward(d_model,d_ff)
    output = ffn.forward(x)

    print("Input shape:", x.shape)
    print("output shape:", output.shape)

    print("Input:\n", output)
    