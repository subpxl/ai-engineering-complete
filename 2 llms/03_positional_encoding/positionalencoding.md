After tokenization and embeddings, the next major concept is positional encoding.

The problem is simple:

The cat chased the dog

and

The dog chased the cat

contain exactly the same words.

Embeddings alone produce the same set of vectors:

cat -> vector
dog -> vector
chased -> vector

A Transformer processes tokens in parallel, so without position information it does not know which word came first.

Positional encoding solves this.

The pipeline becomes:

Text
 ↓
Tokenizer
 ↓
Token IDs
 ↓
Embeddings
 ↓
Positional Encoding
 ↓
Transformer

