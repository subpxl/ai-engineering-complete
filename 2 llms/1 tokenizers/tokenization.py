# tokenization_explained.py

"""
TOKENIZATION DEMO

Goal:
Convert text -> tokens -> token IDs -> text

This is the first step of every LLM.
"""

# --------------------------------------------------
# STEP 1: INPUT TEXT
# --------------------------------------------------

text = "The cat sat on the mat."

print("\nSTEP 1: ORIGINAL TEXT")
print(text)

# --------------------------------------------------
# STEP 2: TOKENIZATION
# --------------------------------------------------

# Very simple tokenizer:
# Lowercase
# Remove period
# Split by spaces

clean_text = text.lower().replace(".", "")

tokens = clean_text.split()

print("\nSTEP 2: TOKENS")
print(tokens)

"""
Result:

['the', 'cat', 'sat', 'on', 'the', 'mat']

Each piece is called a TOKEN.
"""

# --------------------------------------------------
# STEP 3: BUILD VOCABULARY
# --------------------------------------------------

unique_tokens = sorted(set(tokens))

print("\nSTEP 3: UNIQUE TOKENS (VOCABULARY)")
print(unique_tokens)

"""
Vocabulary:

['cat', 'mat', 'on', 'sat', 'the']

LLMs store a vocabulary of tokens.
Each token gets a unique ID.
"""

# --------------------------------------------------
# STEP 4: TOKEN -> ID
# --------------------------------------------------

token_to_id = {}

for index, token in enumerate(unique_tokens):
    token_to_id[token] = index

print("\nSTEP 4: TOKEN TO ID")
print(token_to_id)

"""
Example:

cat -> 0
mat -> 1
on  -> 2
sat -> 3
the -> 4
"""

# --------------------------------------------------
# STEP 5: ID -> TOKEN
# --------------------------------------------------

id_to_token = {}

for token, idx in token_to_id.items():
    id_to_token[idx] = token

print("\nSTEP 5: ID TO TOKEN")
print(id_to_token)

# --------------------------------------------------
# STEP 6: ENCODE
# --------------------------------------------------

token_ids = []

for token in tokens:
    token_ids.append(token_to_id[token])

print("\nSTEP 6: ENCODE TEXT")
print("Tokens :", tokens)
print("IDs    :", token_ids)

"""
['the', 'cat', 'sat', 'on', 'the', 'mat']

becomes

[4, 0, 3, 2, 4, 1]
"""

# --------------------------------------------------
# STEP 7: DECODE
# --------------------------------------------------

decoded_tokens = []

for idx in token_ids:
    decoded_tokens.append(id_to_token[idx])

decoded_text = " ".join(decoded_tokens)

print("\nSTEP 7: DECODE IDS")
print(decoded_tokens)

print("\nRECONSTRUCTED TEXT")
print(decoded_text)

# --------------------------------------------------
# STEP 8: WHY TOKENIZATION?
# --------------------------------------------------

print("\nWHY TOKENIZATION?")
print("""
Humans read:

The cat sat on the mat.

Tokenizer converts it to:

['the', 'cat', 'sat', 'on', 'the', 'mat']

Then to IDs:

[4, 0, 3, 2, 4, 1]

LLMs never read text directly.
They operate on token IDs.
""")