"""
Byte-Level Tokenizer

Text
 ↓
UTF-8 Bytes
 ↓
Token IDs

GPT tokenizers begin here.
"""

class ByteTokenizer:

    def encode(self, text):

        return list(
            text.encode("utf-8")
        )

    def decode(self, byte_ids):

        return bytes(
            byte_ids
        ).decode("utf-8")


tokenizer = ByteTokenizer()

text = "Hello!"

byte_ids = tokenizer.encode(text)

print("Text:")
print(text)

print("\nBytes:")
print(byte_ids)

recovered = tokenizer.decode(
    byte_ids
)

print("\nRecovered:")
print(recovered)