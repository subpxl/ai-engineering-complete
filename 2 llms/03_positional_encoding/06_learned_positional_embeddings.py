import numpy as np
from wandb import Table

MAX_SEQUENCE=20
EMBED_DIM=6

position_table=np.random.rand(MAX_SEQUENCE, EMBED_DIM)

position=5

vector=position_table[position]
print("position")
print(position)
print()

print("vector")
print(vector)

# Position ID
#         ↓
# Lookup Table
#         ↓
# Position Vector