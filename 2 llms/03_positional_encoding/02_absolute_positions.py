"""
Assign position numbers.
"""

from turtle import pos


tokens = [
    "the",
    "cat",
    "sat",
    "here"
]

positions = list(
    range(len(tokens))
)

for token, position in zip(tokens, positions):
        print(f"{token:5} -> position {position}")
