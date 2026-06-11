"""
01_chunking.py

Goal:
- Load a text document
- Split it into smaller chunks
- Display chunk statistics

Install:
pip install langchain_text_splitters 
"""



from pathlib import Path
from langchain_text_splitters  import RecursiveCharacterTextSplitter


def load_document(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        return file.read()
    

def create_chunks(text, chunk_size=1000, chunk_overlap=200):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, 
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""]
)
    return text_splitter.split_text(text)


def main():
    file_path = "alice.txt"  # Update with your document path

    text = load_document(file_path)

    chunks=create_chunks(text,chunk_size=500, chunk_overlap=100)

    print(f"Total Chunks Created: {len(chunks)}")

    for i , chunk in enumerate(chunks[:5],start=1):  # Display first 5 chunks
        print(f"\nChunk {i}:\n{chunk}\n")
        print("-"*40)
        print(f"\nlenght:{len(chunk)} characters\n")

if __name__ == "__main__":    
    main()