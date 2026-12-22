
import os
import re
import json
import math
from collections import Counter

PDF_FILE = "KLH_Document.pdf"
DATA_DIR = "data"

def tokenize(text):
    return re.findall(r"[a-zA-Z0-9]+", text.lower())

def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    if not os.path.exists(PDF_FILE):
        raise FileNotFoundError("KLH_Document.pdf not found")

    import pymupdf
    doc = pymupdf.open(PDF_FILE)
    chunks = []

    for page_number, page in enumerate(doc, start=1):
        paragraphs = [
            p.strip() for p in page.get_text("text").split("\n")
            if p.strip()
        ]

        current = ""

        for paragraph in paragraphs:
            if len(current) + len(paragraph) > 1000 and current:
                chunks.append({"text": current, "page": page_number})
                current = ""

            current += paragraph + "\n"

        if current.strip():
            chunks.append({"text": current, "page": page_number})

    if not chunks:
        raise ValueError("No readable text found in PDF")

    documents = [tokenize(c["text"]) for c in chunks]
    vocabulary = sorted(set(word for doc_words in documents for word in doc_words))

    document_count = len(documents)
    idf = {
        word: math.log((1 + document_count) /
                       (1 + sum(word in set(words) for words in documents))) + 1
        for word in vocabulary
    }

    vectors = []

    for words in documents:
        counts = Counter(words)
        vector = {
            word: (count / len(words)) * idf[word]
            for word, count in counts.items()
        }
        norm = math.sqrt(sum(value ** 2 for value in vector.values()))

        if norm:
            vector = {word: value / norm for word, value in vector.items()}

        vectors.append(vector)

    with open(os.path.join(DATA_DIR, "tfidf_data.json"), "w",
              encoding="utf-8") as file:
        json.dump({
            "chunks": chunks,
            "idf": idf,
            "vectors": vectors
        }, file, ensure_ascii=False)

    print("PDF processing completed successfully!")
    print("Total pages:", len(doc))
    print("Total chunks:", len(chunks))

if __name__ == "__main__":
    main()
