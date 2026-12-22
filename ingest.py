import os
import re
import json
import math
from collections import Counter
import numpy as np

PDF_FILE = "KLH_Document.pdf"
DATA_DIR = "data"

def tokenize(text):
    return re.findall(r"[a-zA-Z0-9]+", text.lower())

def is_header_or_footer(line):
    if re.match(r"^Y25:\s*B\.Tech", line, re.I):
        return True
    if line.isdigit():
        return True
    if "Koneru Lakshmaiah" in line:
        return True
    return False

def is_potential_heading(line):
    if is_header_or_footer(line):
        return False
    lower = line.lower().strip()
    ignored = {
        "peos", "peo", "peo description", "po & pso", "po/pso",
        "po/pso description", "s.no", "key guidelines:", "•", "-"
    }
    if lower in ignored:
        return False
    if line.startswith("•") or line.startswith("(") or line.startswith("-"):
        return False
    if line.endswith(".") or line.endswith(";") or line.endswith(","):
        return False
    if 3 < len(line) < 70 and not line.isdigit():
        return True
    return False

def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    if not os.path.exists(PDF_FILE):
        raise FileNotFoundError(f"{PDF_FILE} not found")

    import pymupdf
    doc = pymupdf.open(PDF_FILE)
    chunks = []
    current_section = "General Regulations"

    for page_number, page in enumerate(doc, start=1):
        blocks = page.get_text("blocks")
        page_heading = None
        for b in blocks:
            text = b[4].strip()
            lines = [l.strip() for l in text.split("\n") if l.strip()]
            for line in lines:
                if is_potential_heading(line):
                    page_heading = line
                    break
            if page_heading:
                break

        if page_heading:
            current_section = page_heading

        paragraphs = [
            p.strip() for p in page.get_text("text").split("\n")
            if p.strip()
        ]

        current = ""
        chunk_section = current_section

        for paragraph in paragraphs:
            if is_header_or_footer(paragraph):
                continue
            if is_potential_heading(paragraph):
                chunk_section = paragraph

            if len(current) + len(paragraph) > 1000 and current:
                chunks.append({
                    "text": current.strip(),
                    "page": page_number,
                    "section": chunk_section
                })
                # Approximately 150 characters overlap
                overlap = current[-150:] if len(current) >= 150 else current
                current = overlap + " " + paragraph + "\n"
            else:
                current += paragraph + "\n"

        if current.strip():
            chunks.append({
                "text": current.strip(),
                "page": page_number,
                "section": chunk_section
            })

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
    dense_matrix = []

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

    # Also build a dense matrix for embeddings.npy compatibility
    for vec in vectors:
        dense_vec = [vec.get(w, 0.0) for w in vocabulary]
        dense_matrix.append(dense_vec)

    dense_array = np.array(dense_matrix, dtype=np.float32)

    # Save all formats for full backwards/cross compatibility
    with open(os.path.join(DATA_DIR, "tfidf_data.json"), "w", encoding="utf-8") as file:
        json.dump({
            "chunks": chunks,
            "idf": idf,
            "vectors": vectors,
            "vocabulary": vocabulary
        }, file, ensure_ascii=False, indent=2)

    with open(os.path.join(DATA_DIR, "chunks.json"), "w", encoding="utf-8") as file:
        json.dump(chunks, file, ensure_ascii=False, indent=2)

    np.save(os.path.join(DATA_DIR, "embeddings.npy"), dense_array)

    print("PDF processing completed successfully!")
    print("Total pages:", len(doc))
    print("Total chunks:", len(chunks))
    print(f"Saved {os.path.join(DATA_DIR, 'tfidf_data.json')}, chunks.json, and embeddings.npy")

if __name__ == "__main__":
    main()
