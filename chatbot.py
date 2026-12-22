import json, os
from pathlib import Path
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

def answer_question(question: str):
    chunks_file = DATA_DIR / "chunks.json"
    vectors_file = DATA_DIR / "embeddings.npy"
    if not chunks_file.exists() or not vectors_file.exists():
        return {
            "answer": "The knowledge index is not ready. Run `python ingest.py` first.",
            "sources": []
        }
    if not os.getenv("OPENAI_API_KEY"):
        return {"answer": "OPENAI_API_KEY is missing. Add it to .env and restart the app.", "sources": []}

    chunks = json.loads(chunks_file.read_text(encoding="utf-8"))
    vectors = np.load(vectors_file)
    client = OpenAI()

    query_result = client.embeddings.create(
        model="text-embedding-3-small", input=question
    )
    query_vector = np.asarray(query_result.data[0].embedding, dtype=np.float32)

    # Cosine similarity search
    denom = (np.linalg.norm(vectors, axis=1) * np.linalg.norm(query_vector)) + 1e-10
    scores = (vectors @ query_vector) / denom
    best_ids = np.argsort(scores)[::-1][:5]
    best = [chunks[int(i)] for i in best_ids if scores[int(i)] > 0.20]

    if not best:
        return {
            "answer": "This information is not available in the provided KLH regulations document.",
            "sources": []
        }

    context_parts = []
    for item in best:
        context_parts.append(
            f"[PDF page {item['page']}] {item['text']}"
        )
    context = "\n\n".join(context_parts)

    response = client.chat.completions.create(
        model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are the KLH Academic Rules Assistant. Answer only using the "
                    "provided document excerpts. Do not use outside knowledge or guess. "
                    "If the excerpts do not contain enough information, say: "
                    "'This information is not available in the provided KLH regulations document.' "
                    "Be clear and concise. Cite the PDF page number(s) and section name "
                    "when the excerpt makes the section identifiable. Never invent a page "
                    "number or section name."
                )
            },
            {
                "role": "user",
                "content": f"Question: {question}\n\nRetrieved document excerpts:\n{context}"
            }
        ]
    )
    answer = response.choices[0].message.content or "No answer was generated."
    sources = []
    seen = set()
    for item in best:
        key = (item["page"], item["section"])
        if key not in seen:
            seen.add(key)
            sources.append({"page": item["page"], "section": item["section"]})
    return {"answer": answer, "sources": sources}
