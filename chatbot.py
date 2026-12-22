import json
import os
import re
import math
from pathlib import Path
from collections import Counter
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

# Optional LLM SDK imports
try:
    from google import genai
except ImportError:
    genai = None

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

def tokenize(text: str):
    return re.findall(r"[a-zA-Z0-9]+", text.lower())

def load_index():
    tfidf_file = DATA_DIR / "tfidf_data.json"
    chunks_file = DATA_DIR / "chunks.json"

    if tfidf_file.exists():
        data = json.loads(tfidf_file.read_text(encoding="utf-8"))
        return data.get("chunks", []), data.get("idf", {}), data.get("vectors", [])

    if chunks_file.exists():
        chunks = json.loads(chunks_file.read_text(encoding="utf-8"))
        # Rebuild IDF and vectors on the fly if needed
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
        return chunks, idf, vectors

    return None, None, None

def search_index(question: str, chunks, idf, vectors, top_k: int = 5):
    query_words = tokenize(question)
    if not query_words:
        return []

    # Stopwords to avoid empty matching on common question phrasing
    stopwords = {
        "what", "is", "the", "are", "of", "in", "for", "to", "and", "a",
        "an", "how", "can", "i", "does", "do", "at", "by", "on", "with"
    }
    meaningful_words = [w for w in query_words if w not in stopwords]
    words_to_use = meaningful_words if meaningful_words else query_words

    counts = Counter(words_to_use)
    q_vec = {
        word: (count / len(words_to_use)) * idf.get(word, 0)
        for word, count in counts.items()
    }
    norm = math.sqrt(sum(v ** 2 for v in q_vec.values()))
    if norm == 0:
        return []
    q_vec = {w: v / norm for w, v in q_vec.items()}

    scores = []
    for idx, doc_vec in enumerate(vectors):
        score = sum(q_vec[w] * doc_vec.get(w, 0) for w in q_vec if w in doc_vec)
        scores.append((score, idx))

    scores.sort(key=lambda x: x[0], reverse=True)
    best = [chunks[idx] for score, idx in scores[:top_k] if score > 0.05]
    return best

def answer_question(question: str):
    chunks, idf, vectors = load_index()
    if chunks is None or not chunks:
        return {
            "answer": "The knowledge index is not ready. Run `python ingest.py` first.",
            "sources": []
        }

    best = search_index(question, chunks, idf, vectors, top_k=5)
    if not best:
        return {
            "answer": "This information is not available in the provided KLH regulations document.",
            "sources": []
        }

    sources = []
    seen = set()
    for item in best:
        page = item.get("page", 1)
        section = item.get("section") or f"PDF Page {page}"
        key = (page, section)
        if key not in seen:
            seen.add(key)
            sources.append({"page": page, "section": section})

    context_parts = []
    for item in best:
        sec = item.get("section", "Regulations")
        context_parts.append(
            f"[PDF page {item['page']} | Section: {sec}]\n{item['text']}"
        )
    context = "\n\n".join(context_parts)

    system_prompt = (
        "You are the KLH Academic Rules Assistant. Answer only using the "
        "provided document excerpts. Do not use outside knowledge or guess. "
        "If the excerpts do not contain enough information, say: "
        "'This information is not available in the provided KLH regulations document.' "
        "Be clear and concise. Cite the PDF page number(s) and section name "
        "when the excerpt makes the section identifiable. Never invent a page "
        "number or section name."
    )
    user_prompt = f"Question: {question}\n\nRetrieved document excerpts:\n{context}"

    # Try Google GenAI (default when google-genai is installed and GEMINI_API_KEY is present)
    if genai is not None and (os.getenv("GEMINI_API_KEY") or os.getenv("NETLIFY_AI_GATEWAY_KEY")):
        try:
            client = genai.Client()
            model_name = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
            response = client.models.generate_content(
                model=model_name,
                contents=[system_prompt, user_prompt]
            )
            answer_text = response.text or "No answer was generated."
            return {"answer": answer_text, "sources": sources}
        except Exception as e:
            # Fall through if Google GenAI fails
            pass

    # Try OpenAI if available
    if OpenAI is not None and os.getenv("OPENAI_API_KEY"):
        try:
            client = OpenAI()
            model_name = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
            response = client.chat.completions.create(
                model=model_name,
                temperature=0,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ]
            )
            answer_text = response.choices[0].message.content or "No answer was generated."
            return {"answer": answer_text, "sources": sources}
        except Exception:
            pass

    # Fallback if no LLM key configured
    return {
        "answer": (
            "API key is not configured for answering. Please set GEMINI_API_KEY or "
            "OPENAI_API_KEY in your environment or .env file."
        ),
        "sources": sources
    }
