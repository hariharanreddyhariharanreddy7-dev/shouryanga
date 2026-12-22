
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from chatbot import answer_question

app = FastAPI(
    title="Academic Rules Assistant",
    description="RAG-based KLH Academic Rules Chatbot",
    version="1.0"
)

class QuestionRequest(BaseModel):
    question: str

@app.get("/", response_class=HTMLResponse)
def home():
    with open("templates/index.html", "r", encoding="utf-8") as file:
        return file.read()

@app.post("/ask")
def ask(request: QuestionRequest):
    answer = answer_question(request.question)
    return {"answer": answer}

@app.get("/health")
def health():
    return {"status": "Academic Rules Assistant is running"}
