# KLH Academic Rules Assistant (RAG)

## 1. Files to add
Copy the supplied `Problem 1 KLH_Document.pdf` into this folder and rename it exactly:
`KLH_Document.pdf`

## 2. Open in VS Code
Open this folder in VS Code. Open Terminal > New Terminal.

## 3. Create and activate virtual environment (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
If activation is blocked, use your existing Python virtual environment.

## 4. Install packages
```powershell
python -m pip install -r requirements.txt
```

## 5. Add your API key
Copy `.env.example` and rename the copy to `.env`.
Open `.env` and replace `put_your_api_key_here` with your own OpenAI API key.
Do not share or upload `.env` to GitHub.

## 6. Build the searchable index
```powershell
python ingest.py
```
This extracts text page by page, creates overlapping chunks, embeds them, and saves the index under `data/`.

## 7. Start the website
```powershell
python -m uvicorn main:app --reload
```
Open `http://127.0.0.1:8000` in your browser.

## 8. Test
Ask questions about attendance, grading, semester promotion, credits, examinations, and branch change.
Try an unrelated question too; the assistant should say that the information is unavailable if the retrieved document passages do not support an answer.

## Important
- The app does not contain pre-written answers. It retrieves relevant PDF passages for each question.
- Page numbers are PDF page numbers (1-based).
- The initial version extracts selectable PDF text. If tables are image-only/scanned, OCR/table extraction may be needed.
- The section field is a placeholder in this starter version. For final submission, improve `ingest.py` to detect actual headings from the PDF, and verify table extraction and all 10 hackathon test queries.
