# RAG Design Note — KLH Academic Rules Assistant

**Knowledge source:** The supplied `KLH_Document.pdf` only.

**Chunking:** The ingestion program reads each PDF page and extracts its text. It normalizes whitespace and splits the page into chunks of approximately 1,000 characters with 150 characters of overlap. Each chunk stores its PDF page number so retrieved evidence can be traced back to the source. Keeping chunks page-based reduces loss of page citation information.

**Embedding and index:** Each chunk is converted into a vector using the OpenAI `text-embedding-3-small` embedding model. The vectors and their associated text/page metadata are saved locally in the `data` directory. At question time, the question is embedded using the same model and cosine similarity ranks the stored vectors. The five highest-scoring relevant chunks are supplied to the language model.

**Prompt design:** The system instruction tells the model to use only retrieved excerpts, not use outside knowledge, avoid guessing, and explicitly say when the excerpts do not contain enough information. It also instructs the model to cite page numbers and section names only when supported by the retrieved text.

**User interface:** A FastAPI web application accepts plain-English questions and displays the generated answer plus the retrieved source pages.

**Limitations and validation:** This starter extracts selectable text. Tables or scanned pages may need additional extraction/OCR work. Before final demonstration, test all ten queries from the hackathon handout, verify each answer against the original PDF, and improve heading detection so source labels show the actual section names.
