# main.py
import io
import re
from typing import Optional
from fastapi import FastAPI, File, UploadFile, Form
from pydantic import BaseModel
import pdfplumber
import docx

app = FastAPI(title="Resume Screening — Step 2 (text extraction)")

@app.get("/")
def read_root():
    return {"status": "ok", "msg": "Resume Screening — step 2 running (text extraction enabled)"}

class ExtractResponse(BaseModel):
    filename: str
    size_bytes: int
    extracted_text_snippet: str  # first ~1000 chars

def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Uses pdfplumber to extract text page-by-page.
    Note: pdfplumber is good for 'digital' PDFs (not scanned images).
    """
    text_pages = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for i, page in enumerate(pdf.pages):
            try:
                t = page.extract_text()
            except Exception:
                t = None
            if t:
                # keep page breaks to inspect formatting
                text_pages.append(f"--- PAGE {i+1} ---\n" + t)
    return "\n\n".join(text_pages)

def extract_text_from_docx(file_bytes: bytes) -> str:
    """
    Uses python-docx to read paragraph text.
    """
    doc = docx.Document(io.BytesIO(file_bytes))
    paras = [p.text for p in doc.paragraphs if p.text and p.text.strip()]
    return "\n".join(paras)

def extract_text(resume: UploadFile) -> str:
    """
    Dispatch depending on file extension; fallback to naive decode.
    """
    contents = resume.file.read()
    name = resume.filename.lower()
    if name.endswith(".pdf"):
        return extract_text_from_pdf(contents)
    elif name.endswith(".docx") or name.endswith(".doc"):
        return extract_text_from_docx(contents)
    else:
        # fallback: try to decode as utf-8 (works for .txt or poorly-named files)
        try:
            return contents.decode("utf-8", errors="ignore")
        finally:
            pass

@app.post("/score", response_model=ExtractResponse)
async def score_resume(resume: UploadFile = File(...), job_description: str = Form(...)):
    """
    For this step we just extract text and return a snippet so you can check extraction quality.
    We'll keep the job_description parameter so API remains compatible with next steps.
    """
    contents = await resume.read()  # read bytes for size
    size = len(contents)
    # rewind the file object in the UploadFile (some clients may call read earlier)
    resume.file.seek(0)
    try:
        extracted = extract_text(resume)
    except Exception as e:
        # return minimal info plus a short error in the snippet field
        return ExtractResponse(
            filename=resume.filename,
            size_bytes=size,
            extracted_text_snippet=f"ERROR extracting text: {e}"
        )

    # return first 1000 chars so response isn't huge
    snippet = (extracted[:1000] + "...") if len(extracted) > 1000 else extracted
    # normalize whitespace for nicer display
    snippet = re.sub(r"\s+", " ", snippet).strip()
    return ExtractResponse(
        filename=resume.filename,
        size_bytes=size,
        extracted_text_snippet=snippet
    )
