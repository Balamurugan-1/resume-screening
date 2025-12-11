# main.py
"""
Resume Screening — Scoring edition with cleaning + section-weighted TF-IDF
 - GET /                health
 - POST /score          parse, skills, + TF-IDF (section-weighted) + SBERT + combined score + top TF-IDF terms
 - POST /rewrite_bullets and /extract_structured_resume are available if llm_utils.py is present and GEMINI_API_KEY set
"""
from dotenv import load_dotenv
load_dotenv()

import os, io, re, logging
from typing import Optional, Dict, List, Any, Tuple
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Body
from pydantic import BaseModel, Field
import pdfplumber, docx
import numpy as np

# TF-IDF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# optional SBERT
sbert = None
try:
    from sentence_transformers import SentenceTransformer
    sbert = SentenceTransformer("all-MiniLM-L6-v2")
except Exception:
    sbert = None

# local skill extractor (ensure skill_extractor.py and skills.json exist)
from skill_extractor import SkillExtractor
skill_extractor = SkillExtractor()

# optional llm utils
try:
    from llm_utils import safe_rewrite_bullets, generate_structured, suggest_resume_improvements
    _HAS_LLM_UTILS = True
except Exception:
    _HAS_LLM_UTILS = False

app = FastAPI(title="Resume Screening — TFIDF + SBERT + Cleaning")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("resume_app")

SECTION_HEADERS = [
    "education", "experience", "work experience", "professional experience",
    "skills", "technical skills", "projects", "certifications",
    "summary", "objective", "publications", "awards", "honors"
]

# -------------------------
# Extraction & parsing (same as before)
# -------------------------
def extract_text_from_pdf(file_bytes: bytes) -> str:
    pages = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for i, page in enumerate(pdf.pages):
            try:
                t = page.extract_text()
            except Exception:
                t = None
            if t:
                pages.append(f"--- PAGE {i+1} ---\n" + t)
    return "\n\n".join(pages)

def extract_text_from_docx(file_bytes: bytes) -> str:
    doc = docx.Document(io.BytesIO(file_bytes))
    paras = [p.text for p in doc.paragraphs if p.text and p.text.strip()]
    return "\n".join(paras)

def extract_text_from_upload(resume: UploadFile) -> str:
    contents = resume.file.read()
    name = resume.filename.lower()
    if name.endswith(".pdf"):
        return extract_text_from_pdf(contents)
    elif name.endswith(".docx") or name.endswith(".doc"):
        return extract_text_from_docx(contents)
    else:
        try:
            return contents.decode("utf-8", errors="ignore")
        finally:
            pass

def find_header_positions(text_lower: str):
    positions = []
    for header in SECTION_HEADERS:
        pattern = r"\b" + re.escape(header) + r"\b"
        for m in re.finditer(pattern, text_lower):
            positions.append((m.start(), header))
    positions.sort()
    return positions

def split_into_sections(text: str) -> Dict[str, str]:
    if not text:
        return {"full_text": ""}
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lower = normalized.lower()
    positions = find_header_positions(lower)
    sections = {}
    if not positions:
        sections["full_text"] = normalized.strip()
        return sections
    for idx, (pos, header) in enumerate(positions):
        start = pos
        end = positions[idx + 1][0] if idx + 1 < len(positions) else len(normalized)
        raw_section = normalized[start:end].strip()
        lines = raw_section.splitlines()
        if lines:
            first = lines[0].lower()
            if header in first:
                content = "\n".join(lines[1:]).strip()
            else:
                content = raw_section
        else:
            content = raw_section
        sections[header] = content[:2000].strip()
    sections["full_text"] = normalized.strip()
    return sections

# -------------------------
# Text cleaning helpers (to fix concatenated tokens from pdfplumber)
# -------------------------
# small built-in stoplist to avoid extra dependency on nltk
_BUILTIN_STOPWORDS = {
    "the","and","a","an","of","to","in","for","on","with","by","at","from","as","is","are","this","that",
    "was","were","be","been","has","have","had","will","can","may","or","•", "-", "—", ":", ";", "–"
}

def split_camel_and_join(text: str) -> str:
    """
    Insert spaces between lowercase->Upper transitions and between letters and digits.
    Replace many non-word punctuation by spaces. Collapse whitespace.
    """
    if not text:
        return text
    # add space between camelCase or lowerUpper
    t = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    # split letter-digit and digit-letter
    t = re.sub(r'([a-zA-Z])([0-9])', r'\1 \2', t)
    t = re.sub(r'([0-9])([a-zA-Z])', r'\1 \2', t)
    # replace pipes/bullets/newlines with space
    t = re.sub(r'[\|\•\t\r\n]+', ' ', t)
    # replace any series of non-alphanum, except +, #, ., with space
    t = re.sub(r'[^0-9a-zA-Z\+\#\.\-]+', ' ', t)
    # collapse spaces
    t = re.sub(r'\s+', ' ', t).strip()
    return t

def remove_noise_tokens(tokens: List[str]) -> List[str]:
    out = []
    for tok in tokens:
        t = tok.lower().strip()
        if len(t) <= 1:
            continue
        # remove common year tokens like 2025, 2022, etc.
        if re.fullmatch(r'\d{2,4}', t):
            continue
        # remove pure numeric tokens
        if re.fullmatch(r'\d+', t):
            continue
        if t in _BUILTIN_STOPWORDS:
            continue
        out.append(t)
    return out

def basic_clean_text_for_tfidf(text: str) -> str:
    """
    Full pipeline: camel-split, lowercase, token filter, join.
    Returns cleaned text ready for TF-IDF vectorizer.
    """
    if not text:
        return ""
    s = split_camel_and_join(text)
    s = s.lower()
    toks = s.split()
    toks = remove_noise_tokens(toks)
    return " ".join(toks)

# -------------------------
# Scoring helpers
# -------------------------
def compute_tfidf_score(resume_text: str, job_text: str) -> Tuple[float, List[Tuple[str, float]]]:
    """
    Clean both texts first then compute TF-IDF similarity.
    Returns (similarity, top_terms)
    """
    resume_clean = basic_clean_text_for_tfidf(resume_text)
    job_clean = basic_clean_text_for_tfidf(job_text)
    if not resume_clean or not job_clean:
        return 0.0, []
    vect = TfidfVectorizer(stop_words="english", max_features=5000)
    docs = [resume_clean, job_clean]
    X = vect.fit_transform(docs)
    sim = 0.0
    try:
        sim = float(cosine_similarity(X[0:1], X[1:2]).flatten()[0])
    except Exception:
        sim = 0.0
    feature_array = np.array(vect.get_feature_names_out())
    resume_vector = X[0].toarray().flatten()
    nz_idx = np.where(resume_vector > 0)[0]
    if len(nz_idx) == 0:
        top_terms = []
    else:
        top_idx_sorted = nz_idx[np.argsort(-resume_vector[nz_idx])][:15]
        top_terms = [(feature_array[i], float(resume_vector[i])) for i in top_idx_sorted]
    return sim, top_terms

def section_weighted_scoring(sections: Dict[str, str], job_text: str,
                            weights: Optional[Dict[str, float]] = None) -> Tuple[float, List[Tuple[str,float]]]:
    """
    Score sections independently and return weighted average + aggregated top terms.
    Default weights emphasize skills and experience.
    """
    if weights is None:
        weights = {"skills":0.5, "experience":0.35, "education":0.05, "full_text":0.1}
    scores = []
    top_terms_agg = []
    for sec, w in weights.items():
        text = sections.get(sec, "") or ""
        if not text:
            continue
        sc, top = compute_tfidf_score(text, job_text)
        scores.append((sc, w))
        if top:
            top_terms_agg.extend(top)
    if not scores:
        return 0.0, []
    total_w = sum(w for _, w in scores)
    weighted = sum(sc * w for sc, w in scores) / total_w if total_w>0 else 0.0
    # aggregate top terms: keep max value per term
    term_map = {}
    for term, val in top_terms_agg:
        term_map[term] = max(term_map.get(term, 0.0), val)
    top_terms = sorted(term_map.items(), key=lambda x: -x[1])[:15]
    return weighted, top_terms

def compute_sbert_score(resume_text: str, job_text: str) -> Optional[float]:
    if sbert is None:
        return None
    # apply light cleaning that preserves semantics (split camel helps a lot)
    resume_for_sbert = split_camel_and_join(resume_text)
    job_for_sbert = split_camel_and_join(job_text)
    emb = sbert.encode([resume_for_sbert, job_for_sbert], convert_to_numpy=True)
    sim = cosine_similarity(emb[0:1], emb[1:2]).flatten()[0]
    return float(sim)

def combine_scores(tfidf_score: float, sbert_score: Optional[float], w_tfidf:float = 0.4, w_sbert:float = 0.6) -> float:
    if sbert_score is None:
        return float(tfidf_score)
    combined = w_tfidf * tfidf_score + w_sbert * sbert_score
    return float(max(0.0, min(1.0, combined)))

# -------------------------
# Response model
# -------------------------
class ScoreResponse(BaseModel):
    filename: str
    size_bytes: int
    parsed_sections: Dict[str, str]
    extracted_skills: Dict[str, int]
    tfidf_score: float
    sbert_score: Optional[float]
    combined_score: float
    top_tfidf_terms: List[List[Any]]
    note: Optional[str] = None


async def _score_resume_internal(resume: UploadFile, job_description: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Shared scoring pipeline used by /score and the full pipeline endpoint.
    Returns (response_payload, context_for_llm).
    """
    contents = await resume.read()
    size = len(contents)
    resume.file.seek(0)
    try:
        extracted = extract_text_from_upload(resume)
    except Exception as e:
        logger.exception("Extraction failed")
        raise HTTPException(status_code=500, detail=f"extraction error: {e}")

    sections = split_into_sections(extracted)
    skills_text = sections.get("skills", "") + "\n" + sections.get("full_text", "")
    extracted_skills = skill_extractor.extract(skills_text)

    tfidf_score, top_terms = section_weighted_scoring(sections, job_description)
    if tfidf_score == 0.0:
        tfidf_score, top_terms = compute_tfidf_score(sections.get("full_text", ""), job_description)

    try:
        sbert_score = compute_sbert_score(sections.get("full_text", ""), job_description)
    except Exception:
        sbert_score = None

    combined = combine_scores(tfidf_score, sbert_score)

    top_terms_serializable = [[t, round(val, 6)] for t, val in top_terms]
    short_sections = {k: re.sub(r"\s+", " ", v).strip()[:1200] + ("..." if len(v) > 1200 else "") for k, v in sections.items()}

    note = None
    if sbert is None:
        note = "SBERT not installed; only TF-IDF used."

    response_payload = dict(
        filename=resume.filename,
        size_bytes=size,
        parsed_sections=short_sections,
        extracted_skills=extracted_skills,
        tfidf_score=round(tfidf_score, 6),
        sbert_score=(round(sbert_score, 6) if sbert_score is not None else None),
        combined_score=round(combined, 6),
        top_tfidf_terms=top_terms_serializable,
        note=note,
    )

    llm_context = dict(
        full_text=sections.get("full_text", ""),
        extracted_skills=extracted_skills,
        tfidf_score=tfidf_score,
        sbert_score=sbert_score,
        combined_score=combined,
        top_terms=top_terms,
    )
    return response_payload, llm_context

# -------------------------
# Routes
# -------------------------
@app.get("/")
def read_root():
    model_note = "SBERT loaded" if sbert is not None else "SBERT not loaded"
    return {"status": "ok", "note": model_note}

@app.post("/score", response_model=ScoreResponse)
async def score_resume(resume: UploadFile = File(...), job_description: str = Form(...)):
    payload, _ = await _score_resume_internal(resume, job_description)
    return ScoreResponse(**payload)

# Optional LLM endpoints if llm_utils exists
if _HAS_LLM_UTILS:
    class RewriteRequest(BaseModel):
        bullets: List[str]
        role_context: Optional[str] = None

    class RewriteResponseItem(BaseModel):
        original: str
        rewrite: str
        explanation: Optional[str] = None

    class RewriteResponse(BaseModel):
        rewrites: List[RewriteResponseItem]

    class LLMFeedback(BaseModel):
        summary: Optional[str] = None
        strengths: List[str] = Field(default_factory=list)
        gaps: List[str] = Field(default_factory=list)
        recommendations: List[str] = Field(default_factory=list)
        resume_grade: Optional[str] = None
        error: Optional[str] = None
        raw: Optional[Any] = None

    class FullPipelineResponse(ScoreResponse):
        llm_feedback: Optional[LLMFeedback] = None

    @app.post("/rewrite_bullets", response_model=RewriteResponse)
    def rewrite_bullets(req: RewriteRequest):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise HTTPException(status_code=503, detail="GEMINI_API_KEY not configured.")
        try:
            out = safe_rewrite_bullets(req.bullets, role_context=req.role_context)
        except Exception as e:
            logger.exception("LLM rewrite failed")
            raise HTTPException(status_code=500, detail=f"LLM error: {e}")
        items = []
        for obj in out:
            items.append(RewriteResponseItem(
                original=obj.get("original",""),
                rewrite=obj.get("rewrite",""),
                explanation=obj.get("explanation","")
            ))
        return RewriteResponse(rewrites=items)

    @app.post("/extract_structured_resume")
    def extract_structured(req: Dict[str, str] = Body(...)):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise HTTPException(status_code=503, detail="GEMINI_API_KEY not configured.")
        prompt = "Extract structured resume information (experiences, skills, education). Return JSON."
        try:
            structured = generate_structured(prompt=prompt + "\n\n" + req.get("full_text", "")[:30000])
        except Exception as e:
            logger.exception("LLM structured extraction failed")
            raise HTTPException(status_code=500, detail=f"LLM error: {e}")
        return {"structured": structured}

    @app.post("/full_pipeline", response_model=FullPipelineResponse)
    async def full_pipeline(
        resume: UploadFile = File(...),
        job_description: str = Form(...),
        llm_model: str = Form("gemini-1.5-flash"),
    ):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise HTTPException(status_code=503, detail="GEMINI_API_KEY not configured.")

        payload, llm_ctx = await _score_resume_internal(resume, job_description)

        try:
            feedback = suggest_resume_improvements(
                resume_text=llm_ctx.get("full_text", ""),
                job_description=job_description,
                extracted_skills=llm_ctx.get("extracted_skills", {}),
                tfidf_score=llm_ctx.get("tfidf_score", 0.0),
                sbert_score=llm_ctx.get("sbert_score"),
                combined_score=llm_ctx.get("combined_score", 0.0),
                top_terms=llm_ctx.get("top_terms", []),
                model=llm_model,
            )
        except Exception as e:
            logger.exception("LLM improvement generation failed")
            feedback = {"summary": "LLM error generating feedback.", "error": str(e)}

        return FullPipelineResponse(**payload, llm_feedback=LLMFeedback(**feedback))
