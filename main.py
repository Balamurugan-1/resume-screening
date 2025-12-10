# main.py
"""
Merged main.py for Resume Screening
- TF-IDF (section-weighted) + SBERT scoring
- Robust LLM integration (via llm_utils.py)
- Endpoints: GET /, POST /score, POST /rewrite_bullets, POST /extract_structured_resume, POST /full_pipeline
"""
from dotenv import load_dotenv
load_dotenv()

import os
import io
import re
import logging
from typing import Optional, Dict, List, Any, Tuple
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Body
from pydantic import BaseModel
import pdfplumber
import docx
import numpy as np

# TF-IDF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# SBERT (optional)
sbert = None
try:
    from sentence_transformers import SentenceTransformer
    sbert = SentenceTransformer("all-MiniLM-L6-v2")
except Exception:
    sbert = None

# local modules
from skill_extractor import SkillExtractor
skill_extractor = SkillExtractor()

# llm_utils (robust helper) - may raise if not installed
try:
    from llm_utils import generate_structured, safe_rewrite_bullets
    _HAS_LLM_UTILS = True
except Exception:
    generate_structured = None
    safe_rewrite_bullets = None
    _HAS_LLM_UTILS = False

app = FastAPI(title="Resume Screening — merged")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("main")

SECTION_HEADERS = [
    "education", "experience", "work experience", "professional experience",
    "skills", "technical skills", "projects", "certifications",
    "summary", "objective", "publications", "awards", "honors"
]

# -------------------------
# Extraction & parsing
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
# Cleaning helpers (same as earlier)
# -------------------------
_BUILTIN_STOPWORDS = {
    "the","and","a","an","of","to","in","for","on","with","by","at","from","as","is","are","this","that",
    "was","were","be","been","has","have","had","will","can","may","or","•", "-", "—", ":", ";", "–"
}

def split_camel_and_join(text: str) -> str:
    if not text:
        return text
    t = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    t = re.sub(r'([a-zA-Z])([0-9])', r'\1 \2', t)
    t = re.sub(r'([0-9])([a-zA-Z])', r'\1 \2', t)
    t = re.sub(r'[\|\•\t\r\n]+', ' ', t)
    t = re.sub(r'[^0-9a-zA-Z\+\#\.\-]+', ' ', t)
    t = re.sub(r'\s+', ' ', t).strip()
    return t

def remove_noise_tokens(tokens: List[str]) -> List[str]:
    out = []
    for tok in tokens:
        t = tok.lower().strip()
        if len(t) <= 1:
            continue
        if re.fullmatch(r'\d{2,4}', t):
            continue
        if re.fullmatch(r'\d+', t):
            continue
        if t in _BUILTIN_STOPWORDS:
            continue
        out.append(t)
    return out

def basic_clean_text_for_tfidf(text: str) -> str:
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
    term_map = {}
    for term, val in top_terms_agg:
        term_map[term] = max(term_map.get(term, 0.0), val)
    top_terms = sorted(term_map.items(), key=lambda x: -x[1])[:15]
    return weighted, top_terms

def compute_sbert_score(resume_text: str, job_text: str) -> Optional[float]:
    if sbert is None:
        return None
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
# Response models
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

class RewriteRequest(BaseModel):
    bullets: List[str]
    role_context: Optional[str] = None

class RewriteResponseItem(BaseModel):
    original: str
    rewrite: str
    explanation: Optional[str] = None

class RewriteResponse(BaseModel):
    rewrites: List[RewriteResponseItem]

class FullPipelineResponse(BaseModel):
    filename: str
    size_bytes: int
    parsed_sections: Dict[str, str]
    extracted_skills: Dict[str, int]
    tfidf_score: float
    sbert_score: Optional[float]
    combined_score: float
    top_tfidf_terms: List[List[Any]]
    structured_resume: Optional[Dict[str, Any]] = None
    rewritten_bullets: Optional[List[Dict[str, str]]] = None
    note: Optional[str] = None

# -------------------------
# Routes
# -------------------------
@app.get("/")
def read_root():
    model_note = "SBERT loaded" if sbert is not None else "SBERT not loaded"
    return {"status": "ok", "note": model_note}

@app.post("/score", response_model=ScoreResponse)
async def score_resume(resume: UploadFile = File(...), job_description: str = Form(...)):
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
    top_terms_serializable = [[t, round(val,6)] for t, val in top_terms]
    short_sections = {k: re.sub(r"\s+", " ", v).strip()[:1200] + ("..." if len(v)>1200 else "") for k,v in sections.items()}

    note = None
    if sbert is None:
        note = "SBERT not installed; only TF-IDF used."

    return ScoreResponse(
        filename=resume.filename,
        size_bytes=size,
        parsed_sections=short_sections,
        extracted_skills=extracted_skills,
        tfidf_score=round(tfidf_score,6),
        sbert_score=(round(sbert_score,6) if sbert_score is not None else None),
        combined_score=round(combined,6),
        top_tfidf_terms=top_terms_serializable,
        note=note
    )

# LLM endpoints (if llm_utils is available)
if _HAS_LLM_UTILS:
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
            raw = generate_structured(prompt=prompt + "\n\n" + req.get("full_text", "")[:30000])
        except Exception as e:
            logger.exception("LLM structured extraction failed")
            raise HTTPException(status_code=500, detail=f"LLM error: {e}")

        # normalize result: generate_structured returns a dict (normalized) or {'__raw_text': ...}
        structured = None
        try:
            if isinstance(raw, dict) and "__raw_text" in raw:
                # attempt to parse embedded json
                import json as _json
                try:
                    structured = _json.loads(raw["__raw_text"])
                except Exception:
                    structured = raw
            else:
                structured = raw
        except Exception:
            structured = {"__raw_text": str(raw)}

        return {"structured": structured}

# Combined pipeline
@app.post("/full_pipeline", response_model=FullPipelineResponse)
async def full_pipeline(
    resume: UploadFile = File(...),
    job_description: str = Form(...),
    rewrite_bullets: bool = Form(False),
    extract_structured_flag: bool = Form(False),
    max_rewrite_bullets: int = Form(6)
):
    contents = await resume.read()
    size = len(contents)
    resume.file.seek(0)
    try:
        extracted = extract_text_from_upload(resume)
    except Exception as e:
        logger.exception("Extraction failed")
        raise HTTPException(status_code=500, detail=f"extraction error: {e}")

    sections = split_into_sections(extracted)
    short_sections = {k: re.sub(r"\s+", " ", v).strip()[:1200] + ("..." if len(v)>1200 else "") for k,v in sections.items()}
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
    top_terms_serializable = [[t, round(val,6)] for t, val in top_terms]

    structured_result = None
    rewrites_result = None
    note = None

    # optional structured extraction
    if extract_structured_flag:
        if not _HAS_LLM_UTILS:
            raise HTTPException(status_code=503, detail="LLM utilities not installed.")
        if not os.getenv("GEMINI_API_KEY"):
            raise HTTPException(status_code=503, detail="GEMINI_API_KEY not configured.")
        prompt = "Extract a structured resume JSON (name, contact, skills, education, experiences) from the raw text. Return valid JSON."
        try:
            raw = generate_structured(prompt=prompt + "\n\n" + sections.get("full_text","")[:30000])
            # normalize: generate_structured already tries to return dict; but handle strings
            if isinstance(raw, dict) and "__raw_text" in raw:
                import json as _json
                try:
                    structured_result = _json.loads(raw["__raw_text"])
                    if not isinstance(structured_result, dict):
                        structured_result = {"__raw_text": raw["__raw_text"]}
                except Exception:
                    structured_result = {"__raw_text": raw["__raw_text"]}
            elif isinstance(raw, str):
                import json as _json
                try:
                    structured_result = _json.loads(raw)
                    if not isinstance(structured_result, dict):
                        structured_result = {"__raw_text": raw}
                except Exception:
                    structured_result = {"__raw_text": raw}
            else:
                structured_result = raw
        except Exception as e:
            logger.exception("Structured extraction failed")
            structured_result = {"__error": str(e)}
            note = (note or "") + " structured_extraction_failed;"

    # optional rewrite bullets
    if rewrite_bullets:
        if not _HAS_LLM_UTILS:
            raise HTTPException(status_code=503, detail="LLM utilities not installed.")
        if not os.getenv("GEMINI_API_KEY"):
            raise HTTPException(status_code=503, detail="GEMINI_API_KEY not configured.")
        # simple heuristic: collect bullets from experience/projects sections
        bullets = []
        for sec_name in ("experience", "work experience", "projects"):
            sec_text = sections.get(sec_name, "")
            if not sec_text:
                continue
            parts = re.split(r'[\u2022•\-\n\r]+', sec_text)
            for p in parts:
                p = p.strip()
                if len(p) > 20 and len(p.split()) >= 3:
                    bullets.append(p)
        bullets = bullets[:max_rewrite_bullets]
        if bullets:
            try:
                rewrites_result = safe_rewrite_bullets(bullets, role_context=None, max_bullets=max_rewrite_bullets)
            except Exception as e:
                logger.exception("Rewrite bullets failed")
                # provide explanations for each bullet
                rewrites_result = [{"original": b, "rewrite": "", "explanation": f"LLM error: {e}"} for b in bullets]
                note = (note or "") + " rewrite_failed;"

    resp = FullPipelineResponse(
        filename=resume.filename,
        size_bytes=size,
        parsed_sections=short_sections,
        extracted_skills=extracted_skills,
        tfidf_score=round(tfidf_score,6),
        sbert_score=(round(sbert_score,6) if sbert_score is not None else None),
        combined_score=round(combined,6),
        top_tfidf_terms=top_terms_serializable,
        structured_resume=structured_result,
        rewritten_bullets=rewrites_result,
        note=note
    )
    return resp
