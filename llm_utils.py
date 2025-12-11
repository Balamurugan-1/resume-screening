# llm_utils.py
"""
Thin wrapper helpers for calling Google Gemini (GenAI) from Python with logging.
Requires google-genai package and GEMINI_API_KEY in environment (.env).
"""
import os
import logging
from typing import Optional, Dict, Any, List, Union

try:
    from google import genai
    _HAS_GENAI = True
except Exception as e:
    genai = None
    _HAS_GENAI = False

logger = logging.getLogger("llm_utils")
logger.setLevel(logging.DEBUG)
if not logger.handlers:
    ch = logging.StreamHandler()
    ch.setLevel(logging.DEBUG)
    logger.addHandler(ch)

def _get_client():
    if not _HAS_GENAI:
        raise RuntimeError("google-genai SDK not installed. Install via `pip install google-genai`.")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set in environment.")
    logger.debug("Initializing GenAI client with provided API key.")
    client = genai.Client(api_key=api_key)
    logger.debug("GenAI client created.")
    return client

def generate_text(prompt: str, model: str = "gemini-2.5-flash", max_output_tokens: int = 512) -> str:
    client = _get_client()
    logger.debug("Calling generate_content (text) model=%s prompt_len=%d", model, len(prompt))
    resp = client.models.generate_content(model=model, contents=prompt, max_output_chars=None)
    text = getattr(resp, "text", None) or getattr(resp, "output_text", None) or str(resp)
    logger.debug("Received response (truncated): %s", str(text)[:500])
    return text

def generate_structured(prompt: str,
                        model: str = "gemini-1.5-flash",
                        json_schema: Optional[Dict[str, Any]] = None,
                        max_output_tokens: int = 1024) -> Dict[str, Any]:
    """
    Call Gemini and try to coerce JSON back. Stays compatible with older google-genai SDKs
    by avoiding response_format; uses generation_config hint when supported.
    """
    client = _get_client()
    logger.debug("Calling generate_content (structured) model=%s json_schema=%s", model, bool(json_schema))

    call_kwargs = {
        "model": model,
        "contents": prompt,
    }
    # Hint JSON output if supported by this SDK version
    generation_config = {"response_mime_type": "application/json"}
    resp = None
    try:
        resp = client.models.generate_content(**call_kwargs, generation_config=generation_config)
    except TypeError:
        # Older SDK; retry without generation_config
        logger.warning("generation_config not supported by this google-genai version; retrying without it.")
        resp = client.models.generate_content(**call_kwargs)

    # try to obtain structured output
    data = None
    if hasattr(resp, "json"):
        try:
            data = resp.json()
        except Exception:
            data = None
    text = getattr(resp, "text", None) or getattr(resp, "output_text", None) or str(resp)
    if data is None:
        import json
        try:
            data = json.loads(text)
        except Exception:
            data = {"__raw_text": text}
    logger.debug("Structured call returned (truncated): %s", str(text)[:1000])
    return data

def safe_rewrite_bullets(bullets: List[str],
                         role_context: Optional[str] = None,
                         model: str = "gemini-2.5-flash",
                         max_bullets: int = 10) -> List[Dict[str, str]]:
    if not bullets:
        return []
    bullets = bullets[:max_bullets]
    system = (
        "You are a helpful resume-writing assistant. "
        "Rewrite each resume bullet into a concise STAR-style bullet (Situation, Task, Action, Result). "
        "Prefer measurable, quantified outcomes if they can be inferred. "
        "If you cannot infer numbers, provide a plausible suggestion and mark it as 'suggested'."
    )
    if role_context:
        system += f" Role/context: {role_context}"
    json_schema = {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "original": {"type": "string"},
                "rewrite": {"type": "string"},
                "explanation": {"type": "string"}
            },
            "required": ["original", "rewrite"]
        }
    }
    bullets_text = "\n".join(f"- {b.strip()}" for b in bullets)
    prompt = (
        system + "\n\n"
        "Here are the bullets to rewrite:\n"
        f"{bullets_text}\n\n"
        "Return only valid JSON that conforms to the requested schema (array of objects with original, rewrite, explanation)."
    )
    try:
        result = generate_structured(prompt=prompt, model=model, json_schema=json_schema)
    except Exception as e:
        logger.exception("LLM call failed in safe_rewrite_bullets")
        # fallback: return original bullets with empty rewrites
        return [{"original": b, "rewrite": "", "explanation": f"LLM error: {e}"} for b in bullets]

    if isinstance(result, list):
        return result
    if isinstance(result, dict) and "__raw_text" in result:
        import json
        try:
            parsed = json.loads(result["__raw_text"])
            if isinstance(parsed, list):
                return parsed
        except Exception:
            pass
    return [{"original": b, "rewrite": "", "explanation": result.get("__raw_text", str(result)) if isinstance(result, dict) else str(result)} for b in bullets]


def suggest_resume_improvements(
    resume_text: str,
    job_description: str,
    extracted_skills: Dict[str, int],
    tfidf_score: float,
    sbert_score: Optional[float],
    combined_score: float,
    top_terms: List[Union[str, List[Any], tuple]],
    model: str = "gemini-1.5-flash",
) -> Dict[str, Any]:
    """
    Generate concise improvement guidance comparing a resume to a JD.
    Returns structured JSON with summary, strengths, gaps, recommendations, and a coarse grade.
    """
    if not resume_text or not job_description:
        return {
            "summary": "Missing resume or job description text.",
            "strengths": [],
            "gaps": ["Provide both resume text and job description."],
            "recommendations": [],
            "resume_grade": "N/A",
        }

    # Normalize top terms into a readable string
    term_strings = []
    for t in top_terms or []:
        if isinstance(t, (list, tuple)) and t:
            term_strings.append(str(t[0]))
        else:
            term_strings.append(str(t))
    top_terms_text = ", ".join(term_strings[:15])

    skills_text = ", ".join(sorted(extracted_skills.keys())) if extracted_skills else "None detected"
    sbert_text = f"{sbert_score:.4f}" if sbert_score is not None else "not available"

    prompt = (
        "You are a resume screening assistant. Compare the resume to the job description and return actionable, succinct guidance.\n"
        "Use the provided similarity signals but do not restate them verbatim.\n"
        "Focus on practical, high-impact edits a candidate can make quickly (skills to add, bullet rewrites, missing keywords, impact quantification).\n\n"
        "Job Description:\n"
        f"{job_description[:6000]}\n\n"
        "Resume Text:\n"
        f"{resume_text[:12000]}\n\n"
        "Signals:\n"
        f"- TF-IDF similarity: {tfidf_score:.4f}\n"
        f"- SBERT similarity: {sbert_text}\n"
        f"- Combined score: {combined_score:.4f}\n"
        f"- Extracted skills: {skills_text}\n"
        f"- Top resume terms: {top_terms_text}\n\n"
        "Return JSON only with fields: summary (string), strengths (array of strings), gaps (array of strings), "
        "recommendations (array of strings with specific edits), resume_grade (one of A, B, C, D)."
    )

    json_schema = {
        "type": "object",
        "properties": {
            "summary": {"type": "string"},
            "strengths": {"type": "array", "items": {"type": "string"}},
            "gaps": {"type": "array", "items": {"type": "string"}},
            "recommendations": {"type": "array", "items": {"type": "string"}},
            "resume_grade": {"type": "string"},
        },
        "required": ["summary", "strengths", "gaps", "recommendations", "resume_grade"],
    }

    try:
        result = generate_structured(prompt=prompt, model=model, json_schema=json_schema)
    except Exception as e:
        # Surface friendlier message for common API overloads
        message = str(e)
        if "503" in message or "overloaded" in message.lower():
            message = "Gemini service is overloaded (503). Please retry shortly or switch model."
        logger.exception("LLM call failed in suggest_resume_improvements")
        return {
            "summary": "LLM error while generating feedback.",
            "strengths": [],
            "gaps": [],
            "recommendations": [],
            "resume_grade": "N/A",
            "error": message,
        }

    if isinstance(result, dict):
        return result
    return {
        "summary": "Unexpected LLM output format.",
        "strengths": [],
        "gaps": [],
        "recommendations": [],
        "resume_grade": "N/A",
        "raw": result,
    }
