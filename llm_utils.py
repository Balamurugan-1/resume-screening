# llm_utils.py
"""
Thin wrapper helpers for calling Google Gemini (GenAI) from Python with logging.
Requires google-genai package and GEMINI_API_KEY in environment (.env).
"""
import os
import logging
from typing import Optional, Dict, Any, List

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
                        model: str = "gemini-2.5-flash",
                        json_schema: Optional[Dict[str, Any]] = None,
                        max_output_tokens: int = 1024) -> Dict[str, Any]:
    client = _get_client()
    logger.debug("Calling generate_content (structured) model=%s json_schema=%s", model, bool(json_schema))
    call_kwargs = {"model": model, "contents": prompt}
    if json_schema:
        # adapt to SDK: many versions accept `response_format` param with json_schema
        call_kwargs["response_format"] = {"type": "json_schema", "json_schema": json_schema}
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
