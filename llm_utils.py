# llm_utils.py
"""
Robust Gemini / GenAI helper utilities.

Features:
- genai client initialization (uses GEMINI_API_KEY from env or ADC)
- _retry_call: exponential backoff for transient errors (503/429/rate)
- generate_text: simple text generation with retries
- generate_structured: robust structured JSON extraction with SDK compatibility + model fallback
- safe_rewrite_bullets: guarded LLM rewriting with bullet truncation, model fallback and retries
- JSON extraction from fenced code blocks and wrapper normalization

Requirements:
- google-genai (SDK) recommended: `pip install google-genai`
- GEMINI_API_KEY in environment (.env via python-dotenv is fine)
"""
import os
import time
import random
import logging
import re
import json
from typing import Optional, Dict, Any, List, Callable

# Try to import GenAI SDK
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

# -------------------------
# Client init
# -------------------------
def _get_client():
    """
    Initialize and return a genai client. Use GEMINI_API_KEY if present,
    otherwise rely on application default credentials (ADC) if available.
    """
    if not _HAS_GENAI:
        raise RuntimeError("google-genai SDK not installed. Install via `pip install google-genai`.")
    api_key = os.getenv("GEMINI_API_KEY")
    logger.debug("Creating GenAI client. GEMINI_API_KEY present? %s", bool(api_key))
    if api_key:
        client = genai.Client(api_key=api_key)
    else:
        client = genai.Client()
    logger.debug("GenAI client created.")
    return client

# -------------------------
# Retry/backoff helper
# -------------------------
def _retry_call(func: Callable[[], Any], max_retries: int = 4, base_delay: float = 1.0, jitter: float = 0.3):
    """
    Retry wrapper for transient LLM errors (503/429/RateLimit).
    func is a zero-arg callable that performs the SDK call.
    """
    last_exc = None
    for attempt in range(max_retries):
        try:
            return func()
        except Exception as e:
            last_exc = e
            msg = str(e).lower()
            # simple heuristic for transient errors
            retryable = any(x in msg for x in ("503", "unavailable", "429", "rate", "retry", "timeout"))
            if not retryable or attempt == max_retries - 1:
                logger.exception("LLM call failed (final): %s", e)
                raise
            sleep = base_delay * (2 ** attempt) + random.random() * jitter
            logger.warning("Transient LLM error (attempt %d/%d). Retrying in %.2fs. Error: %s", attempt+1, max_retries, sleep, e)
            time.sleep(sleep)
    raise last_exc

# -------------------------
# JSON extraction helpers
# -------------------------
def _extract_json_from_text(text: str) -> Optional[dict]:
    """
    Attempt to extract a JSON object from text.
    Handles fenced code blocks like ```json { ... } ``` and first {...} occurrence.
    Returns parsed dict or None.
    """
    if not text or not isinstance(text, str):
        return None

    # 1) fenced code block with optional 'json' tag
    m = re.search(r"```(?:json)?\s*({[\s\S]*?})\s*```", text, flags=re.IGNORECASE)
    if m:
        candidate = m.group(1)
        try:
            return json.loads(candidate)
        except Exception:
            # fall through to other heuristics
            pass

    # 2) first {...} JSON object in the text (non-greedy try)
    m2 = re.search(r"(\{(?:[^{}]|\n|(?R))*\})", text, flags=re.DOTALL)
    if m2:
        candidate = m2.group(1)
        try:
            return json.loads(candidate)
        except Exception:
            pass

    # 3) fallback: try a simpler {...} substring
    m3 = re.search(r"(\{[\s\S]*\})", text)
    if m3:
        candidate = m3.group(1)
        try:
            return json.loads(candidate)
        except Exception:
            pass

    return None

def _normalize_structured_response(raw: Any) -> Dict[str, Any]:
    """
    Normalize various SDK wrappers into a simple dict.
    - If raw is dict with 'candidates' -> try to parse inner candidate text
    - If raw is {'__raw_text': '...'} -> try to extract JSON from that text
    - If raw is string -> parse JSON or return {'__raw_text': raw}
    - Otherwise return {'__raw_text': str(raw)}
    """
    if isinstance(raw, dict):
        # case: SDK returned wrapper with candidates list
        if "candidates" in raw and isinstance(raw["candidates"], list) and len(raw["candidates"]) > 0:
            try:
                cand = raw["candidates"][0]
                content = cand.get("content") or cand.get("message") or {}
                txt = None
                if isinstance(content, dict):
                    parts = content.get("parts") or []
                    if parts and isinstance(parts, list) and isinstance(parts[0], dict) and "text" in parts[0]:
                        txt = parts[0]["text"]
                    else:
                        txt = content.get("text")
                if not txt:
                    txt = str(cand)
                parsed = _extract_json_from_text(txt)
                if parsed:
                    return parsed
            except Exception:
                pass

        # case: dict includes '__raw_text'
        if "__raw_text" in raw:
            parsed = _extract_json_from_text(raw["__raw_text"])
            if parsed:
                return parsed
            return {"__raw_text": raw["__raw_text"]}

        # maybe already a proper dict representing structured resume
        return raw

    if isinstance(raw, str):
        parsed = _extract_json_from_text(raw)
        if parsed:
            return parsed
        return {"__raw_text": raw}

    # fallback
    return {"__raw_text": str(raw)}

# -------------------------
# Model fallback helper
# -------------------------
def _try_models_with_fallback(call_fn: Callable[[str], Any], model_candidates: List[str]):
    """
    Try calling call_fn(model=x) for each model in model_candidates until one succeeds.
    call_fn should be a callable accepting a model name and returning the SDK response.
    Returns resp (SDK object) or raises last exception.
    """
    last_exc = None
    for m in model_candidates:
        try:
            logger.debug("Attempting LLM call with model=%s", m)
            return call_fn(m)
        except Exception as e:
            last_exc = e
            logger.warning("Model %s failed: %s", m, e)
            # continue to next candidate
            continue
    # if we reach here, none of the models worked
    raise last_exc

# -------------------------
# Generation helpers
# -------------------------
def generate_text(prompt: str, model: str = "gemini-2.5-flash", max_output_chars: Optional[int] = None) -> str:
    """
    Simple text generation with retries. Returns model text (string).
    """
    if not _HAS_GENAI:
        raise RuntimeError("google-genai SDK not installed.")

    client = _get_client()
    logger.debug("generate_text: model=%s prompt_len=%d", model, len(prompt) if prompt else 0)

    def _call():
        return client.models.generate_content(model=model, contents=prompt)

    resp = _retry_call(_call)
    text = getattr(resp, "text", None) or getattr(resp, "output_text", None) or str(resp)
    logger.debug("generate_text received (truncated): %s", str(text)[:800])
    return text

def generate_structured(prompt: str,
                        model: str = "gemini-2.5-flash",
                        json_schema: Optional[Dict[str, Any]] = None,
                        max_output_chars: Optional[int] = None) -> Dict[str, Any]:
    """
    Try a list of models (primary then smaller fallbacks) to avoid overloads.
    Returns a dict (parsed JSON or {'__raw_text': ...}).
    """
    if not _HAS_GENAI:
        raise RuntimeError("google-genai SDK not installed.")

    client = _get_client()
    logger.debug("generate_structured: model=%s json_schema=%s prompt_len=%d", model, bool(json_schema), len(prompt) if prompt else 0)

    model_candidates = [model, "gemini-2.5-flash", "gemini-2.5-pro"]

    def call_for_model(m):
        base_kwargs_local = {"model": m, "contents": prompt}
        return _retry_call(lambda: client.models.generate_content(**base_kwargs_local))

    # Try models with fallback
    resp = _try_models_with_fallback(call_for_model, model_candidates)

    # Try SDK-specific parsed content first
    try:
        if hasattr(resp, "json"):
            try:
                parsed = resp.json()
                if parsed is not None:
                    logger.debug("generate_structured: SDK returned parsed JSON.")
                    return _normalize_structured_response(parsed)
            except Exception:
                # ignore and fallback to text parsing
                pass
    except Exception:
        pass

    # Fallback: parse text output
    text = getattr(resp, "text", None) or getattr(resp, "output_text", None) or str(resp)
    logger.debug("generate_structured raw text (truncated): %s", str(text)[:1200])
    extracted = _extract_json_from_text(text)
    if extracted:
        return _normalize_structured_response(extracted)

    # if no JSON extracted, return raw text under sentinel key
    return {"__raw_text": text}

# -------------------------
# Safe rewrite bullets (main public helper)
# -------------------------
def safe_rewrite_bullets(bullets: List[str],
                         role_context: Optional[str] = None,
                         model: str = "gemini-2.5-flash",
                         max_bullets: int = 6,
                         max_chars_per_bullet: int = 300) -> List[Dict[str, str]]:
    """
    Rewrite bullets into STAR-style bullets using Gemini.
    - max_bullets: guard to control cost
    - truncates bullets to max_chars_per_bullet
    - uses model fallback and retries for transient errors
    Returns list of {original, rewrite, explanation}.
    """
    if not _HAS_GENAI:
        raise RuntimeError("google-genai SDK not installed.")

    if not bullets:
        return []

    bullets = bullets[:max_bullets]
    bullets_trunc = [(b[:max_chars_per_bullet] + ("..." if len(b) > max_chars_per_bullet else "")) for b in bullets]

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

    bullets_text = "\n".join(f"- {b.strip()}" for b in bullets_trunc)
    prompt = (
        system + "\n\n"
        "Here are the bullets to rewrite:\n"
        f"{bullets_text}\n\n"
        "Return only valid JSON that conforms to the requested schema (array of objects with original, rewrite, explanation)."
    )

    try:
        raw = generate_structured(prompt=prompt, model=model, json_schema=json_schema)
    except Exception as e:
        logger.exception("safe_rewrite_bullets: LLM call failed")
        return [{"original": b, "rewrite": "", "explanation": f"LLM error: {e}"} for b in bullets]

    # Normalize the returned content into a list of dicts
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        if "__raw_text" in raw and isinstance(raw["__raw_text"], str):
            parsed = _extract_json_from_text(raw["__raw_text"])
            if isinstance(parsed, list):
                return parsed
            return [{"original": b, "rewrite": "", "explanation": raw["__raw_text"]} for b in bullets]
        # try to handle SDK wrapper with candidates
        if "candidates" in raw:
            try:
                txt = raw["candidates"][0]["content"]["parts"][0].get("text")
                parsed = _extract_json_from_text(txt)
                if isinstance(parsed, list):
                    return parsed
            except Exception:
                pass
        # try to coerce dict->list if possible
        try:
            if all(isinstance(v, dict) and "rewrite" in v for v in raw.values()):
                return [raw[k] for k in sorted(raw.keys())]
        except Exception:
            pass
        return [{"original": b, "rewrite": "", "explanation": json.dumps(raw)[:1000]} for b in bullets]

    if isinstance(raw, str):
        parsed = _extract_json_from_text(raw)
        if isinstance(parsed, list):
            return parsed
        return [{"original": b, "rewrite": "", "explanation": raw} for b in bullets]

    # ultimate fallback
    return [{"original": b, "rewrite": "", "explanation": f"Unexpected LLM response: {str(raw)[:200]}"} for b in bullets]
