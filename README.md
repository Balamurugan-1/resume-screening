# Resume Screening Starter (cleaned + TF-IDF + SBERT + LLM hooks)

## Files added/updated
- main.py            (scoring + cleaning + optional LLM endpoints)
- skill_extractor.py
- skills.json
- llm_utils.py       (logging-enabled Gemini wrapper, optional)
- requirements.txt
- .env.example
- README.md

## Setup (local)
1. Create & activate venv:
   python -m venv venv
   source venv/bin/activate   # Windows: .\venv\Scripts\activate

2. Copy `.env.example` -> `.env` and put your GEMINI_API_KEY:
   cp .env.example .env
   # edit .env and add real key

3. Install packages:
   pip install -r requirements.txt

   > If you want to skip SBERT or Gemini installs initially, remove `sentence-transformers` and `google-genai` from requirements and run pip install only the rest.

4. Run server:
   uvicorn main:app --reload

5. Test:
   - Health: GET http://127.0.0.1:8000/
   - Score:
     curl -X POST "http://127.0.0.1:8000/score" \
       -F "resume=@samples/Mine_resume.pdf" \
       -F "job_description=Looking for a machine learning engineer with Python, PyTorch, Docker and ML pipelines"

   - Rewrite bullets (requires GEMINI_API_KEY and llm_utils):
     curl -X POST "http://127.0.0.1:8000/rewrite_bullets" \
       -H "Content-Type: application/json" \
       -d '{"bullets":["Built a Streamlit dashboard to analyze logistics data."],"role_context":"ML intern"}'

## Notes
- The cleaning pipeline (`split_camel_and_join`) improves tokenization from pdfplumber.
- Section-weighted TF-IDF emphasizes `skills` and `experience`.
- SBERT (sentence-transformers) is optional but recommended; install if you want semantic matching.
- LLM endpoints are optional and require `google-genai` package + GEMINI_API_KEY in `.env`.
