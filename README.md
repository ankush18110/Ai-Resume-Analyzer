# AI Resume Analyzer (Vercel + Flask)

A Flask-based conversion of the original Streamlit AI Resume Analyzer.

## Features
- PDF resume text extraction
- TF-IDF and cosine-similarity comparison
- Keyword-based technical skill matching
- Matched and missing job-description keywords
- Resume section checks and improvement suggestions
- Rule-based bullet-point wording suggestions
- Downloadable PDF report

## Run locally
```bash
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000

## Deploy
Push this folder to GitHub, then import the repository into Vercel. Vercel detects the Flask `app` object in the root `app.py`.

## Notes
Similarity and keyword results are basic text comparisons, not official ATS scores or hiring predictions. Skill extraction and section checks use predefined keywords. Bullet suggestions are rule-based and must be checked for accuracy.
