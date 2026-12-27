
import io
import re
from flask import Flask, render_template, request, jsonify, send_file
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from xml.sax.saxutils import escape

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    HRFlowable
)

app = Flask(__name__)
application = app


# -----------------------------
# SKILLS DATABASE
# -----------------------------

SKILLS = [
    "python", "java", "c", "c++", "javascript", "html", "css",
    "react", "node.js", "flask", "django", "streamlit",
    "machine learning", "deep learning", "artificial intelligence",
    "data science", "data analysis", "sql", "mysql", "mongodb",
    "nosql", "excel", "power bi", "tableau",
    "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch",
    "git", "github", "aws", "azure", "docker",
    "rest api", "api", "linux", "operating systems",
    "data structures", "algorithms", "dbms",
    "communication", "problem solving", "teamwork",
    "leadership", "project management"
]


# -----------------------------
# RESUME TEXT EXTRACTION
# -----------------------------

def extract_resume_text(file):
    try:
        reader = PdfReader(file)
        text = ""

        for page in reader.pages:
            text += (page.extract_text() or "") + "\n"

        return text.strip()

    except Exception:
        return ""


# -----------------------------
# SKILL EXTRACTION
# -----------------------------

def extract_skills(text):
    text_lower = text.lower()
    found = []

    for skill in SKILLS:
        pattern = r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])"

        if re.search(pattern, text_lower):
            found.append(skill.title())

    return sorted(set(found))


# -----------------------------
# KEYWORD EXTRACTION
# -----------------------------

def extract_keywords(text, limit=20):
    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=100
        )

        matrix = vectorizer.fit_transform([text])

        words = vectorizer.get_feature_names_out()
        scores = matrix.toarray()[0]

        ranked = sorted(
            zip(words, scores),
            key=lambda item: item[1],
            reverse=True
        )

        return [
            word for word, score in ranked[:limit]
            if score > 0
        ]

    except Exception:
        return []


# -----------------------------
# SIMILARITY SCORE
# -----------------------------

def calculate_similarity(resume_text, job_description):

    if not resume_text.strip() or not job_description.strip():
        return 0

    try:
        vectorizer = TfidfVectorizer(stop_words="english")

        matrix = vectorizer.fit_transform([
            resume_text,
            job_description
        ])

        score = cosine_similarity(
            matrix[0:1],
            matrix[1:2]
        )[0][0]

        return round(score * 100, 2)

    except Exception:
        return 0


# -----------------------------
# RESUME SECTION ANALYSIS
# -----------------------------

def analyze_resume_sections(text):

    text_lower = text.lower()

    sections = {
        "Contact Information": [
            "email", "phone", "mobile", "linkedin"
        ],
        "Education": [
            "education", "qualification", "university", "college"
        ],
        "Work Experience": [
            "experience", "employment", "internship"
        ],
        "Skills": [
            "skills", "technical skills", "technologies"
        ],
        "Projects": [
            "projects", "project"
        ],
        "Certifications": [
            "certifications", "certificates"
        ]
    }

    results = {}

    for section, keywords in sections.items():
        found = any(
            keyword in text_lower
            for keyword in keywords
        )

        results[section] = (
            "Present" if found else "Missing"
        )

    return results


# -----------------------------
# SUGGESTIONS
# -----------------------------

def generate_suggestions(
    score,
    missing_skills,
    section_analysis
):

    suggestions = []

    if score < 40:
        suggestions.append(
            "Your resume has low similarity with the job description. "
            "Consider highlighting more relevant experience and skills."
        )

    elif score < 70:
        suggestions.append(
            "Your resume has moderate similarity. "
            "Improve the alignment of your projects and experience."
        )

    else:
        suggestions.append(
            "Your resume has good keyword alignment with the job description."
        )

    if missing_skills:
        suggestions.append(
            "Consider developing and highlighting relevant skills "
            "that are missing from your resume, if you genuinely have them."
        )

    for section, status in section_analysis.items():
        if status == "Missing":
            suggestions.append(
                f"Consider adding a {section} section if it is relevant to your background."
            )

    suggestions.append(
        "Use clear, action-oriented bullet points to describe your projects."
    )

    suggestions.append(
        "Include measurable results where you can accurately support them."
    )

    return suggestions


# -----------------------------
# BULLET POINT REWRITER
# -----------------------------

def rewrite_bullet_points(text):

    lines = text.splitlines()
    rewritten = []

    for line in lines:

        line = line.strip()

        if len(line) < 15:
            continue

        line = re.sub(r"^[•\-\*\d\.\)]+\s*", "", line)

        if not line:
            continue

        if not line.endswith("."):
            line += "."

        rewritten.append(
            "Demonstrated practical contribution by " +
            line[0].lower() + line[1:]
        )

    return rewritten[:10]


# -----------------------------
# COMPLETE RESUME ANALYSIS
# -----------------------------

def analyze_resume(resume_text, job_description):

    resume_skills = extract_skills(resume_text)
    job_skills = extract_skills(job_description)

    matched_skills = [
        skill for skill in job_skills
        if skill.lower() in [s.lower() for s in resume_skills]
    ]

    missing_skills = [
        skill for skill in job_skills
        if skill.lower() not in [s.lower() for s in resume_skills]
    ]

    resume_keywords = extract_keywords(resume_text)
    job_keywords = extract_keywords(job_description)

    matched_keywords = [
        word for word in job_keywords
        if word.lower() in [k.lower() for k in resume_keywords]
    ]

    missing_keywords = [
        word for word in job_keywords
        if word.lower() not in [k.lower() for k in resume_keywords]
    ]

    score = calculate_similarity(
        resume_text,
        job_description
    )

    sections = analyze_resume_sections(resume_text)

    suggestions = generate_suggestions(
        score,
        missing_skills,
        sections
    )

    rewritten_bullets = rewrite_bullet_points(resume_text)

    return {
        "similarity_score": score,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "matched_keywords": matched_keywords,
        "missing_keywords": missing_keywords,
        "section_analysis": sections,
        "suggestions": suggestions,
        "rewritten_bullets": rewritten_bullets
    }


# -----------------------------
# GET UPLOADED RESUME
# -----------------------------

def get_resume_file():

    for field in ["resume", "file", "pdf"]:
        uploaded = request.files.get(field)

        if uploaded and uploaded.filename:
            return uploaded

    return None


# -----------------------------
# HOME PAGE
# -----------------------------

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


# -----------------------------
# ANALYZE ROUTE
# -----------------------------

@app.route("/analyze", methods=["POST"])
def analyze():

    uploaded_file = get_resume_file()

    job_description = (
        request.form.get("job_description")
        or request.form.get("jobDescription")
        or request.form.get("job")
        or ""
    ).strip()

    if not uploaded_file:
        return jsonify({
            "error": "Please upload your resume PDF."
        }), 400

    if not uploaded_file.filename.lower().endswith(".pdf"):
        return jsonify({
            "error": "Please upload a PDF file."
        }), 400

    if not job_description:
        return jsonify({
            "error": "Please enter a job description."
        }), 400

    resume_text = extract_resume_text(uploaded_file)

    if not resume_text:
        return jsonify({
            "error": "Could not extract text from this PDF. Please use a text-based PDF."
        }), 400

    results = analyze_resume(
        resume_text,
        job_description
    )

    return jsonify(results)


# -----------------------------
# PDF REPORT GENERATOR
# -----------------------------

def create_pdf_report(results, job_description):

    buffer = io.BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Title"],
        textColor=colors.HexColor("#2563eb"),
        fontSize=22,
        spaceAfter=15
    )

    heading_style = ParagraphStyle(
        "CustomHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#1d4ed8"),
        spaceBefore=12,
        spaceAfter=7
    )

    normal_style = styles["BodyText"]

    story = []

    story.append(
        Paragraph("AI RESUME ANALYSIS REPORT", title_style)
    )

    story.append(
        Paragraph(
            "Resume analysis based on the supplied job description",
            normal_style
        )
    )

    story.append(Spacer(1, 15))

    story.append(
        Paragraph(
            f"Resume Match Score: "
            f"<b>{results['similarity_score']}%</b>",
            heading_style
        )
    )

    story.append(HRFlowable(
        width="100%",
        color=colors.grey
    ))

    def add_list(title, items):

        story.append(
            Paragraph(escape(title), heading_style)
        )

        if not items:
            story.append(
                Paragraph("None found.", normal_style)
            )
            return

        for item in items:
            story.append(
                Paragraph(
                    "• " + escape(str(item)),
                    normal_style
                )
            )
            story.append(Spacer(1, 4))

    add_list(
        "Matched Skills",
        results["matched_skills"]
    )

    add_list(
        "Missing Skills",
        results["missing_skills"]
    )

    add_list(
        "Matched Keywords",
        results["matched_keywords"]
    )

    add_list(
        "Missing Keywords",
        results["missing_keywords"]
    )

    story.append(
        Paragraph("Resume Section Analysis", heading_style)
    )

    for section, status in results["section_analysis"].items():
        story.append(
            Paragraph(
                f"{escape(section)}: <b>{escape(status)}</b>",
                normal_style
            )
        )

    add_list(
        "Improvement Suggestions",
        results["suggestions"]
    )

    add_list(
        "Rewritten Bullet Point Examples",
        results["rewritten_bullets"]
    )

    story.append(
        Paragraph("Job Description", heading_style)
    )

    safe_description = escape(job_description).replace(
        "\n", "<br/>"
    )

    story.append(
        Paragraph(safe_description, normal_style)
    )

    document.build(story)

    buffer.seek(0)

    return buffer


# -----------------------------
# DOWNLOAD PDF REPORT
# -----------------------------

@app.route("/download-report", methods=["POST"])
def download_report():

    uploaded_file = get_resume_file()

    job_description = (
        request.form.get("job_description")
        or request.form.get("jobDescription")
        or request.form.get("job")
        or ""
    ).strip()

    if not uploaded_file:
        return jsonify({
            "error": "Please upload your resume PDF and analyze it again before downloading."
        }), 400

    if not uploaded_file.filename.lower().endswith(".pdf"):
        return jsonify({
            "error": "Please upload a PDF file."
        }), 400

    if not job_description:
        return jsonify({
            "error": "Please enter the job description again."
        }), 400

    resume_text = extract_resume_text(uploaded_file)

    if not resume_text:
        return jsonify({
            "error": "Could not read your resume PDF."
        }), 400

    results = analyze_resume(
        resume_text,
        job_description
    )

    pdf_buffer = create_pdf_report(
        results,
        job_description
    )

    return send_file(
        pdf_buffer,
        mimetype="application/pdf",
        as_attachment=True,
        download_name="AI_Resume_Analysis_Report.pdf"
    )


# -----------------------------
# VERCEL ENTRY POINT
# -----------------------------

application = app

if __name__ == "__main__":
    app.run(debug=True)
