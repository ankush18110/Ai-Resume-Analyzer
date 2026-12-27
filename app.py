```python
import io
import re

from flask import Flask, render_template, request, send_file, jsonify
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from xml.sax.saxutils import escape

from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors


app = Flask(__name__)
application = app

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


SKILLS = [
    "python", "java", "c++", "sql", "machine learning", "deep learning",
    "artificial intelligence", "natural language processing", "nlp",
    "data science", "pandas", "numpy", "tensorflow", "pytorch",
    "scikit-learn", "html", "css", "javascript", "react", "flask",
    "django", "streamlit", "git", "github", "computer vision", "opencv"
]


# Extract text from uploaded PDF
def extract_resume_text(pdf_file):
    reader = PdfReader(pdf_file)
    return "\n".join(
        (page.extract_text() or "") for page in reader.pages
    )


# Detect skills
def extract_skills(text):
    text = text.lower()
    found = []

    for skill in SKILLS:
        pattern = r"(?<!\w)" + re.escape(skill) + r"(?!\w)"

        if re.search(pattern, text):
            found.append(skill)

    return found


# Calculate resume similarity
def calculate_similarity(resume, job_description):
    try:
        vectorizer = TfidfVectorizer(stop_words="english")

        vectors = vectorizer.fit_transform([
            resume,
            job_description
        ])

        similarity = cosine_similarity(
            vectors[0:1],
            vectors[1:2]
        )[0][0]

        return round(float(similarity) * 100, 2)

    except ValueError:
        return 0.0


# Analyze resume
def analyze_resume(resume, job_description):

    resume_skills = extract_skills(resume)
    job_skills = extract_skills(job_description)

    matched_skills = [
        skill for skill in job_skills
        if skill in resume_skills
    ]

    missing_skills = [
        skill for skill in job_skills
        if skill not in resume_skills
    ]

    resume_words = set(
        re.findall(r"\b[a-zA-Z0-9+#.]+\b", resume.lower())
    )

    job_words = set(
        re.findall(r"\b[a-zA-Z0-9+#.]+\b", job_description.lower())
    )

    stop_words = {
        "the", "and", "for", "with", "you", "are", "our",
        "this", "that", "will", "your", "from", "have",
        "has", "who", "can", "all", "not", "but", "their"
    }

    important = [
        word for word in job_words
        if len(word) > 2 and word not in stop_words
    ]

    matched_keywords = [
        word for word in important
        if word in resume_words
    ]

    missing_keywords = [
        word for word in important
        if word not in resume_words
    ]

    return {
        "score": calculate_similarity(resume, job_description),
        "resume_skills": resume_skills,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "matched_keywords": sorted(matched_keywords),
        "missing_keywords": sorted(missing_keywords)
    }


# Generate suggestions
def generate_suggestions(missing_skills):

    skill_suggestions = {
        "python": "Practise Python programming and build small projects.",
        "java": "Learn Java OOP concepts and build a Java application.",
        "sql": "Practise SQL queries, joins and database management.",
        "machine learning": "Build a Machine Learning project using Scikit-learn.",
        "deep learning": "Learn neural networks using TensorFlow or PyTorch.",
        "artificial intelligence": "Explore AI fundamentals and build an AI project.",
        "nlp": "Build an NLP project such as a text classifier.",
        "data science": "Work on a data analysis project.",
        "pandas": "Practise data cleaning using Pandas.",
        "numpy": "Learn NumPy arrays and numerical operations.",
        "tensorflow": "Build a basic neural network using TensorFlow.",
        "pytorch": "Practise building neural networks using PyTorch.",
        "html": "Learn HTML and create a personal webpage.",
        "css": "Practise responsive web design.",
        "javascript": "Build interactive webpages.",
        "react": "Create a frontend application using React.",
        "flask": "Build a Python web application using Flask.",
        "django": "Create a database-backed web application.",
        "streamlit": "Build an interactive data application.",
        "git": "Learn Git commands and version control.",
        "github": "Upload projects with clear README files.",
        "opencv": "Practise image processing using OpenCV."
    }

    suggestions = [
        skill_suggestions.get(
            skill.lower(),
            f"Learn {skill} and practise it through a small project."
        )
        for skill in missing_skills
    ]

    if not suggestions:
        suggestions.append(
            "Your resume contains all detected skills. "
            "Continue improving your projects and practical experience."
        )

    return suggestions


# Check resume sections
def analyze_resume_sections(resume_text):

    sections = {
        "Contact Information": ["email", "phone", "mobile", "linkedin"],
        "Professional Summary": ["summary", "objective", "profile"],
        "Education": ["education", "university", "college", "degree"],
        "Technical Skills": ["skills", "technical skills", "programming languages"],
        "Projects": ["projects", "project"],
        "Experience": ["experience", "internship", "employment"],
        "Certifications": ["certifications", "certificates", "courses"]
    }

    text = resume_text.lower()
    results = {}

    for section, keywords in sections.items():

        found = any(
            keyword in text for keyword in keywords
        )

        results[section] = {
            "present": found,
            "suggestion": (
                "This section appears to be present."
                if found
                else f"Consider adding a {section} section to your resume."
            )
        }

    return results


# Rewrite resume bullet points
def rewrite_bullet_points(text):

    if not text.strip():
        return []

    weak_phrases = {
        "worked on": "Contributed to",
        "work on": "Contribute to",
        "helped with": "Supported",
        "helped in": "Supported",
        "made": "Developed",
        "created": "Developed",
        "did": "Executed",
        "used": "Applied",
        "learned": "Gained practical experience in",
        "responsible for": "Managed",
        "involved in": "Contributed to",
        "handled": "Managed"
    }

    strong_starters = (
        "developed", "designed", "implemented", "built",
        "created", "managed", "analyzed", "automated",
        "optimized", "led", "engineered", "contributed",
        "supported", "executed", "applied", "tested",
        "integrated"
    )

    lines = [
        line.strip().lstrip("•-* ").strip()
        for line in text.splitlines()
        if line.strip()
    ]

    rewritten = []

    for original in lines:

        line = original

        for weak, strong in weak_phrases.items():

            if line.lower().startswith(weak + " "):
                line = strong + line[len(weak):]
                break

        if not line.lower().startswith(strong_starters):
            line = "Contributed to " + line[0].lower() + line[1:]

        if line and line[-1] not in ".!?":
            line += "."

        rewritten.append({
            "original": original,
            "rewritten": line
        })

    return rewritten


# Generate PDF report
def create_pdf_report(
    result,
    section_results,
    suggestions,
    rewritten_bullets
):

    buffer = io.BytesIO()

    doc = SimpleDocTemplate(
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
        textColor=colors.HexColor("#123c69"),
        fontSize=22,
        spaceAfter=15
    )

    heading_style = ParagraphStyle(
        "CustomHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#123c69"),
        spaceBefore=12,
        spaceAfter=8
    )

    normal_style = ParagraphStyle(
        "CustomNormal",
        parent=styles["BodyText"],
        textColor=colors.HexColor("#1f2937")
    )

    story = [
        Paragraph("AI Resume Analyzer Report", title_style),
        Paragraph(
            "Resume analysis and improvement recommendations",
            normal_style
        ),
        Spacer(1, 15),
        HRFlowable(width="100%", color=colors.grey),
        Spacer(1, 15),
        Paragraph("Resume Similarity Score", heading_style),
        Paragraph(f"{result['score']}%", normal_style)
    ]

    for heading, key in [
        ("Matched Skills", "matched_skills"),
        ("Missing Skills", "missing_skills"),
        ("Matched Keywords", "matched_keywords"),
        ("Missing Keywords", "missing_keywords")
    ]:

        story.append(
            Paragraph(heading, heading_style)
        )

        items = result[key] or ["None detected."]

        for item in items:
            story.append(
                Paragraph(
                    f"- {escape(str(item))}",
                    normal_style
                )
            )

    story.append(
        Paragraph("Resume Section Improvement", heading_style)
    )

    for section, details in section_results.items():

        status = "Present" if details["present"] else "Missing"

        story.append(
            Paragraph(
                f"<b>{escape(section)}:</b> {status}",
                normal_style
            )
        )

        story.append(
            Paragraph(
                escape(details["suggestion"]),
                normal_style
            )
        )

        story.append(Spacer(1, 5))

    story.append(
        Paragraph("Improvement Suggestions", heading_style)
    )

    for suggestion in suggestions:
        story.append(
            Paragraph(
                f"- {escape(str(suggestion))}",
                normal_style
            )
        )

    story.append(
        Paragraph("Resume Bullet Point Rewriter", heading_style)
    )

    if rewritten_bullets:

        for item in rewritten_bullets:

            story.append(
                Paragraph(
                    f"<b>Original:</b> {escape(item['original'])}",
                    normal_style
                )
            )

            story.append(
                Paragraph(
                    f"<b>Improved:</b> {escape(item['rewritten'])}",
                    normal_style
                )
            )

            story.append(Spacer(1, 6))

    else:

        story.append(
            Paragraph(
                "No bullet points were provided for rewriting.",
                normal_style
            )
        )

    story.append(Spacer(1, 15))

    story.append(
        Paragraph(
            "Note: Similarity and keyword analysis are basic text "
            "comparisons. They are not official ATS scores or predictions "
            "of hiring success. Bullet point suggestions are rule-based "
            "and should be checked for accuracy before use.",
            normal_style
        )
    )

    doc.build(story)

    buffer.seek(0)

    return buffer


# Homepage
@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


# Analyze resume without refreshing the page
@app.route("/analyze", methods=["POST"])
def analyze():

    uploaded_file = request.files.get("resume")

    job_description = request.form.get(
        "job_description", ""
    ).strip()

    bullet_text = request.form.get("bullet_text", "")

    if not uploaded_file or not uploaded_file.filename:
        return jsonify({
            "error": "Please upload your resume PDF first."
        }), 400

    if not uploaded_file.filename.lower().endswith(".pdf"):
        return jsonify({
            "error": "Please upload a PDF file."
        }), 400

    if not job_description:
        return jsonify({
            "error": "Please enter a job description."
        }), 400

    try:

        resume_text = extract_resume_text(uploaded_file)

        if not resume_text.strip():
            return jsonify({
                "error": "No readable text was found in this PDF."
            }), 400

        result = analyze_resume(
            resume_text,
            job_description
        )

        sections = analyze_resume_sections(resume_text)

        suggestions = generate_suggestions(
            result["missing_skills"]
        )

        rewritten = rewrite_bullet_points(bullet_text)

        return jsonify({
            "result": result,
            "section_results": sections,
            "suggestions": suggestions,
            "rewritten_bullets": rewritten
        })

    except Exception:

        app.logger.exception("Resume analysis failed")

        return jsonify({
            "error": "Could not analyze this PDF. Please check the file and try again."
        }), 400


# Download PDF report
@app.route("/download-report", methods=["POST"])
def download_report():

    uploaded_file = request.files.get("resume")

    job_description = request.form.get(
        "job_description", ""
    ).strip()

    bullet_text = request
