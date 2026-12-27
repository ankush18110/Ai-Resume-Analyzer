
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


# =====================================
# FLASK APPLICATION
# =====================================

app = Flask(__name__)
application = app


# =====================================
# SKILLS DATABASE
# =====================================

SKILLS = [
    "python", "java", "c++", "c#", "javascript",
    "typescript", "html", "css", "react", "node.js",
    "flask", "django", "streamlit", "fastapi",

    "machine learning", "deep learning",
    "artificial intelligence", "data science",
    "data analysis", "natural language processing",
    "computer vision", "generative ai",

    "sql", "mysql", "postgresql", "mongodb",
    "nosql", "database management", "dbms",

    "excel", "power bi", "tableau",
    "pandas", "numpy", "scikit-learn",
    "tensorflow", "pytorch",

    "git", "github", "aws", "azure",
    "docker", "kubernetes", "linux",

    "rest api", "api development",
    "object oriented programming",
    "data structures", "algorithms",
    "operating systems",

    "problem solving", "communication",
    "teamwork", "leadership",
    "critical thinking", "time management",
    "debugging", "testing",
    "software development", "web development"
]


# =====================================
# RESUME SECTION HEADINGS
# =====================================

SECTION_ALIASES = {
    "Contact Information": [
        "contact", "contact information", "personal details"
    ],
    "Professional Summary": [
        "professional summary", "summary", "profile",
        "professional profile", "career objective",
        "objective", "about me"
    ],
    "Education": [
        "education", "academic background",
        "educational qualifications", "academic qualifications"
    ],
    "Work Experience": [
        "work experience", "professional experience",
        "employment history", "experience",
        "internship", "internship experience"
    ],
    "Skills": [
        "skills", "technical skills", "key skills",
        "technical expertise", "core competencies"
    ],
    "Projects": [
        "projects", "academic projects",
        "personal projects", "project experience",
        "academic project"
    ],
    "Certifications": [
        "certifications", "certificates",
        "licenses and certifications"
    ],
    "Training": [
        "training", "courses", "courses and training"
    ],
    "Achievements": [
        "achievements", "awards", "accomplishments"
    ]
}

RELEVANT_DESCRIPTION_SECTIONS = {
    "Professional Summary",
    "Work Experience",
    "Projects"
}


# =====================================
# TEXT NORMALIZATION
# =====================================

def normalize_text(text):

    text = str(text).lower()
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def clean_heading(line):

    line = line.strip().lower()

    line = re.sub(r"^[\W_]+|[\W_]+$", "", line)

    return re.sub(r"\s+", " ", line)


def identify_heading(line):

    cleaned = clean_heading(line)

    for section, aliases in SECTION_ALIASES.items():

        if cleaned in aliases:
            return section

    return None


# =====================================
# RESUME PDF EXTRACTION
# =====================================

def extract_resume_text(file):

    try:

        reader = PdfReader(file)

        text = ""

        for page in reader.pages:
            text += (page.extract_text() or "") + "\n"

        return text.strip()

    except Exception:

        return ""


# =====================================
# SKILL EXTRACTION
# =====================================

def extract_skills(text):

    text_lower = normalize_text(text)

    found = []

    for skill in SKILLS:

        if skill == "c++":

            pattern = r"(?<![a-z0-9])c\+\+(?![a-z0-9])"

        elif skill == "c#":

            pattern = r"(?<![a-z0-9])c#(?![a-z0-9])"

        else:

            pattern = (
                r"(?<![a-z0-9])"
                + re.escape(skill)
                + r"(?![a-z0-9])"
            )

        if re.search(pattern, text_lower):
            found.append(skill.title())

    # Detect C programming only when there is clear context.
    c_patterns = [
        r"\bc programming\b",
        r"\bprogramming in c\b",
        r"\bc language\b",
        r"\blanguage\s*:\s*c\b"
    ]

    if any(re.search(pattern, text_lower) for pattern in c_patterns):
        found.append("C")

    return sorted(set(found))


# =====================================
# KEYWORD EXTRACTION
# =====================================

def extract_keywords(text, limit=20):

    ignored_words = {
        "the", "and", "for", "with", "from",
        "this", "that", "are", "our", "you",
        "your", "will", "have", "has", "been",
        "who", "their", "they", "them", "can",
        "should", "would", "could", "about",
        "into", "using", "use", "work", "working",
        "looking", "candidate", "company", "job",
        "role", "position", "intern", "internship",
        "experience", "knowledge", "basic",
        "strong", "good", "new", "required",
        "preferred", "qualification", "qualifications",
        "responsibility", "responsibilities",
        "able", "must", "also", "such", "any",
        "all", "more", "other", "well", "etc",
        "including", "include", "including"
    }

    try:

        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=200,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9+#.]{2,}\b"
        )

        matrix = vectorizer.fit_transform([text])

        words = vectorizer.get_feature_names_out()
        scores = matrix.toarray()[0]

        ranked = sorted(
            zip(words, scores),
            key=lambda item: item[1],
            reverse=True
        )

        keywords = []

        for word, score in ranked:

            if score <= 0:
                continue

            if word.lower() in ignored_words:
                continue

            if len(word) < 3:
                continue

            keywords.append(word)

            if len(keywords) >= limit:
                break

        return keywords

    except Exception:

        return []


# =====================================
# TEXT SIMILARITY
# =====================================

def calculate_text_similarity(resume_text, job_description):

    if not resume_text.strip() or not job_description.strip():
        return 0

    try:

        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True
        )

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


# =====================================
# MATCH SCORE
# =====================================

def calculate_match_score(
    text_similarity,
    matched_skills,
    job_skills
):

    if job_skills:

        skill_score = (
            len(matched_skills) / len(job_skills)
        ) * 100

        # Transparent combined estimate:
        # 60% text similarity + 40% skill coverage.
        final_score = (
            0.60 * text_similarity
            + 0.40 * skill_score
        )

    else:

        # If no recognized job skills are found,
        # use text similarity alone.
        final_score = text_similarity

    return round(final_score, 2)


# =====================================
# CONTACT INFORMATION
# =====================================

def detect_contact_information(text):

    email_pattern = (
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    )

    phone_pattern = (
        r"(?<!\w)(?:\+91[\s-]?)?"
        r"(?:\d[\s-]?){10}(?!\w)"
    )

    email_found = bool(re.search(email_pattern, text))
    phone_found = bool(re.search(phone_pattern, text))

    return email_found and phone_found


# =====================================
# SECTION DETECTION
# =====================================

def analyze_resume_sections(text):

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    sections = {
        "Contact Information": (
            "Present"
            if detect_contact_information(text)
            else "Missing"
        )
    }

    required_sections = [
        "Professional Summary",
        "Education",
        "Work Experience",
        "Skills",
        "Projects",
        "Certifications"
    ]

    detected = set()

    for line in lines:

        heading = identify_heading(line)

        if heading:
            detected.add(heading)

    for section in required_sections:

        sections[section] = (
            "Present" if section in detected else "Missing"
        )

    return sections


# =====================================
# EXTRACT PROJECT AND EXPERIENCE TEXT
# =====================================

def extract_description_lines(text):

    lines = text.splitlines()

    current_section = None
    descriptions = []

    bullet_pattern = r"^\s*(?:[•●▪*-]|\d+[.)])\s*"

    for line in lines:

        line = line.strip()

        if not line:
            continue

        heading = identify_heading(line)

        if heading:

            current_section = heading
            continue

        if current_section not in RELEVANT_DESCRIPTION_SECTIONS:
            continue

        content = re.sub(
            bullet_pattern,
            "",
            line
        ).strip()

        if len(content) < 30:
            continue

        if re.search(
            r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}",
            content
        ):
            continue

        if re.search(r"https?://|www\.", content, re.I):
            continue

        if len(content.split()) < 5:
            continue

        descriptions.append(content)

    return descriptions


# =====================================
# PROFESSIONAL BULLET SUGGESTIONS
# =====================================

def rewrite_bullet_points(text):

    descriptions = extract_description_lines(text)

    rewritten = []

    replacements = [
        (r"^worked on\b", "Contributed to"),
        (r"^helped with\b", "Supported"),
        (r"^helped\b", "Assisted with"),
        (r"^made\b", "Created"),
        (r"^built\b", "Developed"),
        (r"^created\b", "Developed"),
        (r"^used\b", "Applied"),
        (r"^learned\b", "Developed knowledge of"),
        (r"^responsible for\b", "Handled"),
        (r"^participated in\b", "Contributed to")
    ]

    for description in descriptions:

        content = description.strip()

        content = re.sub(
            r"^[•●▪*\-]+\s*",
            "",
            content
        )

        content = content[0].upper() + content[1:]

        for pattern, replacement in replacements:

            if re.match(pattern, content, re.IGNORECASE):

                content = re.sub(
                    pattern,
                    replacement,
                    content,
                    count=1,
                    flags=re.IGNORECASE
                )

                break

        content = content.rstrip(" .")

        rewritten.append(content + ".")

    if not rewritten:

        return [
            "Add clear descriptions under your Projects or Work Experience sections.",
            "Explain what you developed, which technologies you used, and what your contribution was.",
            "Use action verbs such as Developed, Designed, Implemented and Tested.",
            "Include measurable results only when they are accurate."
        ]

    return rewritten[:10]


# =====================================
# IMPROVEMENT SUGGESTIONS
# =====================================

def generate_suggestions(
    score,
    missing_skills,
    section_analysis
):

    suggestions = []

    if score < 40:

        suggestions.append(
            "Your estimated resume match is low. "
            "Review the job requirements and highlight relevant "
            "projects, education and skills you genuinely possess."
        )

    elif score < 70:

        suggestions.append(
            "Your estimated resume match is moderate. "
            "Improve the descriptions of relevant projects and skills."
        )

    else:

        suggestions.append(
            "Your resume has a strong text and skill match with "
            "this job description. Check that every listed skill "
            "is supported by your actual experience."
        )

    if missing_skills:

        suggestions.append(
            "The following job-related skills were not detected: "
            + ", ".join(missing_skills)
            + ". Add them only if you genuinely possess them."
        )

    for section, status in section_analysis.items():

        if status == "Missing":

            suggestions.append(
                f"Consider adding a clear {section} section if applicable."
            )

    suggestions.append(
        "Use concise, action-oriented descriptions in your projects."
    )

    suggestions.append(
        "Mention the programming languages, tools and technologies "
        "you actually used."
    )

    suggestions.append(
        "Include measurable project outcomes only when you can "
        "accurately support them."
    )

    return suggestions


# =====================================
# COMPLETE RESUME ANALYSIS
# =====================================

def analyze_resume(resume_text, job_description):

    resume_skills = extract_skills(resume_text)
    job_skills = extract_skills(job_description)

    resume_skill_set = {
        skill.lower() for skill in resume_skills
    }

    matched_skills = [
        skill for skill in job_skills
        if skill.lower() in resume_skill_set
    ]

    missing_skills = [
        skill for skill in job_skills
        if skill.lower() not in resume_skill_set
    ]

    resume_keywords = extract_keywords(resume_text)
    job_keywords = extract_keywords(job_description)

    resume_keyword_set = {
        word.lower() for word in resume_keywords
    }

    matched_keywords = [
        word for word in job_keywords
        if word.lower() in resume_keyword_set
    ]

    missing_keywords = [
        word for word in job_keywords
        if word.lower() not in resume_keyword_set
    ]

    text_similarity = calculate_text_similarity(
        resume_text,
        job_description
    )

    score = calculate_match_score(
        text_similarity,
        matched_skills,
        job_skills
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
        "score": score,
        "text_similarity": text_similarity,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "matched_keywords": matched_keywords,
        "missing_keywords": missing_keywords,
        "section_analysis": sections,
        "suggestions": suggestions,
        "rewritten_bullets": rewritten_bullets
    }


# =====================================
# GET UPLOADED RESUME
# =====================================

def get_resume_file():

    for field in ["resume", "file", "pdf"]:

        uploaded = request.files.get(field)

        if uploaded and uploaded.filename:
            return uploaded

    return None


# =====================================
# HOME PAGE
# =====================================

@app.route("/", methods=["GET"])
def home():

    return render_template("index.html")


# =====================================
# ANALYZE ROUTE
# =====================================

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


# =====================================
# CREATE PDF REPORT
# =====================================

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
        "ReportTitle",
        parent=styles["Title"],
        textColor=colors.HexColor("#2563eb"),
        fontSize=21,
        spaceAfter=15
    )

    heading_style = ParagraphStyle(
        "ReportHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#1d4ed8"),
        spaceBefore=12,
        spaceAfter=7
    )

    normal_style = styles["BodyText"]

    story = []

    story.append(
        Paragraph(
            "AI RESUME ANALYSIS REPORT",
            title_style
        )
    )

    story.append(
        Paragraph(
            "Resume analysis based on the supplied job description",
            normal_style
        )
    )

    story.append(Spacer(1, 15))

    score = results.get("similarity_score", 0)
    text_score = results.get("text_similarity", 0)

    story.append(
        Paragraph(
            f"Estimated Resume Match Score: <b>{score}%</b>",
            heading_style
        )
    )

    story.append(
        Paragraph(
            f"Text Similarity: {text_score}%",
            normal_style
        )
    )

    story.append(
        Paragraph(
            "Scoring method: 60% text similarity and 40% "
            "recognized job-skill coverage when job skills are detected. "
            "Otherwise, text similarity alone is used. "
            "This is an estimate, not a hiring prediction.",
            normal_style
        )
    )

    story.append(Spacer(1, 10))

    story.append(
        HRFlowable(
            width="100%",
            color=colors.grey
        )
    )

    def add_list(title, items):

        story.append(
            Paragraph(
                escape(title),
                heading_style
            )
        )

        if not items:

            story.append(
                Paragraph("None found.", normal_style)
            )

            return

        for item in items:

            story.append(
                Paragraph(
                    "&#8226; " + escape(str(item)),
                    normal_style
                )
            )

            story.append(Spacer(1, 4))

    add_list("Matched Skills", results.get("matched_skills", []))

    add_list("Missing Skills", results.get("missing_skills", []))

    add_list("Matched Keywords", results.get("matched_keywords", []))

    add_list("Missing Keywords", results.get("missing_keywords", []))

    story.append(
        Paragraph(
            "Resume Section Analysis",
            heading_style
        )
    )

    for section, status in results.get("section_analysis", {}).items():

        story.append(
            Paragraph(
                f"{escape(section)}: <b>{escape(status)}</b>",
                normal_style
            )
        )

    add_list(
        "Improvement Suggestions",
        results.get("suggestions", [])
    )

    add_list(
        "Professional Bullet Point Suggestions",
        results.get("rewritten_bullets", [])
    )

    story.append(
        Paragraph(
            "Job Description",
            heading_style
        )
    )

    safe_description = escape(
        job_description
    ).replace("\n", "<br/>")

    story.append(
        Paragraph(
            safe_description,
            normal_style
        )
    )

    document.build(story)

    buffer.seek(0)

    return buffer


# =====================================
# DOWNLOAD PDF REPORT
# =====================================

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


# =====================================
# VERCEL ENTRY POINT
# =====================================

application = app

if __name__ == "__main__":
    app.run(debug=True)
