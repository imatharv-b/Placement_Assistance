"""Skill taxonomy and normalisation.

Everything downstream (resume parsing, skill-gap analysis, company profiles)
speaks in *canonical* skill names produced by :func:`normalize_skill`, so that
"JS", "Javascript" and "java script" all collapse to one token.
"""
from __future__ import annotations

import re
from typing import Iterable

# category -> canonical skill -> aliases
SKILL_TAXONOMY: dict[str, dict[str, list[str]]] = {
    "programming": {
        "Python": ["python", "python3", "py"],
        "Java": ["java", "core java", "java se"],
        "C++": ["c++", "cpp", "c plus plus"],
        "C": ["c language", "c programming"],
        "JavaScript": ["javascript", "js", "java script", "es6", "ecmascript"],
        "TypeScript": ["typescript", "ts"],
        "Go": ["golang", "go lang"],
        "Rust": ["rust"],
        "C#": ["c#", "csharp", "c sharp", ".net"],
        "R": ["r programming", "r language"],
        "Kotlin": ["kotlin"],
        "Swift": ["swift"],
        "PHP": ["php"],
        "Scala": ["scala"],
        "MATLAB": ["matlab"],
        "Shell Scripting": ["bash", "shell", "shell scripting", "powershell"],
    },
    "core_cs": {
        "Data Structures & Algorithms": [
            "dsa", "data structures", "algorithms", "data structure and algorithm",
            "ds algo", "problem solving",
        ],
        "Operating Systems": ["operating system", "os", "unix", "linux internals"],
        "DBMS": ["dbms", "database management", "rdbms"],
        "Computer Networks": ["computer networks", "networking", "cn", "tcp/ip"],
        "OOPS": ["oops", "object oriented programming", "oop"],
        "System Design": ["system design", "low level design", "high level design", "lld", "hld"],
        "Compiler Design": ["compiler design", "compilers"],
    },
    "web_frontend": {
        "HTML": ["html", "html5"],
        "CSS": ["css", "css3", "sass", "scss"],
        "React": ["react", "reactjs", "react.js"],
        "Angular": ["angular", "angularjs"],
        "Vue": ["vue", "vuejs", "vue.js"],
        "Next.js": ["next.js", "nextjs"],
        "Bootstrap": ["bootstrap"],
        "Tailwind CSS": ["tailwind", "tailwindcss"],
        "Redux": ["redux"],
    },
    "web_backend": {
        "Node.js": ["node", "nodejs", "node.js"],
        "Express.js": ["express", "expressjs", "express.js"],
        "Django": ["django"],
        "Flask": ["flask"],
        "FastAPI": ["fastapi", "fast api"],
        "Spring Boot": ["spring", "spring boot", "springboot"],
        "REST API": ["rest api", "restful", "rest"],
        "GraphQL": ["graphql"],
        "Microservices": ["microservices", "micro services"],
    },
    "databases": {
        "SQL": ["sql", "mysql", "postgresql", "postgres", "oracle db", "plsql", "sql server"],
        "MongoDB": ["mongodb", "mongo", "nosql"],
        "Redis": ["redis"],
        "Cassandra": ["cassandra"],
        "Elasticsearch": ["elasticsearch", "elastic search"],
        "Firebase": ["firebase", "firestore"],
    },
    "data_science": {
        "Pandas": ["pandas"],
        "NumPy": ["numpy"],
        "Data Analysis": ["data analysis", "data analytics", "eda", "exploratory data analysis"],
        "Data Visualization": ["data visualization", "matplotlib", "seaborn", "plotly", "visualisation"],
        "Power BI": ["power bi", "powerbi"],
        "Tableau": ["tableau"],
        "Excel": ["advanced excel", "ms excel", "excel"],
        "Statistics": ["statistics", "statistical analysis", "probability"],
        "Big Data": ["big data", "hadoop", "spark", "pyspark", "hive"],
        "ETL": ["etl", "data pipeline", "airflow"],
    },
    "ml_ai": {
        "Machine Learning": ["machine learning", "ml", "supervised learning", "scikit-learn", "sklearn"],
        "Deep Learning": ["deep learning", "neural network", "cnn", "rnn", "lstm"],
        "TensorFlow": ["tensorflow", "keras"],
        "PyTorch": ["pytorch", "torch"],
        "NLP": ["nlp", "natural language processing", "spacy", "nltk", "transformers"],
        "Computer Vision": ["computer vision", "opencv", "image processing"],
        "Generative AI": ["generative ai", "genai", "llm", "large language model", "prompt engineering", "rag"],
        "MLOps": ["mlops", "mlflow", "model deployment"],
    },
    "cloud_devops": {
        "AWS": ["aws", "amazon web services", "ec2", "s3", "lambda"],
        "Azure": ["azure", "microsoft azure"],
        "GCP": ["gcp", "google cloud"],
        "Docker": ["docker", "containerization"],
        "Kubernetes": ["kubernetes", "k8s"],
        "CI/CD": ["ci/cd", "cicd", "jenkins", "github actions", "gitlab ci"],
        "Terraform": ["terraform", "infrastructure as code"],
        "Linux": ["linux", "ubuntu"],
    },
    "cybersecurity": {
        "Network Security": ["network security", "firewall"],
        "Ethical Hacking": ["ethical hacking", "penetration testing", "pentesting", "vapt"],
        "Cryptography": ["cryptography", "encryption"],
        "SIEM": ["siem", "splunk"],
        "Application Security": ["application security", "owasp", "appsec"],
    },
    "mobile": {
        "Android": ["android", "android development"],
        "iOS": ["ios development"],
        "Flutter": ["flutter", "dart"],
        "React Native": ["react native"],
    },
    "tools": {
        "Git": ["git", "github", "gitlab", "version control"],
        "Jira": ["jira"],
        "Postman": ["postman"],
        "Figma": ["figma", "ui/ux"],
        "Agile": ["agile", "scrum"],
    },
    "soft_skills": {
        "Communication": ["communication", "verbal communication", "presentation"],
        "Teamwork": ["teamwork", "team work", "collaboration", "team player"],
        "Leadership": ["leadership", "team lead"],
        "Aptitude": ["aptitude", "quantitative aptitude", "logical reasoning"],
    },
}

# ---------------------------------------------------------------------------
# Lookup tables built once at import
# ---------------------------------------------------------------------------
_ALIAS_TO_CANONICAL: dict[str, str] = {}
_CANONICAL_TO_CATEGORY: dict[str, str] = {}

for _cat, _skills in SKILL_TAXONOMY.items():
    for _canon, _aliases in _skills.items():
        _CANONICAL_TO_CATEGORY[_canon] = _cat
        _ALIAS_TO_CANONICAL[_canon.lower()] = _canon
        for _a in _aliases:
            _ALIAS_TO_CANONICAL[_a.lower()] = _canon

ALL_SKILLS: list[str] = sorted(_CANONICAL_TO_CATEGORY)
CATEGORIES: list[str] = list(SKILL_TAXONOMY)

# Longest aliases first so "react native" wins over "react" during text scans.
_SORTED_ALIASES = sorted(_ALIAS_TO_CANONICAL, key=len, reverse=True)
_ALIAS_PATTERN = re.compile(
    r"(?<![a-z0-9+#.])(" + "|".join(re.escape(a) for a in _SORTED_ALIASES) + r")(?![a-z0-9])",
    re.IGNORECASE,
)


def normalize_skill(raw: str) -> str | None:
    """Map a free-text skill to its canonical name, or ``None`` if unknown."""
    if not raw:
        return None
    key = re.sub(r"[\s_\-]+", " ", str(raw).strip().lower())
    key = key.strip(" .,;:/|")
    return _ALIAS_TO_CANONICAL.get(key)


def normalize_skill_list(raw: Iterable[str] | str | None) -> list[str]:
    """Normalise a delimited string or iterable of skills to canonical names."""
    if raw is None:
        return []
    if isinstance(raw, str):
        parts = re.split(r"[|,;/\n\t]+", raw)
    else:
        parts = list(raw)

    out: list[str] = []
    for part in parts:
        canon = normalize_skill(part)
        if canon is None:
            # Fall back to scanning the fragment, e.g. "Python (advanced)".
            found = extract_skills_from_text(str(part))
            out.extend(found)
        elif canon not in out:
            out.append(canon)
    # de-duplicate, preserve order
    seen: set[str] = set()
    return [s for s in out if not (s in seen or seen.add(s))]


def extract_skills_from_text(text: str) -> list[str]:
    """Gazetteer scan: pull every known skill mentioned anywhere in ``text``."""
    if not text:
        return []
    found: list[str] = []
    for match in _ALIAS_PATTERN.finditer(text):
        canon = _ALIAS_TO_CANONICAL[match.group(1).lower()]
        if canon not in found:
            found.append(canon)
    return found


def skill_category(skill: str) -> str:
    return _CANONICAL_TO_CATEGORY.get(skill, "other")


def categorize(skills: Iterable[str]) -> dict[str, list[str]]:
    """Group canonical skills by taxonomy category."""
    grouped: dict[str, list[str]] = {}
    for s in skills:
        grouped.setdefault(skill_category(s), []).append(s)
    return grouped
