"""Resume parsing: unstructured text -> structured student profile.

Approach is section classification + rule-based entity extraction over a skill
gazetteer. It is deliberately dependency-light (no spaCy model download needed)
and every extracted field carries the evidence it came from, so a student can
correct anything the parser got wrong before it feeds the scoring engine.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from src.resume.extract import extract_text
from src.resume.skills_db import categorize, extract_skills_from_text

# ---------------------------------------------------------------------------
# Section detection
# ---------------------------------------------------------------------------
SECTION_PATTERNS: dict[str, list[str]] = {
    "education": ["education", "academic", "qualification", "academics", "educational background"],
    "skills": ["skill", "technical skill", "technical proficiency", "technologies", "tech stack",
               "core competencies", "areas of expertise", "programming languages"],
    "projects": ["project", "academic project", "personal project", "key project"],
    "experience": ["experience", "internship", "work experience", "professional experience",
                   "employment", "training", "industrial training"],
    "certifications": ["certification", "certificate", "course", "online course", "licenses"],
    "achievements": ["achievement", "accomplishment", "award", "honor", "honour", "extracurricular",
                     "co-curricular", "activities", "positions of responsibility", "leadership"],
    "publications": ["publication", "paper", "patent", "research"],
    "summary": ["summary", "objective", "profile", "about me", "career objective"],
}

_HEADING_MAX_WORDS = 6


def _match_heading(line: str) -> str | None:
    """Return the section a line is a heading for, else ``None``."""
    stripped = line.strip().strip(":—-–_ ").strip()
    if not stripped or len(stripped.split()) > _HEADING_MAX_WORDS:
        return None
    if re.search(r"[.;]$", stripped) or "@" in stripped:
        return None

    low = re.sub(r"[^a-z ]", " ", stripped.lower()).strip()
    low = re.sub(r"\s+", " ", low)
    if not low:
        return None

    is_headingish = stripped.isupper() or stripped.istitle() or len(stripped.split()) <= 3
    for section, keys in SECTION_PATTERNS.items():
        for key in keys:
            if low == key or low == key + "s" or low.startswith(key):
                if is_headingish or low == key:
                    return section
    return None


def split_sections(text: str) -> dict[str, str]:
    """Split resume text into ``{section_name: body}``.

    Content before the first recognised heading lands in ``header`` - that is
    where the name and contact details usually live.
    """
    sections: dict[str, list[str]] = {"header": []}
    current = "header"
    for line in text.split("\n"):
        found = _match_heading(line)
        if found:
            current = found
            sections.setdefault(current, [])
            # "Skills: Python, Java" puts real content on the heading line;
            # a bare "SKILLS" heading does not. Only the part after a colon
            # can be content - anything else is just the heading itself.
            if ":" in line:
                remainder = line.split(":", 1)[1].strip(" :–—-")
                if len(remainder) > 2:
                    sections[current].append(remainder)
        else:
            sections.setdefault(current, []).append(line)
    return {k: "\n".join(v).strip() for k, v in sections.items()}


# ---------------------------------------------------------------------------
# Field extractors
# ---------------------------------------------------------------------------
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]{2,}")
PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s-]?)?(?:\d{5}[\s-]?\d{5}|\d{10})\b")
GITHUB_RE = re.compile(r"(?:https?://)?(?:www\.)?github\.com/[\w.-]+", re.I)
LINKEDIN_RE = re.compile(r"(?:https?://)?(?:www\.)?linkedin\.com/in/[\w.-]+", re.I)
PORTFOLIO_RE = re.compile(r"(?:https?://)?(?:www\.)?[\w-]+\.(?:dev|me|io|com)/?[\w./-]*", re.I)

CGPA_RE = re.compile(
    r"(?:cgpa|gpa|cpi|sgpa|aggregate)\s*[:\-–]?\s*(\d{1,2}(?:\.\d{1,2})?)\s*(?:/\s*(10|10\.0|4|4\.0))?",
    re.I,
)
PCT_RE = re.compile(r"(\d{1,3}(?:\.\d{1,2})?)\s*%")
YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")

DEGREE_RE = re.compile(
    r"\b(b\.?\s?tech|b\.?\s?e\.?|bachelor(?: of)?(?: technology| engineering)?|m\.?\s?tech|"
    r"m\.?\s?e\.?|mca|bca|b\.?\s?sc|m\.?\s?sc|diploma|hsc|ssc|class\s*(?:xii|x|12|10))\b",
    re.I,
)

BRANCH_KEYWORDS = {
    "Computer Engineering": ["computer engineering", "computer science", "cse", "computer sci"],
    "Information Technology": ["information technology", "it engineering", " it "],
    "AI & Data Science": ["artificial intelligence", "data science", "aiml", "ai & ds", "ai and ds"],
    "Electronics & Telecom": ["electronics", "entc", "e&tc", "telecommunication"],
    "Electrical": ["electrical"],
    "Mechanical": ["mechanical"],
    "Civil": ["civil"],
}

INTERN_ROLE_RE = re.compile(
    r"\b(intern|internship|trainee|apprentice|summer intern|research intern)\b", re.I
)
DURATION_RE = re.compile(
    r"\b((?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s*\d{4})\s*"
    r"(?:-|–|—|to)\s*((?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s*\d{4}|present|current)",
    re.I,
)

PLATFORM_RE = re.compile(r"leetcode|hackerrank|codechef|codeforces|geeksforgeeks|gfg", re.I)
# Match the count next to the word it qualifies, in either order, so
# "Solved 480+ problems on LeetCode" and "LeetCode: 480 problems solved" both
# work - and neither picks up an adjacent contest rating by mistake.
SOLVED_RE = re.compile(
    r"(?:(\d{2,4})\s*\+?\s*(?:dsa\s+)?(?:problems|questions|challenges)"
    r"|(?:problems|questions|challenges)\s*(?:solved)?\s*[:\-]?\s*(\d{2,4}))",
    re.I,
)
RATING_RE = re.compile(r"(?:rating|rated)\s*(?:of|:)?\s*(\d{3,4})\b", re.I)


def _bullets(block: str) -> list[str]:
    """Split a section body into individual entries.

    Resumes signal entry boundaries one of two ways: a blank line between
    multi-line entries, or one entry per line. Detecting which convention a
    section uses is far more reliable than guessing from line length.
    """
    if not block:
        return []

    raw_lines = block.split("\n")
    has_blank_separators = any(not l.strip() for l in raw_lines[1:-1] if True) and any(
        not l.strip() for l in raw_lines
    )

    # Entries keep their internal newlines so callers can treat the first line
    # as a title and the rest as the description.
    if has_blank_separators:
        entries, buffer = [], []
        for line in raw_lines:
            stripped = line.strip(" -*•\t")
            if not stripped:
                if buffer:
                    entries.append("\n".join(buffer))
                    buffer = []
            else:
                buffer.append(stripped)
        if buffer:
            entries.append("\n".join(buffer))
    else:
        # One entry per line, except that a bare date range or a lower-case
        # continuation belongs to the entry above it. Without this, a single
        # internship written across three lines counts as three internships.
        entries = []
        for line in raw_lines:
            stripped = line.strip(" -*•\t")
            if not stripped:
                continue
            is_bare_duration = bool(DURATION_RE.fullmatch(stripped)) or bool(
                re.fullmatch(r"[\w.]*\s*\d{4}\s*(?:-|–|—|to)\s*[\w.]*\s*(?:\d{4}|present|current)", stripped, re.I)
            )
            is_continuation = stripped[:1].islower()
            if entries and (is_bare_duration or is_continuation):
                entries[-1] += " " + stripped
            else:
                entries.append(stripped)

    return [e for e in entries if len(e) > 8]


def _extract_name(header: str) -> str:
    for line in header.split("\n")[:6]:
        s = line.strip()
        if not s or "@" in s or re.search(r"\d", s):
            continue
        words = s.split()
        if 1 < len(words) <= 5 and all(w[:1].isalpha() for w in words):
            if s.isupper() or s.istitle():
                return s.title()
    return ""


def _extract_cgpa(text: str) -> tuple[float | None, str]:
    for m in CGPA_RE.finditer(text):
        val = float(m.group(1))
        scale = m.group(2)
        if scale and scale.startswith("4"):
            val = round(val * 2.5, 2)
        elif val > 10:                      # written as a percentage
            val = round(val / 10, 2)
        if 0 < val <= 10:
            return val, m.group(0).strip()
    # fall back to a percentage in the education block
    m = PCT_RE.search(text)
    if m:
        pct = float(m.group(1))
        if 35 <= pct <= 100:
            return round(pct / 10, 2), m.group(0)
    return None, ""


def _extract_branch(text: str) -> str:
    low = f" {text.lower()} "
    for branch, keys in BRANCH_KEYWORDS.items():
        if any(k in low for k in keys):
            return branch
    return ""


def _extract_dsa(text: str) -> tuple[int | None, str]:
    """Rough DSA proficiency (0-100) inferred from coding-platform stats.

    Only lines that actually mention a competitive-programming platform are
    considered, so an unrelated "solved 200 equations" cannot inflate the score.
    The mapping is a heuristic and the UI presents it as an editable estimate.
    """
    best, evidence = None, ""
    for line in text.split("\n"):
        if not PLATFORM_RE.search(line):
            continue

        for m in SOLVED_RE.finditer(line):
            solved = int(m.group(1) or m.group(2))
            if not 10 <= solved <= 5000:
                continue
            score = min(100, int(round(solved / 6)))       # ~600 problems ≈ 100
            if best is None or score > best:
                best, evidence = score, m.group(0).strip()

        for m in RATING_RE.finditer(line):
            rating = int(m.group(1))
            if 800 <= rating <= 3500:
                score = min(100, int(round((rating - 800) / 15)))
                if best is None or score > best:
                    best, evidence = score, m.group(0).strip()
    return best, evidence


@dataclass
class ParsedResume:
    """Structured output of the resume parser."""

    name: str = ""
    email: str = ""
    phone: str = ""
    github_url: str = ""
    linkedin_url: str = ""
    portfolio_url: str = ""

    branch: str = ""
    cgpa: float | None = None
    tenth_pct: float | None = None
    twelfth_pct: float | None = None
    graduation_year: int | None = None

    skills: list[str] = field(default_factory=list)
    skills_by_category: dict[str, list[str]] = field(default_factory=dict)
    dsa_score: int | None = None

    projects: list[dict] = field(default_factory=list)
    internships: list[dict] = field(default_factory=list)
    certifications: list[str] = field(default_factory=list)
    achievements: list[str] = field(default_factory=list)
    publications: list[str] = field(default_factory=list)

    sections_found: list[str] = field(default_factory=list)
    evidence: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    raw_text: str = ""

    # -- derived counts, so this drops straight into the scoring engine -----
    @property
    def num_projects(self) -> int:
        return len(self.projects)

    @property
    def num_internships(self) -> int:
        return len(self.internships)

    @property
    def num_certifications(self) -> int:
        return len(self.certifications)

    def to_profile(self) -> dict:
        """Convert to the flat profile dict used by scoring and the ML model."""
        return {
            "student_name": self.name,
            "branch": self.branch,
            "cgpa": self.cgpa,
            "tenth_pct": self.tenth_pct,
            "twelfth_pct": self.twelfth_pct,
            "backlogs": 0,
            "dsa_score": self.dsa_score,
            "aptitude_score": None,
            "communication_score": None,
            "num_projects": self.num_projects,
            "num_internships": self.num_internships,
            "num_certifications": self.num_certifications,
            "skills": self.skills,
            "project_text": " | ".join(p.get("title", "") + " " + p.get("description", "") for p in self.projects),
            "github_url": self.github_url,
            "linkedin_url": self.linkedin_url,
        }

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("raw_text", None)
        d["num_projects"] = self.num_projects
        d["num_internships"] = self.num_internships
        d["num_certifications"] = self.num_certifications
        return d

    def completeness(self) -> float:
        """Share of key fields the parser managed to fill (0-1)."""
        checks = [
            bool(self.name), bool(self.email), bool(self.branch), self.cgpa is not None,
            len(self.skills) >= 3, bool(self.projects), bool(self.certifications),
            bool(self.github_url or self.linkedin_url),
        ]
        return sum(checks) / len(checks)


def parse_text(text: str) -> ParsedResume:
    """Parse already-extracted resume text."""
    sections = split_sections(text)
    r = ParsedResume(raw_text=text)
    r.sections_found = [k for k, v in sections.items() if k != "header" and v.strip()]

    header = sections.get("header", "")
    contact_zone = header + "\n" + text[:1200]

    r.name = _extract_name(header)
    if m := EMAIL_RE.search(contact_zone):
        r.email = m.group(0)
    if m := PHONE_RE.search(contact_zone):
        r.phone = m.group(0).strip()
    if m := GITHUB_RE.search(text):
        r.github_url = m.group(0)
    if m := LINKEDIN_RE.search(text):
        r.linkedin_url = m.group(0)

    # -- education -------------------------------------------------------
    edu = sections.get("education", "") or text
    cgpa, ev = _extract_cgpa(edu)
    if cgpa is None and edu is not text:
        cgpa, ev = _extract_cgpa(text)
    r.cgpa = cgpa
    if ev:
        r.evidence["cgpa"] = ev

    r.branch = _extract_branch(edu) or _extract_branch(text)

    # 10th / 12th percentages. Word boundaries matter here: a naive "class x"
    # substring check also matches "Class XII" and silently swaps the two.
    twelfth_re = re.compile(r"\b(12th|xii|hsc|higher\s+secondary|intermediate|diploma)\b", re.I)
    tenth_re = re.compile(r"\b(10th|x|ssc|matriculation|secondary)\b", re.I)

    for line in edu.split("\n"):
        pcts = [float(p) for p in PCT_RE.findall(line)]
        if not pcts:
            continue
        val = pcts[0]
        if not 30 <= val <= 100:
            continue
        # Check 12th first - it is the more specific pattern of the two.
        if twelfth_re.search(line) and r.twelfth_pct is None:
            r.twelfth_pct = val
        elif tenth_re.search(line) and r.tenth_pct is None:
            r.tenth_pct = val

    years = [int(y) for y in re.findall(r"\b(20\d{2})\b", edu)]
    if years:
        r.graduation_year = max(years)

    # -- skills ----------------------------------------------------------
    skills_block = sections.get("skills", "")
    r.skills = extract_skills_from_text(skills_block)
    if len(r.skills) < 3:
        # Formatting varies wildly; fall back to scanning the whole resume.
        whole = extract_skills_from_text(text)
        r.skills = sorted(set(r.skills) | set(whole))
        if not skills_block:
            r.warnings.append("No dedicated skills section found - skills inferred from full resume text.")
    r.skills_by_category = categorize(r.skills)

    dsa, dsa_ev = _extract_dsa(text)
    r.dsa_score = dsa
    if dsa_ev:
        r.evidence["dsa_score"] = dsa_ev

    # -- projects --------------------------------------------------------
    for entry in _bullets(sections.get("projects", "")):
        lines = entry.split("\n")
        title = lines[0].split(".")[0][:90].strip()
        r.projects.append(
            {
                "title": title,
                "description": " ".join(l.strip() for l in lines[1:]) or title,
                "skills": extract_skills_from_text(entry),
            }
        )

    # -- experience / internships ----------------------------------------
    exp_block = sections.get("experience", "")
    for entry in _bullets(exp_block):
        if not INTERN_ROLE_RE.search(entry) and not DURATION_RE.search(entry):
            continue
        duration = DURATION_RE.search(entry)
        role_match = INTERN_ROLE_RE.search(entry)
        r.internships.append(
            {
                "title": entry.split("\n")[0][:90].strip(),
                "description": entry.replace("\n", " "),
                "role": role_match.group(0) if role_match else "",
                "duration": duration.group(0) if duration else "",
                "skills": extract_skills_from_text(entry),
            }
        )

    # -- certifications / achievements / publications --------------------
    flatten = lambda entries: [" ".join(e.split()) for e in entries]
    r.certifications = flatten(c for c in _bullets(sections.get("certifications", "")) if len(c) > 5)
    r.achievements = flatten(_bullets(sections.get("achievements", "")))
    r.publications = flatten(_bullets(sections.get("publications", "")))

    # -- honesty about what could not be read ----------------------------
    if r.cgpa is None:
        r.warnings.append("CGPA not found - enter it manually before scoring.")
    if not r.projects:
        r.warnings.append("No projects detected - check that the section heading is recognisable.")
    if r.dsa_score is None:
        r.warnings.append("No coding-platform stats found - DSA proficiency will need a manual estimate.")
    if len(r.sections_found) < 3:
        r.warnings.append(
            "Only %d section(s) detected; unusual resume layout may reduce extraction accuracy."
            % len(r.sections_found)
        )
    return r


def parse_resume(path: str | Path) -> ParsedResume:
    """Extract text from a resume file and parse it."""
    parsed = parse_text(extract_text(path))
    parsed.evidence["source_file"] = str(Path(path).name)
    return parsed


def parse_directory(directory: str | Path) -> list[ParsedResume]:
    """Batch-parse every supported resume in a folder."""
    from src.resume.extract import SUPPORTED

    out: list[ParsedResume] = []
    for p in sorted(Path(directory).iterdir()):
        if p.suffix.lower() in SUPPORTED:
            try:
                out.append(parse_resume(p))
            except Exception as exc:
                bad = ParsedResume()
                bad.warnings.append(f"Failed to parse {p.name}: {exc}")
                bad.evidence["source_file"] = p.name
                out.append(bad)
    return out


__all__ = ["ParsedResume", "parse_resume", "parse_text", "parse_directory", "split_sections"]
