"""Program profiles use pilot CIP codes as search categories, not official degree codes."""
from datetime import datetime, timezone
from hashlib import sha256
import json

from bs4 import BeautifulSoup
from agents.majors import MAJORS
from embeddings.ollama import MODEL
from ..sources import PROGRAMS, SCHOOLS, program_id
from .extract import SPLITTER
from .program_download import program_path


def extract_profile(html, school, code):
    soup = BeautifulSoup(html, "html.parser")
    main = soup.select_one(".page-content") or soup.main or soup.article or soup.select_one("[role=main]")
    if not main or not soup.title:
        raise ValueError("Missing main content or title")
    page = PROGRAMS[school][code]
    heading = " ".join(soup.title.get_text(" ", strip=True).split())
    name = page.get("related", MAJORS[code])
    title = f"{name} | {heading}" if name.lower() not in heading.lower() else heading
    for el in main.select("nav,aside,script,style,footer,form,noscript,header,[role=navigation],"
                          ".menu,.sidebar,.breadcrumb,.breadcrumbs,.wp-block-navigation,.social-share"):
        el.decompose()
    section = name
    paragraphs = []
    chunks = []
    seen = set()

    def relevant(label):
        if school == "purdue":
            return label == name or label.startswith((
                "Program Summary", "Applying to Engineering in West", "Possible Careers",
                "Internships", "High School Course", "Transfer to", "Applying to Computer"))
        if school == "asu":
            return not label.startswith(("STEM-OPT", "Already completed", "Paying for college"))
        if school == "ucla" and code == "42.0101":
            return label.startswith("Psychology B.A.")
        if school == "ucla" and code == "27.0101":
            return label.lower() in ("majors", "majors, minors, & specializations", "honors program in mathematics")
        if school == "ucla" and code == "45.1001":
            return label.startswith(("The Major", "Political Science Fields", "Admissions", "Learning",
                                     "Preparation for", "Declaring the Major", "Departmental Honors",
                                     "Pre-Political", "Quarter in Washington"))
        return not label.startswith(("Connect with undergraduate", "Contact", "Engineering Student Services"))

    def flush():
        if not relevant(section):
            paragraphs.clear()
            return
        for content in SPLITTER.split_text("\n\n".join(paragraphs)):
            if len(content) >= 60 and content not in seen:
                chunks.append(dict(section=section, content=content))
                seen.add(content)
        paragraphs.clear()

    for el in main.select("h1,h2,h3,h4,h5,p,li,tr,summary,dd"):
        if el.find_parent(["li", "tr", "dd"]):
            continue
        value = " ".join(el.get_text(" ", strip=True).split())
        if not value:
            continue
        if el.name.startswith("h") or el.name == "summary":
            flush()
            if school == "asu" and value == "Contact information":
                break
            if school == "ucla" and code == "14.1001" and value.startswith("Computer Engineering B.S"):
                break
            section = value[:240]
        elif value.startswith(("In this section", "Overview | Degree worksheets", "If you need an accessible")):
            continue
        elif not (el.find("a") and value == el.a.get_text(" ", strip=True) and len(value) < 55):
            paragraphs.append(value)
    flush()
    if sum(len(c["content"]) for c in chunks) < 180:
        raise ValueError(f"Insufficient program text for {heading}")
    return title, chunks


def program_documents(schools=None, codes=None):
    for school in schools or PROGRAMS:
        for code in codes or PROGRAMS[school]:
            path = program_path(school, code)
            page = PROGRAMS[school][code]
            title, chunks = extract_profile(path.read_text(), school, code)
            signature = [MODEL, SCHOOLS[school][1], code, page, title, chunks]
            yield dict(document_id=program_id(school, code), school=school, cip_code=code,
                       title=title, chunks=chunks, source_url=page["url"],
                       revision=sha256(json.dumps(signature).encode()).hexdigest(),
                       retrieved_at=datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat())
