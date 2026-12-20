from datetime import datetime, timezone
from hashlib import sha256
import json

from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter

from embeddings.ollama import MODEL
from ..sources import PAGES, html_path

SPLITTER = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120)


def extract(html, school="stanford", topic=""):
    soup = BeautifulSoup(html, "html.parser")
    main = soup.select_one(".page-content") or soup.find("main") or soup.article
    heading = (main.h1 if school == "stanford" else soup.title) if main else None
    if not heading:
        raise ValueError(f"Missing {school} page title or main content")
    title = " ".join(heading.get_text(" ", strip=True).split())
    for el in main.select("nav, aside, script, style, footer, form, [role=navigation]"):
        el.decompose()
    blocks = main.select(".su-wysiwyg-text") or [main]
    chunks = []
    section = title
    lines = []

    def flush():
        for text in SPLITTER.split_text("\n\n".join(lines)):
            chunks.append({"section": section, "content": text})
        lines.clear()

    skip_intro = school == "asu" and topic == "requirements"
    for block in blocks:
        for el in block.select("h2,h3,h4,h5,p,li,tr,summary"):
            if el.find_parent(["li", "tr"]):
                continue
            value = " ".join(el.get_text(" ", strip=True).split())
            if skip_intro:
                if el.name != "h2" or "Tempe" not in value:
                    continue
                skip_intro = False
            if value == "Select a page" or value == "COMING SOON":
                continue
            if not value or value in ("Back to Top", "Main navigation"):
                continue
            # The text-only index cannot answer from diagrams without a transcript.
            if value.lower().endswith(("consider this flow chart:", "consider this flowchart:")):
                continue
            if el.name in ("h2", "h3", "h4", "h5", "summary"):
                flush()
                section = value
            else:
                lines.append(value)
    flush()
    if not chunks:
        raise ValueError(f"No usable text for {title}")
    if school == "ucla" and topic == "engineering-research":
        # Exclude dated event listings, unrelated announcements and contact blocks.
        keep = ("About", "Program Components", "Program Benefits", "Finding a Lab",
                "Discover Types of Research", "Getting Course Credit", "Wondering How to Get")
        chunks = [c for c in chunks if c["section"].startswith(keep)]
    if school != "stanford":
        chunks = [c for c in chunks if len(c["content"]) >= 50]
    return title, chunks


def documents(schools=None):
    for school in schools or PAGES:
        for topic, url in PAGES[school].items():
            path = html_path(school, topic)
            title, chunks = extract(path.read_text(encoding="utf-8"), school, topic)
            if sum(len(c["content"]) for c in chunks) < 200:
                raise ValueError(f"Too little indexable content: {url}")
            revision = sha256(json.dumps([MODEL, title, chunks]).encode()).hexdigest()
            yield dict(document_id=f"{school}-cs-{topic}", school=school, title=title,
                       revision=revision, source_url=url, retrieved_at=datetime.fromtimestamp(
                           path.stat().st_mtime, timezone.utc).isoformat(), chunks=chunks)
