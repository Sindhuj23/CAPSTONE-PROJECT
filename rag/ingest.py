
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import requests
from bs4 import BeautifulSoup


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_FILE = DATA_DIR / "dermnet_documents.jsonl"


SOURCES = {
    "akiec": {
        "title": "Actinic keratoses",
        "url": "https://dermnetnz.org/topics/actinic-keratosis",
    },
    "bcc": {
        "title": "Basal cell carcinoma",
        "url": "https://dermnetnz.org/topics/basal-cell-carcinoma",
    },
    "bkl": {
        "title": "Seborrhoeic keratoses",
        "url": "https://dermnetnz.org/topics/seborrhoeic-keratosis",
    },
    "df": {
        "title": "Dermatofibroma",
        "url": "https://dermnetnz.org/topics/dermatofibroma",
    },
    "mel": {
        "title": "Melanoma",
        "url": "https://dermnetnz.org/topics/melanoma",
    },
    "nv": {
        "title": "Melanocytic naevi",
        "url": "https://dermnetnz.org/topics/melanocytic-naevus",
    },
    "vasc": {
        "title": "Vascular proliferations and abnormalities",
        "url": "https://dermnetnz.org/topics/vascular-proliferations-and-abnormalities-of-blood-vessels",
    },
}


CHUNK_SIZE = 1000


IGNORED_SECTIONS = {
    "contents",
    "references",
    "reference",
    "bibliography",
    "further reading",
    "related information",
    "related pages",
    "external links",
    "other websites",
    "acknowledgements",
    "acknowledgments",
    "contributors",
    "credits",
    "see also",
}


# Common navigation labels found in article table-of-contents blocks.
NAVIGATION_TERMS = {
    "introduction",
    "demographics",
    "causes",
    "clinical features",
    "classification",
    "complications",
    "diagnosis",
    "treatment",
    "prevention",
    "outlook",
    "management",
    "investigations",
}


def clean_text(text):
    """Normalize whitespace and remove surrounding spaces."""

    return re.sub(r"\s+", " ", text).strip()


def is_navigation_text(text):
    """Identify short table-of-contents navigation summaries."""

    normalized = re.sub(
        r"[^a-z ]",
        " ",
        text.lower()
    )

    words = normalized.split()

    if len(words) < 5 or len(words) > 25:
        return False

    matched_terms = sum(
        1
        for term in NAVIGATION_TERMS
        if term in normalized
    )

    # Require several navigation labels to avoid removing
    # ordinary clinical paragraphs.
    return matched_terms >= 5


def is_noise(text):
    """Identify references, credits, navigation, and page metadata."""

    noise_patterns = [
        r"^(author|authors|credit|image credit|previous contributors|"
        r"reviewing dermatologist|edited by|updated by|"
        r"reviewed by|last reviewed)\s*:",

        r"^(bibliography|references?|other websites|"
        r"further reading|external links)\s*:",

        r"\bdoi\s*:",
        r"\bpmid\s*:",
        r"\bpmc\s*:",
        r"\bisbn\s*:",
        r"\bissn\s*:",
        r"\bpubmed\b",
        r"\bjournal of\b",
        r"\bhttps?://doi\.org/",
    ]

    if is_navigation_text(text):
        return True

    return any(
        re.search(pattern, text, re.IGNORECASE)
        for pattern in noise_patterns
    )


def extract_content(html):
    """Extract useful article text while excluding page navigation."""

    soup = BeautifulSoup(html, "html.parser")

    # Remove non-article HTML elements.
    for element in soup.select(
        "script, style, nav, footer, header, aside, "
        "form, noscript, iframe, button"
    ):
        element.decompose()

    content = (
        soup.find("main")
        or soup.find("article")
        or soup.body
    )

    if content is None:
        raise ValueError("Could not locate article content.")

    paragraphs = []
    seen = set()

    current_heading = ""
    skip_section = False

    for element in content.find_all(["h2", "h3", "p", "li"]):

        text = clean_text(
            element.get_text(" ", strip=True)
        )

        if not text:
            continue

        # Track headings and identify excluded sections.
        if element.name in ("h2", "h3"):

            current_heading = text

            heading_key = re.sub(
                r"[^a-z0-9 ]",
                "",
                text.lower()
            ).strip()

            skip_section = (
                heading_key in IGNORED_SECTIONS
            )

            continue

        # Skip paragraphs inside excluded sections.
        if skip_section:
            continue

        # Ignore very short fragments.
        if len(text) < 50:
            continue

        # Remove references and navigation text.
        if is_noise(text):
            continue

        # Remove list items dominated by hyperlinks.
        if element.name == "li":

            links = element.find_all("a")

            linked_text = sum(
                len(clean_text(link.get_text(" ", strip=True)))
                for link in links
            )

            if (
                links
                and linked_text / max(len(text), 1) > 0.5
            ):
                continue

        # Add section heading as retrieval context.
        if current_heading:
            text = f"{current_heading}: {text}"

        # Remove duplicate paragraphs.
        if text in seen:
            continue

        seen.add(text)
        paragraphs.append(text)

    if not paragraphs:
        raise ValueError(
            "No readable article text extracted."
        )

    return paragraphs


def create_chunks(paragraphs):
    """Create chunks without exceeding the configured size."""

    chunks = []
    current = ""

    for paragraph in paragraphs:

        # Split paragraphs that exceed the chunk limit.
        if len(paragraph) > CHUNK_SIZE:

            if current:
                chunks.append(current)
                current = ""

            words = paragraph.split()
            part = ""

            for word in words:

                candidate = f"{part} {word}".strip()

                if len(candidate) > CHUNK_SIZE and part:
                    chunks.append(part)
                    part = word
                else:
                    part = candidate

            if part:
                current = part

            continue

        candidate = f"{current}\n{paragraph}".strip()

        if len(candidate) > CHUNK_SIZE and current:
            chunks.append(current)
            current = paragraph
        else:
            current = candidate

    if current:
        chunks.append(current)

    return chunks


def download_source(session, label, source):
    """Download and process one DermNet article."""

    response = session.get(
        source["url"],
        timeout=30
    )

    response.raise_for_status()

    paragraphs = extract_content(response.text)
    chunks = create_chunks(paragraphs)

    retrieved_at = datetime.now(
        timezone.utc
    ).isoformat()

    documents = []

    for index, chunk in enumerate(chunks):

        documents.append({
            "id": f"{label}_{index:04d}",
            "text": chunk,
            "metadata": {
                "class_label": label,
                "title": source["title"],
                "publisher": "DermNet NZ",
                "url": source["url"],
                "retrieved_at": retrieved_at,
                "chunk_index": index,
            },
        })

    print(
        f"{label}: {len(paragraphs)} text sections | "
        f"{len(chunks)} chunks"
    )

    return documents


def main():

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    session = requests.Session()

    session.headers.update({
        "User-Agent": "SkinDiseaseResearchPrototype/1.0"
    })

    all_documents = []

    for label, source in SOURCES.items():

        try:

            documents = download_source(
                session,
                label,
                source
            )

            all_documents.extend(documents)

        except Exception as error:

            print(
                f"FAILED: {label} | "
                f"{type(error).__name__}: {error}"
            )

    if not all_documents:
        raise RuntimeError(
            "No documents were successfully processed."
        )

    # Verify document IDs before saving.
    document_ids = [
        document["id"]
        for document in all_documents
    ]

    if len(document_ids) != len(set(document_ids)):
        raise RuntimeError(
            "Duplicate document IDs detected."
        )

    # Save extracted documents as JSONL.
    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:

        for document in all_documents:

            file.write(
                json.dumps(
                    document,
                    ensure_ascii=False
                ) + "\n"
            )

    print("\nIngestion completed.")
    print(f"Total documents: {len(all_documents)}")
    print(f"Unique IDs: {len(set(document_ids))}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
