import json
import re
from pathlib import Path

from pypdf import PdfReader

try:
    from docx import Document
except ImportError:
    Document = None

POLICY_DIR = Path("policies")
OUT_FILE = Path("chunks.json")
MAX_CHARS = 700      # target chunk size
OVERLAP_CHARS = 150  # context carried into the next chunk


def read_file(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in (".txt", ".md"):
        return path.read_text(encoding="utf-8", errors="ignore")
    if ext == ".pdf":
        return "\n\n".join(p.extract_text() or "" for p in PdfReader(path).pages)
    if ext == ".docx" and Document is not None:
        return "\n\n".join(p.text for p in Document(path).paragraphs)
    return ""


def split_sections(text: str):
    """Split on headings (markdown # or numbered like '3.2 Title'), keep title."""
    sections, title, buf = [], "Introduction", []
    heading = re.compile(r"^(#{1,6}\s+.+|\d+(\.\d+)*\.?\s+[A-Z].{2,80})$")
    for line in text.splitlines():
        if heading.match(line.strip()):
            if buf:
                sections.append((title, "\n".join(buf).strip()))
            title, buf = line.strip().lstrip("#").strip(), []
        else:
            buf.append(line)
    if buf:
        sections.append((title, "\n".join(buf).strip()))
    return [(t, b) for t, b in sections if b]


def chunk_section(body: str):
    """Pack paragraphs into chunks up to MAX_CHARS, with a small overlap."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    chunks, current = [], ""
    for p in paras:
        if current and len(current) + len(p) > MAX_CHARS:
            chunks.append(current)
            current = current[-OVERLAP_CHARS:] + "\n\n" + p
        else:
            current = (current + "\n\n" + p).strip()
    if current:
        chunks.append(current)
    return chunks


def build_chunks():
    all_chunks = []
    for path in sorted(POLICY_DIR.rglob("*")):
        if not path.is_file():
            continue
        text = read_file(path)
        if not text.strip():
            print("skipped (no text read):", path.name)
            continue

        pieces = []
        for title, body in split_sections(text):
            for part in chunk_section(body):
                pieces.append((title, part))

        # merge small neighbouring sections so each chunk holds a full idea
        groups = []
        for title, part in pieces:
            block = f"{title}\n{part}"
            if groups and len(groups[-1]["text"]) + len(block) < MAX_CHARS:
                groups[-1]["text"] += "\n\n" + block
            else:
                groups.append({"section": title, "text": block})

        for g in groups:
            all_chunks.append({
                "id": f"{path.stem}-{len(all_chunks)}",
                "source": path.name,
                "section": g["section"],
                "text": g["text"],
            })
    return all_chunks


if __name__ == "__main__":
    chunks = build_chunks()
    OUT_FILE.write_text(json.dumps(chunks, indent=2), encoding="utf-8")
    print(f"{len(chunks)} chunks from {len({c['source'] for c in chunks})} files")
    for c in chunks[:3]:
        print("-", c["source"], "|", c["section"], "|", c["text"][:80].replace("\n", " "))