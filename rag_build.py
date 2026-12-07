"""Builds the RAG index once, offline: splits the three sources into citable pieces and embeds them.

usage: python rag_build.py [path to the course script PDF]
Output in rag_data/: chunks.json (text + source + citation) and embeddings.npy (one row per chunk).
"""
import json
import os
import re
import sys

from bs4 import BeautifulSoup

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "rag_data")
MAX_WORDS = 220      # longer pieces are cut into overlapping windows that keep their heading


def clean(text):
    text = text.replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip()


def windows(text, size=MAX_WORDS, overlap=40):
    words = text.split()
    if len(words) <= size:
        return [text]
    out, start = [], 0
    while start < len(words):
        out.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
        start += size - overlap
    return out


def element_text(node):
    # superscripts become powers ("10^25"); table cells of a point list are joined on one line
    for sup in node.find_all("span", class_="oj-super"):
        sup.replace_with("^" + sup.get_text())
    return clean(node.get_text(" "))


# ---------------------------------------------------------------- AI Act

def ai_act_chunks(path):
    soup = BeautifulSoup(open(path, encoding="utf-8").read(), "html.parser")
    out = []
    for art in soup.find_all("div", id=re.compile(r"^art_\d+$")):
        number = art["id"].split("_")[1]
        title_node = art.find("p", class_="oj-sti-art")
        title = clean(title_node.get_text()) if title_node else ""
        paragraphs = [d for d in art.find_all("div", recursive=False) if re.match(r"^\d{3}\.\d{3}$", d.get("id", ""))]
        if not paragraphs:
            body = element_text(art)
            body = re.sub(rf"^Article {number}\s*", "", body)
            body = body[len(title):].strip() if title and body.startswith(title) else body
            paragraphs = [(None, body)]
        else:
            paragraphs = [(int(d["id"].split(".")[1]), element_text(d)) for d in paragraphs]
        for para, body in paragraphs:
            cite = f"Article {number}" + (f"({para})" if para else "")
            for piece in windows(body):
                out.append({"source": "ai_act", "cite": f"Regulation, {cite}", "title": f"Article {number}: {title}",
                            "text": piece})
    for anx in soup.find_all("div", id=re.compile(r"^anx_[IVX]+$")):
        roman = anx["id"].split("_")[1]
        heads = [clean(p.get_text()) for p in anx.find_all("p", class_="oj-doc-ti")]
        title = heads[1] if len(heads) > 1 else ""
        body = element_text(anx)
        body = body.split(title, 1)[-1].strip() if title else body
        # top-level numbered sections ("1. Biometrics ...") give finer citations where they exist
        sections = re.split(r"(?<=[.;:])\s+(?=\d{1,2}\.\s+[A-Z])", body)
        for sec in sections:
            m = re.match(r"(\d{1,2})\.\s", sec)
            cite = f"Annex {roman}" + (f", point {m.group(1)}" if m else "")
            for piece in windows(sec):
                out.append({"source": "ai_act", "cite": f"Regulation, {cite}", "title": f"Annex {roman}: {title}",
                            "text": piece})
    for rct in soup.find_all("div", id=re.compile(r"^rct_\d+$")):
        number = rct["id"].split("_")[1]
        body = re.sub(r"^\(\d+\)\s*", "", element_text(rct))
        for piece in windows(body):
            out.append({"source": "ai_act", "cite": f"Regulation, Recital {number}", "title": f"Recital {number}",
                        "text": piece, "recital": True})
    return out


# ---------------------------------------------------------------- encyclical

def encyclical_chunks(path):
    soup = BeautifulSoup(open(path, encoding="utf-8").read(), "html.parser")
    out, current, heading = [], None, ""
    for p in soup.find_all("p"):
        text = clean(p.get_text(" "))
        if not text:
            continue
        if re.match(r"^\[\d+\]", text):          # footnotes start: the paragraphs are over
            break
        m = re.match(r"^(\d{1,3})\.\s+(.*)", text)
        if m:
            if current:
                out.append(current)
            current = {"number": int(m.group(1)), "heading": heading, "text": m.group(2)}
        elif current and len(text) > 60:
            current["text"] += " " + text        # a paragraph that continues over several <p>
        elif len(text) < 120 and not text.endswith("."):
            heading = text                       # section titles are short lines between paragraphs
    if current:
        out.append(current)
    chunks = []
    for para in out:
        for piece in windows(para["text"]):
            chunks.append({"source": "encyclical", "cite": f"Magnifica Humanitas, paragraph {para['number']}",
                           "title": para["heading"], "text": piece})
    return chunks


# ---------------------------------------------------------------- course script

def script_chunks(path):
    from pypdf import PdfReader
    reader = PdfReader(path)
    chunks, chapter = [], ""
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        head = re.search(r"CHAPTER\s+(\d+)\.\s+([A-Z][A-Z ,\-–:&]+)", text)
        if head:
            chapter = f"Chapter {head.group(1)} ({head.group(2).strip().title()})"
        text = clean(re.sub(r"-\n(?=[a-z])", "", text))
        if len(text.split()) < 40:
            continue
        for piece in windows(text):
            chunks.append({"source": "script", "cite": f"Course script, {chapter + ', ' if chapter else ''}page {i + 1}",
                           "title": chapter, "text": piece})
    return chunks


def main():
    script = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "script-2026.pdf")
    chunks = ai_act_chunks(os.path.join(DATA, "ai_act.html"))
    print(f"AI Act: {len(chunks)} pieces")
    enc = encyclical_chunks(os.path.join(DATA, "magnifica_humanitas.html"))
    print(f"Encyclical: {len(enc)} pieces")
    chunks += enc
    if os.path.exists(script):
        scr = script_chunks(script)
        print(f"Script: {len(scr)} pieces")
        chunks += scr
    for i, c in enumerate(chunks):
        c["id"] = i
    with open(os.path.join(DATA, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)

    import numpy as np
    from sentence_transformers import SentenceTransformer
    import rag
    model = SentenceTransformer(rag.EMBED_MODEL)
    texts = [rag.passage_text(c) for c in chunks]
    vectors = model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True)
    np.save(os.path.join(DATA, "embeddings.npy"), vectors.astype("float16"))
    print(f"Saved {len(chunks)} pieces and embeddings to {DATA}")


if __name__ == "__main__":
    main()
