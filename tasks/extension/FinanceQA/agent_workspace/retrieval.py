"""Build a local SQLite FTS5 index from the supplied annual reports."""
import re
import sqlite3
import textwrap
import time
from pathlib import Path

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
WIDTH = 1100
ITEM = re.compile(r"^item\s*(\d{1,2}[A-C]?)\b", re.I)
STOP = set("a an the to from with as of is was were did on are and or in for by its has have "
           "what which how that this company s during recently recent period year most overall".split())


def clean(node):
    return " ".join(node.get_text().split())


def blocks(path):
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    for tag in soup.find_all(["script", "style", "ix:header", "noscript"]):
        tag.decompose()
    for tag in soup.find_all(style=re.compile(r"display:\s*none", re.I)):
        tag.decompose()

    # SEC reports use leaf divs for paragraphs and nested divs for table cells.
    for node in soup.find_all(["div", "p", "table"]):
        if node.find_parent("table"):
            continue
        if node.name == "table":
            rows = []
            for tr in node.find_all("tr"):
                cells = [clean(td) for td in tr.find_all(["td", "th"])]
                row = " | ".join(c for c in cells if c)
                if row:
                    rows.append(row)
            if len(rows) == 1 and ITEM.match(rows[0]):
                yield "text", rows[0]
            elif rows and sum(bool(ITEM.match(r)) for r in rows) < 5:
                yield "table", rows
        elif not node.find(["div", "table", "p"]):
            text = clean(node)
            if text and not re.fullmatch(r"Table of Contents|[A-Z]?\d+", text, re.I):
                yield "text", text


def split_text(text):
    for offset in range(0, len(text), WIDTH):
        yield text[offset:offset + WIDTH]


def chunks(path, mode):
    if mode == "flat":
        full = " ".join(" ".join(x) if kind == "table" else x for kind, x in blocks(path))
        for part in split_text(full):
            yield "", part
        return

    section, buf, previous = "", "", ""
    for kind, value in blocks(path):
        if kind == "table":
            if buf:
                yield section, buf
                buf = ""
            # Carry the caption, years and units into subsequent row groups.
            header = "\n".join([previous[-180:], *value[:3]]).strip()
            group = header
            for row in value[3:]:
                if len(group) + len(row) > WIDTH and group != header:
                    for part in split_text(group):
                        yield section, part
                    group = header
                group += "\n" + row
            for part in split_text(group):
                yield section, part
            previous = ""
            continue

        heading = ITEM.match(value) if len(value) < 165 else None
        if heading:
            if buf:
                yield section, buf
                buf = ""
            section = heading[1].upper()
        for part in textwrap.wrap(value, WIDTH):
            if buf and len(buf) + len(part) > WIDTH:
                yield section, buf
                buf = ""
            buf = (buf + "\n" + part).strip()
        previous = value
    if buf:
        yield section, buf


def open_index(mode, rebuild=False):
    path = ROOT / "artifacts" / f"{mode}.sqlite"
    path.parent.mkdir(exist_ok=True)
    if rebuild or not path.exists():
        start = time.perf_counter()
        temp = path.with_suffix(".building")
        db = sqlite3.connect(temp)
        db.execute("DROP TABLE IF EXISTS docs")
        db.execute("""CREATE VIRTUAL TABLE docs USING fts5(
            cik UNINDEXED, file UNINDEXED, year UNINDEXED, section UNINDEXED,
            body, tokenize='porter unicode61')""")
        for report in sorted((DATA / "filings").glob("*/*.htm")):
            year = report.stem.split("-")[-1][:4]
            db.executemany("INSERT INTO docs VALUES (?,?,?,?,?)", (
                (report.parent.name, report.name, year, section, body)
                for section, body in chunks(report, mode)
            ))
            print("Indexed", report.name, flush=True)
        db.commit()
        db.close()
        temp.replace(path)
        print(f"{mode} index built in {time.perf_counter() - start:.2f}s")
    return sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)


def search(db, cik, query, year=None, section=None, enhanced=False):
    terms = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if t not in STOP]
    if not terms:
        return []
    match = " OR ".join(f'"{t}"' for t in dict.fromkeys(terms))
    sql = """SELECT rowid, file, section, body FROM docs
             WHERE docs MATCH ? AND cik=?"""
    params = [match, cik]
    if year:
        sql += " AND year=?"
        params.append(str(year))
    if section:
        sql += " AND section=?"
        params.append(str(section).upper().replace("ITEM", "").strip())
    rows = db.execute(sql + " ORDER BY bm25(docs), year DESC LIMIT 5", params)
    hits = [dict(chunk=i, file=f, section=s, text=t) for i, f, s, t in rows]
    if enhanced:
        seen = {h["chunk"] for h in hits}
        terms = set(terms)

        def coverage(body):
            return len(terms.intersection(re.findall(r"[a-z0-9]+", body.lower())))
        best = max(1, coverage(hits[4]["text"]) if len(hits) == 5 else 0)
        for hit in hits[:4]:
            # An empty heading cannot establish that two chunks share a section.
            if not hit["section"]:
                continue
            i = hit["chunk"]
            for j, body in db.execute("""SELECT rowid, body FROM docs
                    WHERE cik=? AND file=? AND section=? AND rowid IN (?,?) ORDER BY rowid""",
                    (cik, hit["file"], hit["section"], i-1, i+1)):
                score = coverage(body)
                if j not in seen and score > best:
                    best = score
                    hits[4:] = [dict(hit, chunk=j, text=body, neighbor_of=i)]
    return hits
