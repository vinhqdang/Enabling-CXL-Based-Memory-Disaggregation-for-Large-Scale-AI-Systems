"""Highlighted manuscript: the clean PDF with every word that differs from the submitted PDF on yellow.

Usage: python paper/make_highlight.py OLD.pdf NEW.pdf OUT.pdf
The layout is identical to the clean manuscript. Text that only moved (floats, page breaks) is not marked.
"""
import argparse
import difflib
import re

import pymupdf as fitz

ap = argparse.ArgumentParser()
ap.add_argument("old"), ap.add_argument("new"), ap.add_argument("out")
a = ap.parse_args()
RUN = 7  # length of a word sequence that counts as moved, not new


def words(path):
    """[(text, [(page, rect), ...])] in reading order, hyphenated line ends joined, page furniture dropped."""
    doc = fitz.open(path)
    out = []
    for pno, page in enumerate(doc):
        h = page.rect.height
        ws = [w for w in page.get_text("words", sort=False) if 45 < w[1] and w[3] < h - 48]
        i = 0
        while i < len(ws):
            t, boxes = ws[i][4], [(pno, fitz.Rect(ws[i][:4]))]
            while t.endswith("-") and len(t) > 1 and i + 1 < len(ws) and ws[i + 1][5:7] != ws[i][5:7]:
                i += 1
                t = t[:-1] + ws[i][4]
                boxes.append((pno, fitz.Rect(ws[i][:4])))
            out.append((t, boxes))
            i += 1
    return doc, out


def norm(t):
    return re.sub(r"[^\w.%+=<>≤≥×/-]", "", t.replace("-", "")).rstrip(".")


_, A = words(a.old)
doc, B = words(a.new)
x, y = [norm(t) for t, _ in A], [norm(t) for t, _ in B]
new = [False] * len(B)
for op, _, _, j1, j2 in difflib.SequenceMatcher(None, x, y, autojunk=False).get_opcodes():
    if op in ("replace", "insert"):
        for j in range(j1, j2):
            new[j] = bool(y[j])
grams = {tuple(x[i:i + RUN]) for i in range(len(x) - RUN + 1)}
j = 0
for j in range(len(y) - RUN + 1):
    if any(new[j:j + RUN]) and tuple(y[j:j + RUN]) in grams:
        for q in range(j, j + RUN):
            new[q] = False
# a deletion leaves no new word: mark nothing, the response letter lists it
marks = {}
for (t, boxes), n in zip(B, new):
    if n:
        for p, r in boxes:
            marks.setdefault(p, []).append(r)
total = 0
for p, rs in marks.items():
    page = doc[p]
    merged = []
    for r in rs:
        if merged and abs(merged[-1].y0 - r.y0) < 2.5 and -1 < r.x0 - merged[-1].x1 < 7:
            merged[-1] |= r
        else:
            merged.append(fitz.Rect(r))
    shape = page.new_shape()
    for r in merged:
        shape.draw_rect(r + (-0.6, 0.4, 0.6, -0.4))
    shape.finish(color=None, fill=(1, 1, 0.25))
    shape.commit(overlay=False)
    total += len(rs)
doc.set_metadata({"title": doc.metadata.get("title", ""), "author": doc.metadata.get("author", "")})
doc.save(a.out, garbage=3, deflate=True)
print(f"{total} of {len(B)} words highlighted on {len(marks)} pages")
