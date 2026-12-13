"""Three ways to split the knowledge base, so retrieval quality can be compared."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    id: str        # "<doc>#<n>"
    doc: str       # file stem, e.g. "returns_and_refunds"
    heading: str   # section heading ("" for fixed/whole)
    text: str


def _read_docs(docs_dir: Path) -> list[tuple[str, str]]:
    return [(p.stem, p.read_text(encoding="utf-8")) for p in sorted(Path(docs_dir).glob("*.md"))]


def chunk_whole(docs_dir: Path) -> list[Chunk]:
    return [Chunk(f"{d}#0", d, "", t.strip()) for d, t in _read_docs(docs_dir)]


def chunk_fixed(docs_dir: Path, words: int = 60, overlap: int = 15) -> list[Chunk]:
    out = []
    for d, t in _read_docs(docs_dir):
        toks = t.split()
        step = max(1, words - overlap)
        for n, i in enumerate(range(0, max(len(toks), 1), step)):
            piece = toks[i:i + words]
            if piece:
                out.append(Chunk(f"{d}#{n}", d, "", " ".join(piece)))
            if i + words >= len(toks):
                break
    return out


def chunk_section(docs_dir: Path) -> list[Chunk]:
    """One chunk per '## ' section; the heading is prepended so it can be matched."""
    out = []
    for d, t in _read_docs(docs_dir):
        title = ""
        n = 0
        for block in re.split(r"(?m)^(?=## )", t):
            block = block.strip()
            if not block:
                continue
            if block.startswith("# "):
                first, _, rest = block.partition("\n")
                title = first[2:].strip()
                block = rest.strip()
                if not block:
                    continue
            if block.startswith("## "):
                head, _, body = block.partition("\n")
                heading = head[3:].strip()
            else:
                heading, body = title, block
            out.append(Chunk(f"{d}#{n}", d, heading, f"{title} - {heading}\n{body.strip()}"))
            n += 1
    return out


STRATEGIES = {"whole": chunk_whole, "fixed": chunk_fixed, "section": chunk_section}


def load_chunks(docs_dir: Path, strategy: str = "section") -> list[Chunk]:
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown chunking strategy {strategy!r}; choose from {sorted(STRATEGIES)}")
    return STRATEGIES[strategy](docs_dir)
