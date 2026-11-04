"""Heading-aware chunking for MDN markdown pages.

Rules: split on headings (outside code fences), never split inside a fenced code
block, pack paragraphs up to CHUNK_MAX_CHARS, merge tiny pieces into the previous
one, and prefix every chunk with "Page title > heading path" so it stands alone.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import config

_FRONT = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_HEADING = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
_LINK_MACRO = re.compile(
    r"\{\{\s*(?:jsxref|domxref|htmlelement|cssxref|glossary|httpheader|httpmethod|httpstatus)"
    r"\s*\(\s*[\"']([^\"']+)[\"'](?:\s*,\s*[\"']([^\"']+)[\"'])?[^)]*\)\s*\}\}",
    re.IGNORECASE,
)
_ANY_MACRO = re.compile(r"\{\{.*?\}\}", re.DOTALL)
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)


@dataclass
class Chunk:
    id: str
    text: str
    source: str  # path relative to the JS docs dir, e.g. reference/global_objects/array/foreach/index.md
    title: str
    heading: str
    url: str

    def metadata(self) -> dict:
        return {"source": self.source, "title": self.title, "heading": self.heading, "url": self.url}


def parse_front_matter(raw: str) -> tuple[dict, str]:
    m = _FRONT.match(raw)
    if not m:
        return {}, raw
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line and not line.startswith((" ", "-")):
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip().strip("'\"")
    return meta, raw[m.end():]


def clean_markdown(text: str) -> str:
    text = _COMMENT.sub("", text)
    text = _LINK_MACRO.sub(lambda m: m.group(2) or m.group(1), text)
    text = _ANY_MACRO.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def split_sections(body: str) -> list[tuple[list[str], str]]:
    """Split on headings (ignoring '#' lines inside code fences). Each section keeps its heading line."""
    sections: list[tuple[list[str], str]] = []
    stack: dict[int, str] = {}
    path: list[str] = []
    lines: list[str] = []
    in_fence = False

    for line in body.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        m = None if in_fence else _HEADING.match(line)
        if m:
            text = "\n".join(lines).strip()
            if text:
                sections.append((list(path), text))
            level = len(m.group(1))
            stack = {lvl: t for lvl, t in stack.items() if lvl < level}
            stack[level] = m.group(2).strip()
            path = [stack[lvl] for lvl in sorted(stack)]
            lines = [line]
        else:
            lines.append(line)

    text = "\n".join(lines).strip()
    if text:
        sections.append((list(path), text))
    return sections


def to_blocks(text: str) -> list[str]:
    """Paragraph-level blocks; a fenced code block is always exactly one block."""
    blocks: list[str] = []
    cur: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            cur.append(line)
            if not in_fence:
                blocks.append("\n".join(cur))
                cur = []
            continue
        if not in_fence and not line.strip():
            if cur:
                blocks.append("\n".join(cur))
                cur = []
            continue
        cur.append(line)
    if cur:
        blocks.append("\n".join(cur))
    return blocks


def split_long(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    parts: list[str] = []
    cur = ""
    for block in to_blocks(text):
        if cur and len(cur) + len(block) + 2 > max_chars:
            parts.append(cur)
            cur = block
        else:
            cur = f"{cur}\n\n{block}" if cur else block
    if cur:
        parts.append(cur)
    return parts  # an oversized code block stays whole on purpose


def chunk_document(
    source: str,
    raw: str,
    max_chars: int = config.CHUNK_MAX_CHARS,
    min_chars: int = config.CHUNK_MIN_CHARS,
) -> list[Chunk]:
    meta, body = parse_front_matter(raw)
    if "landing" in meta.get("page-type", ""):
        return []  # link-list pages add noise
    body = clean_markdown(body)
    if len(body) < 50:
        return []

    title = meta.get("title", source)
    slug = meta.get("slug", "")
    url = f"{config.MDN_BASE_URL}/{slug}" if slug else config.MDN_BASE_URL

    pieces: list[tuple[str, str]] = []
    for path, text in split_sections(body):
        heading = " > ".join(path) or "Overview"
        for part in split_long(text, max_chars):
            if pieces and len(part) < min_chars and len(pieces[-1][1]) + len(part) + 2 <= max_chars:
                pieces[-1] = (pieces[-1][0], f"{pieces[-1][1]}\n\n{part}")
            else:
                pieces.append((heading, part))

    return [
        Chunk(
            id=f"{source}#{i}",
            text=f"{title} > {heading}\n\n{part}",
            source=source,
            title=title,
            heading=heading,
            url=url,
        )
        for i, (heading, part) in enumerate(pieces)
    ]
