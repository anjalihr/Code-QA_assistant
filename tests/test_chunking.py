from rag.chunking import chunk_document, clean_markdown, parse_front_matter, split_sections

SAMPLE = """---
title: Array.prototype.forEach()
slug: Web/JavaScript/Reference/Global_Objects/Array/forEach
page-type: javascript-instance-method
---

{{JSRef}}

The **`forEach()`** method executes a function once for each array element.

## Syntax

```js
# not a heading
forEach(callbackFn)
```

## Examples

Loop over {{jsxref("Array", "arrays")}} like this.
"""


def test_front_matter():
    meta, body = parse_front_matter(SAMPLE)
    assert meta["title"] == "Array.prototype.forEach()"
    assert meta["slug"].endswith("Array/forEach")
    assert body.lstrip().startswith("{{JSRef}}")


def test_macros_cleaned():
    cleaned = clean_markdown("See {{jsxref(\"Array\", \"arrays\")}} and {{Compat}}.")
    assert cleaned == "See arrays and ."


def test_headings_ignore_code_fences():
    sections = split_sections("## A\ntext\n```sh\n# comment\n```\n## B\nmore")
    assert [p for p, _ in sections] == [["A"], ["B"]]


def test_chunks_have_context_and_url():
    chunks = chunk_document("reference/global_objects/array/foreach/index.md", SAMPLE, min_chars=0)
    assert chunks
    assert all(c.text.startswith("Array.prototype.forEach() >") for c in chunks)
    assert chunks[0].url == "https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Array/forEach"
    assert "{{" not in "".join(c.text for c in chunks)


def test_code_block_never_split():
    code = "```js\n" + "\n".join(f"console.log({i});" for i in range(40)) + "\n```"
    raw = f"---\ntitle: T\nslug: X\n---\n\n## Ex\n\nIntro paragraph here that is long enough to matter.\n\n{code}\n\nTrailing paragraph text."
    chunks = chunk_document("x/index.md", raw, max_chars=200, min_chars=0)
    assert any(code in c.text for c in chunks)
    assert len(chunks) >= 2


def test_landing_pages_skipped():
    raw = "---\ntitle: T\nslug: X\npage-type: landing-page\n---\n\n" + "words " * 50
    assert chunk_document("x/index.md", raw) == []
