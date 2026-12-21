"""Answer generation with Claude, grounded in retrieved chunks via the Citations API.

Each retrieved chunk is passed as its own `document` block with citations enabled, so every
cited span maps back to exactly one chunk (and therefore to a report and page range).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from kcrag.retrieve import Hit

MODEL = os.environ.get("KCRAG_MODEL", "claude-opus-5-6")
ABSTAIN = "I can't answer that from the available reports."

SYSTEM = f"""You answer questions about homelessness in King County, Washington, using ONLY the \
provided report excerpts.

Rules:
- Every factual claim must be supported by the excerpts. Cite them.
- Quote numbers exactly as written, and say which year and report they come from.
- If the excerpts conflict (for example, different years or revised counts), say so.
- If the excerpts do not contain the answer, reply exactly: "{ABSTAIN}" and nothing else.
- Be concise: 2 to 6 sentences unless the question asks for a list."""


@dataclass
class Citation:
    n: int
    chunk_id: str
    title: str
    url: str
    page_start: int
    page_end: int
    quote: str


@dataclass
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    abstained: bool = False
    model: str = MODEL
    usage: dict = field(default_factory=dict)


def _documents(hits: list[Hit]) -> list[dict]:
    docs = []
    for h in hits:
        c = h.chunk
        pages = f"p. {c.page_start}" if c.page_start == c.page_end else f"pp. {c.page_start}-{c.page_end}"
        docs.append({
            "type": "document",
            "source": {"type": "text", "media_type": "text/plain", "data": c.text},
            "title": f"{c.title} ({c.year or 'n.d.'}), {pages}",
            "context": f"Section: {c.section}",
            "citations": {"enabled": True},
        })
    return docs


def answer(question: str, hits: list[Hit], client=None, model: str = MODEL,
           max_tokens: int = 2048, effort: str = "low") -> Answer:
    if not hits:
        return Answer(ABSTAIN, abstained=True, model=model)
    if client is None:
        import anthropic

        client = anthropic.Anthropic()
    resp = client.beta.messages.create(
        model=model,
        max_tokens=max_tokens,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        output_config={"effort": effort},
        system=SYSTEM,
        messages=[{"role": "user", "content": [*_documents(hits), {"type": "text", "text": question}]}],
    )
    if resp.stop_reason == "refusal":
        return Answer(ABSTAIN, abstained=True, model=resp.model)
    return _assemble(resp, hits)


def _assemble(resp, hits: list[Hit]) -> Answer:
    """Turn text blocks + citations into 'claim [1] claim [2]' with a numbered source list."""
    parts: list[str] = []
    cites: list[Citation] = []
    key_to_n: dict[tuple[int, str], int] = {}
    for block in resp.content:
        if block.type != "text":
            continue
        parts.append(block.text)
        marks = []
        for cit in getattr(block, "citations", None) or []:
            idx = cit.document_index
            key = (idx, cit.cited_text)
            if key not in key_to_n:
                c = hits[idx].chunk
                key_to_n[key] = len(cites) + 1
                cites.append(Citation(len(cites) + 1, c.chunk_id, c.title, c.url, c.page_start,
                                      c.page_end, cit.cited_text.strip()))
            if key_to_n[key] not in marks:
                marks.append(key_to_n[key])
        if marks:
            parts.append("".join(f" [{n}]" for n in marks))
    text = "".join(parts).strip()
    usage = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
    return Answer(text, cites, abstained=text.startswith(ABSTAIN[:30]), model=resp.model, usage=usage)
