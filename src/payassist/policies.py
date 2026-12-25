"""Local Markdown policy knowledge base and lightweight retrieval (RAG).

Uses only Python's standard library so beginners can see how retrieval works
before ever adding embeddings or a vector database:
1. Load ``.md`` files from ``policies/``.
2. Split each document into chunks by ``## `` section headings.
3. Score each chunk by keyword overlap against the user's query.
4. Return the top matching chunks with source filenames and headings.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_POLICIES_DIR = Path(__file__).resolve().parents[2] / "policies"
MAX_TOP_K = 10
MAX_QUERY_LENGTH = 500

_TOKEN_PATTERN = re.compile(r"[a-z0-9_]+")
_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "be",
        "by",
        "can",
        "do",
        "for",
        "how",
        "i",
        "in",
        "is",
        "it",
        "my",
        "of",
        "on",
        "or",
        "the",
        "to",
        "was",
        "what",
        "when",
        "why",
        "with",
        "you",
    }
)


@dataclass(frozen=True)
class PolicyChunk:
    """A single section loaded from a policy Markdown document."""

    source: str
    section: str
    content: str


@dataclass(frozen=True)
class PolicyMatch:
    """A scored policy search result with citation metadata."""

    source: str
    section: str
    content: str
    score: float


def _normalize_token(token: str) -> str:
    """Apply lightweight suffix stripping so 'fails'/'failed' and 'payments'/'payment' match."""
    if token.endswith("ing") and len(token) > 5:
        return token[:-3]
    if token.endswith("ed") and len(token) > 4:
        return token[:-2]
    if token.endswith("s") and not token.endswith("ss") and len(token) > 3:
        return token[:-1]
    return token


def _tokenize(text: str) -> set[str]:
    return {
        _normalize_token(token)
        for token in _TOKEN_PATTERN.findall(text.lower())
        if token not in _STOP_WORDS and len(token) > 1
    }


def _split_markdown_sections(source: str, raw_text: str) -> list[PolicyChunk]:
    """Split a Markdown document into chunks grouped by ``## `` headings."""
    chunks: list[PolicyChunk] = []
    current_section = "Overview"
    current_lines: list[str] = []

    for line in raw_text.splitlines():
        if line.startswith("## "):
            body = "\n".join(current_lines).strip()
            if body:
                chunks.append(PolicyChunk(source=source, section=current_section, content=body))
            current_section = line[3:].strip()
            current_lines = []
        elif line.startswith("# ") and not current_lines and current_section == "Overview":
            current_section = line[2:].strip()
        else:
            current_lines.append(line)

    body = "\n".join(current_lines).strip()
    if body:
        chunks.append(PolicyChunk(source=source, section=current_section, content=body))

    return chunks


def load_policy_chunks(policies_dir: str | Path = DEFAULT_POLICIES_DIR) -> list[PolicyChunk]:
    """Load and chunk all Markdown files in ``policies_dir``."""
    directory = Path(policies_dir).resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"Policies directory not found: {directory}")

    chunks: list[PolicyChunk] = []
    for path in sorted(directory.glob("*.md")):
        resolved = path.resolve()
        # Prevent symlinked files from escaping the allowed policies directory.
        try:
            resolved.relative_to(directory)
        except ValueError:
            continue
        if not resolved.is_file():
            continue
        raw_text = resolved.read_text(encoding="utf-8")
        chunks.extend(_split_markdown_sections(source=path.name, raw_text=raw_text))
    return chunks


def search_policies(
    query: str,
    top_k: int = 3,
    policies_dir: str | Path = DEFAULT_POLICIES_DIR,
) -> list[PolicyMatch]:
    """Return the top ``top_k`` policy sections matching ``query``."""
    if not isinstance(query, str):
        raise ValueError("query must be a string")
    cleaned_query = query.strip()
    if not cleaned_query:
        raise ValueError("query must not be empty")
    if len(cleaned_query) > MAX_QUERY_LENGTH:
        raise ValueError(f"query must not exceed {MAX_QUERY_LENGTH} characters")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if top_k > MAX_TOP_K:
        raise ValueError(f"top_k must not exceed {MAX_TOP_K}")

    query_tokens = _tokenize(cleaned_query)
    if not query_tokens:
        return []

    chunks = load_policy_chunks(policies_dir)
    if not chunks:
        return []

    chunk_tokens = [(_tokenize(c.section), _tokenize(c.content)) for c in chunks]
    num_chunks = len(chunks)

    # Inverse Document Frequency (IDF): rarer terms (like 'card_expired') carry more weight
    # than common terms (like 'failed' or 'payment') that appear across many sections.
    doc_freq = {
        term: sum(1 for sec_t, body_t in chunk_tokens if term in sec_t or term in body_t)
        for term in query_tokens
    }

    matches: list[PolicyMatch] = []
    for chunk, (section_tokens, body_tokens) in zip(chunks, chunk_tokens):
        score = 0.0
        for term in query_tokens:
            if doc_freq[term] == 0:
                continue
            idf = math.log((num_chunks + 1) / (doc_freq[term] + 1)) + 1.0
            if term in section_tokens:
                score += idf * 1.5
            elif term in body_tokens:
                score += idf

        if score > 0:
            matches.append(
                PolicyMatch(
                    source=chunk.source,
                    section=chunk.section,
                    content=chunk.content,
                    score=round(score, 3),
                )
            )

    matches.sort(key=lambda m: (-m.score, m.source, m.section))
    return matches[:top_k]
