import re
import unicodedata


def _normalize(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text.casefold())
    without_accents = "".join(
        char for char in normalized if not unicodedata.combining(char)
    )
    return re.sub(r"\s+", " ", without_accents).strip()


def _is_project_followup(question: str) -> bool:
    question = _normalize(question)
    return bool(
        re.search(r"\b(?:il|elle|prince)\s+(?:a|avait|aurait)\s+fait\s+quel\s+projet\b", question)
        or re.search(r"\bquel\s+projet\s+(?:a|avait|aurait)-t-(?:il|elle)\b", question)
        or re.search(r"\bquels?\s+projets?\s+(?:a|avait|aurait)-t-(?:il|elle)\b", question)
    )


def select_context(
    question: str,
    chunks: list[str],
    chunk_embeddings: list[list[float]],
    query_embedding: list[float],
    cosine_similarity,
    limit: int = 2,
) -> list[str]:
    scored = sorted(
        zip(chunks, chunk_embeddings),
        key=lambda item: cosine_similarity(query_embedding, item[1]),
        reverse=True,
    )

    normalized_question = _normalize(question)
    asks_about_cidic = bool(
        re.search(r"\bcidic\b", normalized_question)
        or "cite des disciples de christ" in normalized_question
    )
    cidic_chunk = next(
        (
            chunk
            for chunk in chunks
            if "projet phare cidic" in _normalize(chunk)
        ),
        None,
    )
    pin_cidic = cidic_chunk is not None and (
        asks_about_cidic or _is_project_followup(question)
    )

    selected = [cidic_chunk] if pin_cidic else []
    for chunk, _ in scored:
        if chunk not in selected:
            selected.append(chunk)
        if len(selected) >= limit:
            break
    return selected
