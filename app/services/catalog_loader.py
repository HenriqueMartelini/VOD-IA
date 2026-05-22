"""Load catalog metadata from MySQL for LLM orchestrator (titles, genres)."""

from __future__ import annotations

from sqlalchemy.orm import Session, joinedload

from app.models.schemas_db import Content


def load_catalog_from_db(db: Session) -> dict[int, dict]:
    """Return ``{ content_id: {title, genres, duration_sec} }``."""
    contents = (
        db.query(Content)
        .options(
            joinedload(Content.genres),
            joinedload(Content.categories),
        )
        .all()
    )

    catalog: dict[int, dict] = {}
    for content in contents:
        catalog[int(content.id)] = {
            "title": content.title,
            "genres": [genre.name for genre in content.genres],
            "duration_sec": int(content.duration_sec),
        }
    return catalog
