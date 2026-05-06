"""
ChromaDB collection loader.

Lazily loads and caches both Chroma collections so every module that
needs retrieval shares the same open connection.

Public API
----------
get_article_db()  -> Chroma   restaurant_articles collection
get_image_db()    -> Chroma   food_images collection
get_db_dir()      -> str      resolved path to persisted DB directory
"""

from __future__ import annotations

import os
from pathlib import Path

from langchain_chroma import Chroma

_article_db: Chroma | None = None
_image_db: Chroma | None = None


def get_db_dir() -> str:
    """Return the resolved path to the persisted Chroma directory.

    Reads CHROMA_DB_DIR env var; defaults to ~/chroma_multimodal.
    """
    raw = os.getenv('CHROMA_DB_DIR', '')
    return raw.strip() or str((Path.home() / 'chroma_multimodal').resolve())


def get_article_db() -> Chroma:
    """Return the restaurant_articles Chroma collection (lazy init).

    Output: Chroma collection with 768-d nomic-embed-text vectors.
    Raises: RuntimeError if the DB directory does not exist.
    """
    global _article_db
    if _article_db is None:
        db_dir = get_db_dir()
        if not os.path.isdir(db_dir):
            raise RuntimeError(
                f"[Store] Vector DB not found at '{db_dir}'. "
                "Run Notebook 03 first to build the index."
            )
        _article_db = Chroma(
            collection_name='restaurant_articles',
            persist_directory=db_dir,
        )
        print(
            f"[Store] restaurant_articles loaded — "
            f"{_article_db._collection.count()} vectors"
        )
    return _article_db


def get_image_db() -> Chroma:
    """Return the food_images Chroma collection (lazy init).

    Output: Chroma collection with 1024-d mxbai-embed-large vectors.
    Raises: RuntimeError if the DB directory does not exist.
    """
    global _image_db
    if _image_db is None:
        db_dir = get_db_dir()
        if not os.path.isdir(db_dir):
            raise RuntimeError(
                f"[Store] Vector DB not found at '{db_dir}'. "
                "Run Notebook 03 first to build the index."
            )
        _image_db = Chroma(
            collection_name='food_images',
            persist_directory=db_dir,
        )
        print(
            f"[Store] food_images loaded — "
            f"{_image_db._collection.count()} vectors"
        )
    return _image_db


def reset_store() -> None:
    """Force re-load on the next get_*_db() call. Useful in tests."""
    global _article_db, _image_db
    _article_db = None
    _image_db = None
