"""
Backward-compatibility shim for the misspelled legacy module `utils.emmbeddings`.
All embedding logic now lives in `utils.embeddings`.
"""

from utils.embeddings import EmbeddingModel

__all__ = ["EmbeddingModel"]
