from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


# =============================================================================
# PROJECT / ENV
# =============================================================================

PROJECT_ROOT = Path(
    __file__
).resolve().parents[2]

load_dotenv(
    PROJECT_ROOT / ".env",
    override=False,
)

# =============================================================================
# OPENAI
# =============================================================================

OPENAI_API_KEY = os.getenv(
    "OPENAI_API_KEY"
)

LLM_MODEL = os.getenv(
    "LLM_MODEL",
    "gpt-5",
)


# =============================================================================
# MONGODB
# =============================================================================

MONGODB_URI = os.getenv(
    "MONGODB_URI",
    "mongodb://127.0.0.1:27017/?directConnection=true",
)

MONGODB_DB = os.getenv(
    "MONGODB_DB",
    "interpretacje",
)

DOCUMENT_COLLECTION = os.getenv(
    "MONGODB_DOCUMENT_COLLECTION",
    "dokumenty",
)

QUESTION_VECTOR_COLLECTION = os.getenv(
    "MONGODB_QUESTION_VECTOR_COLLECTION",
    "question_vectors",
)

JUSTIFICATION_CHUNK_COLLECTION = os.getenv(
    "MONGODB_JUSTIFICATION_CHUNK_COLLECTION",
    "justification_chunks",
)


# =============================================================================
# ATLAS SEARCH / VECTOR SEARCH
# =============================================================================

QUESTION_VECTOR_INDEX = os.getenv(
    "QUESTION_VECTOR_INDEX",
    "question_vector_index_v1",
)

JUSTIFICATION_BM25_INDEX = os.getenv(
    "JUSTIFICATION_BM25_INDEX",
    "justification_bm25_v2",
)

# =============================================================================
# EMBEDDINGS
# =============================================================================

EMBEDDING_PROVIDER = os.getenv(
    "EMBEDDING_PROVIDER",
    "openai",
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "text-embedding-3-large",
)

EMBEDDING_DIMENSION = int(
    os.getenv(
        "EMBEDDING_DIMENSION",
        "1024",
    )
)


# =============================================================================
# DENSE RETRIEVAL
# =============================================================================

DENSE_QUESTION_LIMIT = int(
    os.getenv(
        "DENSE_QUESTION_LIMIT",
        "100",
    )
)

DENSE_DOCUMENT_LIMIT = int(
    os.getenv(
        "DENSE_DOCUMENT_LIMIT",
        "40",
    )
)

VECTOR_NUM_CANDIDATES = int(
    os.getenv(
        "VECTOR_NUM_CANDIDATES",
        "800",
    )
)


# =============================================================================
# BM25 RETRIEVAL
# =============================================================================

BM25_CHUNK_LIMIT = int(
    os.getenv(
        "BM25_CHUNK_LIMIT",
        "100",
    )
)

BM25_DOCUMENT_LIMIT = int(
    os.getenv(
        "BM25_DOCUMENT_LIMIT",
        "40",
    )
)

BM25_MIN_CHUNK_TOKENS = int(
    os.getenv(
        "BM25_MIN_CHUNK_TOKENS",
        "50",
    )
)


# =============================================================================
# RRF
# =============================================================================

# Finalna fuzja:
# dense documents + BM25 documents

RRF_K = int(
    os.getenv(
        "RRF_K",
        "60",
    )
)

RRF_CANDIDATE_LIMIT = int(
    os.getenv(
        "RRF_CANDIDATE_LIMIT",
        "20",
    )
)


# Fuzja rankingów wielu SubQuestion
# wewnątrz jednego kanału retrieval.

SUBQUESTION_RRF_K = int(
    os.getenv(
        "SUBQUESTION_RRF_K",
        "60",
    )
)

# =============================================================================
# POST-RRF SELECTION
# =============================================================================

POST_RRF_LIMIT = int(
    os.getenv(
        "POST_RRF_LIMIT",
        "10",
    )
)

# =============================================================================
# VERIFICATION
# =============================================================================

VERIFIER_CANDIDATE_LIMIT = int(
    os.getenv(
        "VERIFIER_CANDIDATE_LIMIT",
        "8",
    )
)

FINAL_DOCUMENT_LIMIT = int(
    os.getenv(
        "FINAL_DOCUMENT_LIMIT",
        "8",
    )
)

RELEVANCE_SCORE_THRESHOLD = float(
    os.getenv(
        "RELEVANCE_SCORE_THRESHOLD",
        "0.65",
    )
)

PARTIAL_RELEVANCE_SCORE_THRESHOLD = float(
    os.getenv(
        "PARTIAL_RELEVANCE_SCORE_THRESHOLD",
        "0.75",
    )
)

# =============================================================================
# DOCUMENT CONTENT
# =============================================================================

UZASADNIENIE_CHAR_LIMIT = int(
    os.getenv(
        "UZASADNIENIE_CHAR_LIMIT",
        "60000",
    )
)


# =============================================================================
# AGENT
# =============================================================================

MAX_CLARIFICATION_ROUNDS = int(
    os.getenv(
        "MAX_CLARIFICATION_ROUNDS",
        "3",
    )
)

MAX_SUBQUESTIONS = int(
    os.getenv(
        "MAX_SUBQUESTIONS",
        "4",
    )
)

# =============================================================================
# EVIDENCE PRESENTATION
# =============================================================================

EVIDENCE_EXCERPT_MAX_CHARS = int(
    os.getenv(
        "EVIDENCE_EXCERPT_MAX_CHARS",
        "700",
    )
)


# =============================================================================
# LOGGING
# =============================================================================

LOGS_DIR = Path(
    os.getenv(
        "LOGS_DIR",
        str(PROJECT_ROOT / "logs"),
    )
)

FULL_LOGS_ENABLED = (
    os.getenv(
        "FULL_LOGS_ENABLED",
        "1",
    )
    == "1"
)

# =============================================================================
# VERIFIER CONCURRENCY
# =============================================================================

VERIFIER_MAX_WORKERS = max(
    1,
    int(
        os.getenv(
            "VERIFIER_MAX_WORKERS",
            "4",
        )
    ),
)
