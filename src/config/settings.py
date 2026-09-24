"""Minimal settings for the graph-construction prototype.

Ported down from ``DrugDiseasePrevImpl/src/config/settings.py`` -- keeps only
the knobs this repo's data clients actually need. Most clients used for graph
construction (PubChem, ChEMBL, OpenTargets, DGIdb, Reactome, PharmGKB) hit
free/public endpoints; DisGeNET is the first source here that requires an API
key (``DISGENET_API_KEY``), and NCBI E-utilities (used to resolve gene
symbols to NCBI Gene IDs ahead of the DisGeNET call) asks for a contact email
(``ENTREZ_EMAIL``) per NCBI's usage guidelines.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application-wide configuration."""

    model_config = SettingsConfigDict(
        env_file=str(_PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    reactome_download_base: str = "https://reactome.org/download/current"
    reactome_cache_dir: str = "data/reactome"

    http_timeout_seconds: float = Field(default=20.0)

    entrez_email: str = ""
    disgenet_api_key: str = ""

    neo4j_uri: str = ""
    neo4j_username: str = ""
    neo4j_password: str = ""
    neo4j_database: str = "neo4j"
