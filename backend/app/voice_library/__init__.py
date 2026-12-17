"""Voice library: find, hear and add voices from datasets that allow commercial use (read by Indic-Mio)."""

from .catalog import CatalogError, Source, load_catalog
from .library import CACHE_LIMIT_MB, MIO_ID, LibraryError, VoiceLibrary, suggest_names

__all__ = ["CACHE_LIMIT_MB", "CatalogError", "LibraryError", "MIO_ID", "Source", "VoiceLibrary", "load_catalog",
           "suggest_names"]
