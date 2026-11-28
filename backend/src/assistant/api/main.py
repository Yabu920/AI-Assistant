"""Uvicorn entry point. State is initialized only during application startup."""

from .app import create_app

app = create_app()
