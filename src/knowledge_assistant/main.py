"""ASGI entry point. Application composition belongs to api.app."""

import logging

from .api.app import create_app

# Uvicorn configures its own loggers. Enable strategy events without verbose SDK logs.
logging.basicConfig()
logging.getLogger("knowledge_assistant.application.services.retrieval_routing").setLevel(
    logging.INFO
)

app = create_app()
