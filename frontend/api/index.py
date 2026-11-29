"""Vercel Serverless Function entrypoint for FastAPI backend.
Vercel automatically detects api/index.py and maps requests to the exported ASGI 'app'.
"""

import sys
import os

# Add root directory and backend directory to Python path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CURRENT_DIR)
BACKEND_DIR = os.path.join(ROOT_DIR, "backend")

for path in [ROOT_DIR, BACKEND_DIR, CURRENT_DIR]:
    if path not in sys.path:
        sys.path.insert(0, path)

from backend.main import app

__all__ = ["app"]
