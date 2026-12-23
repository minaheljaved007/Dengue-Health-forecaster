"""WSGI entrypoint for Gunicorn and PythonAnywhere."""
import os
import sys

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from app import app  # noqa: E402

# PythonAnywhere's WSGI server expects this conventional callable name.
application = app

if __name__ == "__main__":
    app.run()
