"""Development server with reload excludes for forecast cache writes."""

import sys

try:
    import aiosqlite  # noqa: F401
except ImportError:
    print(
        "Missing dependencies. Use the project virtual environment:\n"
        "  .\\venv\\Scripts\\python run_dev.py\n"
        "Or: .\\venv\\Scripts\\pip install -r requirements.txt"
    )
    sys.exit(1)

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        reload_excludes=[
            ".cache",
            ".cache/*",
            "**/.cache/**",
            "*.jsonl",
            "*.parquet",
            "**/model_registry.json",
        ],
    )
