"""FastAPI application entry point."""

from fastapi import FastAPI

app = FastAPI(
    title="Company Knowledge Base Assistant",
    description="A learning project for a source-grounded document assistant.",
    version="0.1.0",
)


@app.get("/health", tags=["health"])
def health_check() -> dict[str, str]:
    """Report that the API process is responding."""
    return {"status": "ok"}
