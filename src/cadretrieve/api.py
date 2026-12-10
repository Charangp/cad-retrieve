"""Small REST API: an engineer's tool or a CAD plugin can call it."""
from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

from .geometry import load_mesh
from .pipeline import SearchIndex


def create_app(data_dir="data", backend="pretrained", model_path=None) -> FastAPI:
    model_path = model_path or f"models/model_{backend}.pt"
    index = SearchIndex(Path(data_dir), backend, Path(model_path))
    app = FastAPI(title="CADRetrieve", description="Find similar CAD parts by text or by uploading a part")

    @app.get("/health")
    def health():
        return {"status": "ok", "parts": len(index.ids), "backend": backend}

    @app.get("/search/text")
    def search_text(q: str, k: int = 5):
        return {"query": q, "results": index.by_text(q, k)}

    @app.post("/search/part")
    async def search_part(file: UploadFile = File(...), k: int = 5):
        suffix = Path(file.filename or "part.stl").suffix.lower()
        with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
            tmp.write(await file.read())
            tmp.flush()
            try:
                mesh = load_mesh(tmp.name)
            except Exception as e:
                raise HTTPException(400, f"could not read mesh: {e}") from e
        return {"filename": file.filename, "results": index.by_mesh(mesh, k)}

    return app
