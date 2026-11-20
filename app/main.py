"""er2pg web server.

Run:  uvicorn app.main:app --reload
Open: http://localhost:8000
"""
from __future__ import annotations

import json
import mimetypes
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import vision
from .compiler import compile_model
from .mermaid import to_mermaid
from .schema import ERModel

# Windows sometimes maps .js to text/plain in the registry, which stops browsers loading modules.
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("application/wasm", ".wasm")

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

app = FastAPI(title="er2pg", description="Hand-drawn ER diagram to PostgreSQL")

MAX_UPLOAD = 15 * 1024 * 1024


class CompileRequest(BaseModel):
    model: ERModel
    drop_existing: bool = False
    fk_indexes: bool = True


def build(model: ERModel, drop_existing: bool = False, fk_indexes: bool = True) -> dict:
    result = compile_model(model, drop_existing, fk_indexes)
    return {
        "model": model.model_dump(),
        "sql": result.sql,
        "mermaid": to_mermaid(model),
        "warnings": result.warnings,
        "table_count": len(result.tables),
    }


@app.get("/api/health")
def health():
    return {"provider": vision.provider()}


@app.post("/api/extract")
async def extract(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "Image is larger than 15 MB.")
    try:
        model, provider = await vision.extract(data)
    except vision.VisionError as e:
        raise HTTPException(422, str(e))
    return {**build(model), "provider": provider}


@app.post("/api/compile")
def compile_endpoint(req: CompileRequest):
    return build(req.model, req.drop_existing, req.fk_indexes)


@app.get("/api/sample")
def sample():
    model = ERModel.model_validate(json.loads((ROOT / "samples" / "company.json").read_text(encoding="utf-8")))
    return {**build(model), "provider": "sample"}


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
app.mount("/samples", StaticFiles(directory=ROOT / "samples"), name="samples")
