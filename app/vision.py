"""Photo of an ER diagram -> ERModel, using a vision model.

Two providers are supported through plain HTTPS calls (no SDKs to install):
  - Gemini     (GEMINI_API_KEY)     has a free tier, good for a hackathon
  - Anthropic  (ANTHROPIC_API_KEY)

The model is asked only to transcribe what is drawn. It never writes SQL.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re

import httpx
from PIL import Image, ImageOps

from .schema import ERModel

PROMPT = """You are reading a photo of a hand-drawn Entity-Relationship diagram. Transcribe it into JSON. Do not design or improve the schema: record only what is drawn.

How to read the notation
Chen notation:
- rectangle = entity; double rectangle = weak entity
- oval = attribute; underlined text = primary key; dashed underline = partial key of a weak entity
- double oval = multivalued attribute; dashed oval = derived attribute
- an oval with smaller ovals hanging off it = composite attribute (list the small ovals as components)
- diamond = relationship; double diamond = identifying relationship of a weak entity
- ovals attached to a diamond are attributes of the relationship
- double line between entity and diamond = total participation; single line = partial
- 1, N, M written near a line give the cardinality
Crow's foot notation:
- boxes list attributes; PK marks the key; ignore FK columns (they are implied by the relationship lines)
- a crow's foot (three prongs) at an end means "many" at that end; a single bar means "one"
- a bar next to the entity means mandatory (total); a circle means optional (partial)

Cardinality convention for the JSON (read this carefully)
For each participant, "cardinality" answers: how many instances of THIS entity can be linked to ONE instance of the entity at the other end?
Example: a DEPARTMENT has many EMPLOYEEs and each EMPLOYEE works in one DEPARTMENT. Then DEPARTMENT has cardinality "one" and EMPLOYEE has cardinality "many". In Chen notation this is the label written next to that entity's line (1 next to DEPARTMENT, N next to EMPLOYEE). If the diagram uses (min,max) pairs, convert them to this convention.
"participation" is "total" if every instance of THIS entity must take part in the relationship, otherwise "partial".

Output
Return one JSON object and nothing else:
{
  "entities": [
    {"name": "...", "weak": false,
     "attributes": [
       {"name": "...", "type": null, "primary_key": false, "partial_key": false, "unique": false,
        "nullable": true, "multivalued": false, "derived": false, "components": []}
     ]}
  ],
  "relationships": [
    {"name": "...", "identifying": false,
     "participants": [
       {"entity": "...", "cardinality": "one", "participation": "partial", "role": null},
       {"entity": "...", "cardinality": "many", "participation": "total", "role": null}
     ],
     "attributes": []}
  ],
  "notes": ["..."]
}

Rules
- Copy names as written. Use the exact same entity name in "entities" and in "participants".
- "type" is null unless a data type is actually written next to the attribute.
- "nullable" is false only if the diagram says NOT NULL or similar.
- A relationship of an entity with itself has the same entity twice in "participants"; put any role labels in "role".
- A diamond joined to three or more entities is one relationship with three or more participants.
- If a cardinality is not marked, use "many" and say so in "notes".
- Put anything you could not read confidently, or had to guess, in "notes" as short plain sentences. If the image is not an ER diagram, return empty lists and explain in "notes".
"""

GEMINI_FALLBACKS = ["gemini-3.6-flash", "gemini-3.8-flash", "gemini-3.5-flash", "gemini-2.5-flash"]
ANTHROPIC_DEFAULT = "claude-sonnet-5-5"


class VisionError(Exception):
    pass


def provider() -> str | None:
    wanted = os.getenv("VISION_PROVIDER", "").lower()
    if wanted in {"gemini", "anthropic"}:
        return wanted
    if os.getenv("GEMINI_API_KEY"):
        return "gemini"
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    return None


def prepare_image(data: bytes, max_side: int = 2000) -> bytes:
    """Fix phone rotation, shrink big photos, re-encode as JPEG."""
    try:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img).convert("RGB")
    except Exception as e:
        raise VisionError("That file could not be opened as an image. Use a JPG or PNG.") from e
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    return buf.getvalue()


def parse_json(text: str) -> ERModel:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        raise VisionError("The vision model did not return JSON. Try again or use a clearer photo.")
    try:
        return ERModel.model_validate(json.loads(text[start:end + 1]))
    except Exception as e:
        raise VisionError(f"The vision model returned JSON I could not use: {e}") from e


async def _gemini(image_b64: str) -> str:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise VisionError("GEMINI_API_KEY is not set.")
    chosen = os.getenv("GEMINI_MODEL")
    models = [chosen] if chosen else GEMINI_FALLBACKS
    body = {
        "contents": [{"parts": [{"inline_data": {"mime_type": "image/jpeg", "data": image_b64}}, {"text": PROMPT}]}],
        "generationConfig": {"temperature": 0, "responseMimeType": "application/json"},
    }
    last = ""
    async with httpx.AsyncClient(timeout=120) as client:
        for model in models:
            r = await client.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                headers={"x-goog-api-key": key}, json=body)
            if r.status_code == 404:          # model name retired or not available: try the next one
                last = f"model '{model}' not found"
                continue
            if r.status_code != 200:
                raise VisionError(f"Gemini returned {r.status_code}: {r.text[:300]}")
            try:
                parts = r.json()["candidates"][0]["content"]["parts"]
                return "".join(p.get("text", "") for p in parts if not p.get("thought"))
            except (KeyError, IndexError) as e:
                raise VisionError(f"Gemini gave an empty answer: {r.text[:300]}") from e
    raise VisionError(f"Gemini: {last}. Set GEMINI_MODEL in .env to a current model name.")


async def _anthropic(image_b64: str) -> str:
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise VisionError("ANTHROPIC_API_KEY is not set.")
    body = {
        "model": os.getenv("ANTHROPIC_MODEL", ANTHROPIC_DEFAULT),
        "max_tokens": 8000,
        "messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": image_b64}},
            {"type": "text", "text": PROMPT},
        ]}],
    }
    async with httpx.AsyncClient(timeout=120) as client:
        r = await client.post("https://api.anthropic.com/v1/messages", json=body,
                              headers={"x-api-key": key, "anthropic-version": "2023-06-01"})
    if r.status_code != 200:
        raise VisionError(f"Anthropic returned {r.status_code}: {r.text[:300]}")
    return "".join(b.get("text", "") for b in r.json().get("content", []) if b.get("type") == "text")


async def extract(image_bytes: bytes) -> tuple[ERModel, str]:
    p = provider()
    if p is None:
        raise VisionError("No API key configured. Put GEMINI_API_KEY or ANTHROPIC_API_KEY in .env, or use the sample diagram.")
    b64 = base64.b64encode(prepare_image(image_bytes)).decode()
    try:
        text = await (_gemini(b64) if p == "gemini" else _anthropic(b64))
    except httpx.HTTPError as e:
        raise VisionError(f"Could not reach the {p} API: {e}") from e
    return parse_json(text), p
