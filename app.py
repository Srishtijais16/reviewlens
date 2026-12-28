"""Serve the local comparison desk and persist review decisions in SQLite."""
import base64
from contextlib import closing
from datetime import datetime, timezone
from io import BytesIO
import json
import os
import sqlite3

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel
from typing import Literal
from prepare import ROOT, DATA
from vision import compare, describe, sample

app = FastAPI(title="ReviewLens", version="2.0")
RESULTS = json.loads((ROOT/"research/results.json").read_text())
CASES = {
    "roadster": ("Roadster · second angle", 19, 19, 6),
    "lookalike": ("Similar toy cars", 3, 6, 6),
    "cup": ("Cup · quarter turn", 18, 18, 18),
}

def connect():
    DATA.mkdir(exist_ok=True)
    db = sqlite3.connect(os.environ.get("REVIEWLENS_DB",str(DATA/"reviews.sqlite3")))
    db.row_factory=sqlite3.Row
    db.execute("CREATE TABLE IF NOT EXISTS reviews (id INTEGER PRIMARY KEY, created TEXT, label TEXT, score REAL, hash_score REAL, suggested TEXT, decision TEXT, reference TEXT, photo TEXT)")
    return db

@app.middleware("http")
async def protect_local(request:Request, next_handler):
    from urllib.parse import urlsplit
    origin=request.headers.get("origin")
    if request.method=="POST" and origin and urlsplit(origin).netloc != request.headers.get("host"):
        return JSONResponse({"detail":"Use the local review desk."},status_code=403)
    return await next_handler(request)

def preview(raw):
    with Image.open(BytesIO(raw)) as image:
        clean=ImageOps.exif_transpose(image).convert("RGB")
        clean.thumbnail((360,360))
        out=BytesIO()
        clean.save(out,format="JPEG",quality=83)
    return "data:image/jpeg;base64,"+base64.b64encode(out.getvalue()).decode()

@app.get("/api/settings")
def settings():
    return dict(cases={k:v[0] for k,v in CASES.items()}, results=RESULTS)

@app.get("/api/examples/{case}/{side}")
def example(case:str,side:Literal["reference","photo"]):
    if case not in CASES:
        raise HTTPException(404,"Unknown example")
    _,a,b,view=CASES[case]
    try:
        return Response(sample(a,0) if side=="reference" else sample(b,view), media_type="image/png")
    except FileNotFoundError:
        raise HTTPException(503,"Run python prepare.py first.")

@app.post("/api/compare")
def assess(reference:UploadFile=File(...),photo:UploadFile=File(...),label:str=Form("Product review",max_length=120)):
    raws=[f.file.read(8_000_001) for f in (reference,photo)]
    if any(len(raw)>8_000_000 for raw in raws):
        raise HTTPException(413,"Each image must be under 8 MB.")
    try:
        descriptors=[describe(raw) for raw in raws]
        score,hash_score=compare(*descriptors)
        previews=[preview(raw) for raw in raws]
    except (UnidentifiedImageError,ValueError,Image.DecompressionBombError,OSError) as exc:
        if not (DATA/"dinov2.onnx").is_file():
            raise HTTPException(503,"Run python prepare.py first.") from None
        raise HTTPException(422,"Use valid JPEG, PNG or WebP images under 12 megapixels.") from None
    suggestion="Likely match" if score>=RESULTS["dinov2"]["threshold"] else "Needs review"
    with closing(connect()) as db, db:
        row=db.execute("INSERT INTO reviews(created,label,score,hash_score,suggested,reference,photo) VALUES(?,?,?,?,?,?,?)",
            (datetime.now(timezone.utc).isoformat(),label.strip() or "Product review",score,hash_score,suggestion,*previews))
        return dict(db.execute("SELECT * FROM reviews WHERE id=?",(row.lastrowid,)).fetchone())

@app.get("/api/history")
def history():
    with closing(connect()) as db:
        return [dict(r) for r in db.execute("SELECT id,created,label,score,suggested,decision FROM reviews ORDER BY id DESC LIMIT 100")]

@app.get("/api/reviews/{review_id}")
def review(review_id:int):
    with closing(connect()) as db:
        row=db.execute("SELECT * FROM reviews WHERE id=?",(review_id,)).fetchone()
        if not row:
            raise HTTPException(404,"Review not found")
        return dict(row)

class Decision(BaseModel):
    verdict:Literal["Confirmed match","Different product"]

@app.post("/api/reviews/{review_id}/decision")
def decide(review_id:int,body:Decision):
    with closing(connect()) as db, db:
        if db.execute("UPDATE reviews SET decision=? WHERE id=?",(body.verdict,review_id)).rowcount!=1:
            raise HTTPException(404,"Review not found")
    return {"decision":body.verdict}

@app.get("/paper")
def paper():
    return FileResponse(ROOT/"research/reviewlens-study.pdf")

app.mount("/", StaticFiles(directory=ROOT/"web",html=True),name="desk")
