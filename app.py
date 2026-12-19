"""Standalone FastAPI server for the Scalpel v2 X-Ray demo.

Usage:
    python app.py                      # http://127.0.0.1:8787/scalpel
    PORT=9000 python app.py
"""
from __future__ import annotations

import os

import uvicorn
from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from scalpel.scalpel_backend import attach_scalpel

app = FastAPI(title="Scalpel v2 · 86K Envelope + Carve + Router", version="2.0")
attach_scalpel(app)


@app.get("/")
def root():
    return RedirectResponse("/scalpel")


if __name__ == "__main__":
    uvicorn.run(app, host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8787")))
