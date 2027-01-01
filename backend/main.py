import os
from io import BytesIO
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from .zoom_agent import run_zoom_agent
from .recognition import extract_graph
from .physics import verify_circuit
from .explanation import generate_explanation

app = FastAPI(title="Agentic Circuit Tutor API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health():
    return {"status": "ok", "service": "agentic-circuit-tutor"}

@app.post("/analyze")
async def analyze_circuit(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file.")

    raw = await file.read()
    if len(raw) > 12 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image too large. Maximum size is 12 MB.")

    try:
        image = Image.open(BytesIO(raw)).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Could not read this image.")

    max_regions = int(os.getenv("MAX_ZOOM_REGIONS", "3"))
    try:
        inspection, zooms = run_zoom_agent(image, max_regions=max_regions)
        graph = extract_graph(image, zooms)
        verification = verify_circuit(graph)
        explanation = generate_explanation(graph, verification)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    warnings = []
    if not zooms:
        warnings.append("No zoom regions were selected. The initial image inspection may have been sufficient, or the model may have missed ambiguity.")
    if verification.get("status") != "verified_with_assumptions":
        warnings.append("Treat the circuit conclusion cautiously; inspect the graph and verification warnings.")

    return {
        "status": verification.get("status", "unknown"),
        "inspection": inspection,
        "zooms": zooms,
        "circuit_graph": graph,
        "verification": verification,
        "explanation": explanation,
        "warnings": warnings
    }
