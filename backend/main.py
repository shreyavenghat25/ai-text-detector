from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from detector.features import stylometry_features
from detector.perplexity import get_scorer
from detector.classifier import get_classifier
from detector.explainer import explain
from detector.ensemble import combine

app = FastAPI(title="AI Detector")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeRequest(BaseModel):
    text: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    text = req.text.strip()
    if len(text.split()) < 20:
        raise HTTPException(400, "Provide at least 20 words for reliable analysis.")

    feats = stylometry_features(text)
    ppl = get_scorer().score(text)
    clf_out = get_classifier().predict(text)

    ensemble = combine(
        perplexity=ppl,
        feats=feats,
        classifier_ai_prob=clf_out["ai_prob"],
        classifier_loaded=clf_out["model_loaded"],
    )
    explanation = explain(feats, ppl, ensemble["ai_probability"])

    return {
        "ai_probability": round(ensemble["ai_probability"], 4),
        "human_probability": round(ensemble["human_probability"], 4),
        "confidence": round(ensemble["confidence"], 4),
        "perplexity": round(ppl, 2),
        "features": feats,
        "components": ensemble["components"],
        "explanation": explanation,
    }