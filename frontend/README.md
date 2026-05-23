# AI Text Detector

A web application that estimates whether text was AI-generated or human-written, combining multiple signals into a single verdict with transparent reasoning.

## Features

- Paste text or upload `.txt`, `.docx`, or `.pdf` documents
- AI vs human probability with a confidence score
- Plain-language explanation of why the verdict was reached
- Component breakdown showing each signal's contribution
- Raw stylometric feature inspection

## How it works

The detector combines three independent signals:

1. **GPT-2 perplexity** — measures how predictable the text is. Lower perplexity suggests AI generation.
2. **Burstiness** — measures variance in sentence length. Humans burst (short, short, long, short); AI tends to be uniform.
3. **Gradient Boosting Classifier** — trained on 2000 human-vs-ChatGPT pairs from the HC3 dataset (ROC-AUC 0.92 on the held-out test set).

A weighted ensemble combines them into a final score, and a rule-based explainer translates the underlying measurements into readable bullets.

## Tech Stack

- **Backend:** FastAPI, PyTorch, scikit-learn, transformers, NLTK, python-docx, pypdf
- **Frontend:** React, Vite, Tailwind CSS, Axios

## Setup

### Backend

```bash
cd backend
python -m venv venv
source venv/bin/activate
pip install -r ../requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"

# Build training dataset (downloads HC3 from HuggingFace)
cd data && python build_dataset.py && cd ..

# Train classifier
python detector/train_classifier.py

# Run API
uvicorn main:app --reload --port 8000
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Then open http://localhost:5173.

## Limitations

- Classifier trained on Q&A-style HC3 data; essay-style text gets noisier outputs (perplexity and burstiness compensate in the ensemble).
- Scanned image-based PDFs cannot be read (no OCR).
- Like all stylometric detectors, paraphrasing or hand-editing can defeat the model.