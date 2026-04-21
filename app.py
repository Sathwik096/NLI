import os
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Configuration
MODEL_PATH = "./outputs/joint_wnli_indicbert/final"
BASE_MODEL = "ai4bharat/IndicBERTv2-MLM-only"
LABEL_NAMES = ["not_entailment", "entailment"]

app = FastAPI(title="NLI Inference API")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load Model and Tokenizer
print("Loading model...")
try:
    if os.path.exists(MODEL_PATH):
        print(f"Loading fine-tuned model from {MODEL_PATH}")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    else:
        print(f"Fine-tuned model not found at {MODEL_PATH}. Falling back to {BASE_MODEL}")
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=2)
    
    model.eval()
    if torch.cuda.is_available():
        model.to("cuda")
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    raise RuntimeError(f"Could not load model: {e}")

class NLIRequest(BaseModel):
    premise: str
    hypothesis: str

@app.post("/predict")
async def predict(request: NLIRequest):
    try:
        inputs = tokenizer(
            request.premise,
            request.hypothesis,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        )
        
        if torch.cuda.is_available():
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
            
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)
            prediction_idx = torch.argmax(probs, dim=-1).item()
            confidence = probs[0][prediction_idx].item()
            
        return {
            "prediction": LABEL_NAMES[prediction_idx],
            "confidence": round(confidence, 4),
            "label_idx": prediction_idx
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health():
    return {"status": "healthy"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
