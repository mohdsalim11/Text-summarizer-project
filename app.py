from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import torch
import re
import time

app = FastAPI(
    title="Text Summarizer App",
    description="Text Summarization using Fine-tuned T5",
    version="1.0"
)

# ==========================
# CORS
# ==========================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================
# 🔥 LOAD MODEL FROM HUGGING FACE
# ==========================
MODEL_NAME = "mohdsalim11/text-summarizer"   # 👈 CHANGE THIS

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

# ==========================
# Device
# ==========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model.to(device)
model.eval()

torch.set_grad_enabled(False)

print(f"✅ Model loaded on {device}")

# ==========================
# Templates
# ==========================
templates = Jinja2Templates(directory="templates")

# ==========================
# Input Schema
# ==========================
class DialogueInput(BaseModel):
    dialogue: str

# ==========================
# Cleaning
# ==========================
def clean_data(text: str):
    text = re.sub(r"\r\n", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    return text.strip().lower()

# ==========================
# Summarizer
# ==========================
def summarize_dialogue(dialogue: str):

    dialogue = clean_data(dialogue)

    inputs = tokenizer(
        dialogue,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=512
    ).to(device)

    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=150,
            num_beams=4,
            early_stopping=True
        )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# ==========================
# Health Check
# ==========================
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "device": str(device)
    }

# ==========================
# API
# ==========================
@app.post("/summarize/")
async def summarize(dialogue_input: DialogueInput):

    start = time.time()

    summary = summarize_dialogue(dialogue_input.dialogue)

    return {
        "summary": summary,
        "processing_time": round(time.time() - start, 2)
    }

# ==========================
# UI
# ==========================
# @app.get("/", response_class=HTMLResponse)
# async def home(request: Request):
#     return templates.TemplateResponse("index.html", {"request": request})

# @app.get("/")
# def home():
#     return {"message": "Server is working"}

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html"
    )