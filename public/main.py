
import os
import torch

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

app = FastAPI(title="XEVORA AI")

BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
ADAPTER = "XEVORAAI/xevora-roblox-ai"

tokenizer = None
model = None


def load_ai():
    global tokenizer, model

    if model is not None:
        return

    print("Chargement de XEVORA AI...")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto"
    )

    model = PeftModel.from_pretrained(base, ADAPTER)
    model.eval()

    print("XEVORA AI est prête !")


class ChatRequest(BaseModel):
    message: str


@app.get("/api/health")
def health():
    return {
        "status": "online",
        "name": "XEVORA AI",
        "model_loaded": model is not None
    }


@app.post("/api/chat")
def chat(request: ChatRequest):
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message vide")

    try:
        load_ai()

        messages = [
            {
                "role": "system",
                "content": "Tu es XEVORA AI, une intelligence artificielle qui répond en français et aide notamment à développer des jeux Roblox."
            },
            {
                "role": "user",
                "content": request.message
            }
        ]

        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=500,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )

        answer = tokenizer.decode(
            output[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        )

        return {"response": answer}

    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


if os.path.isdir("public"):
    app.mount(
        "/",
        StaticFiles(directory="public", html=True),
        name="public"
    )
