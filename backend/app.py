# app.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch
import tiktoken
from model import GPTLanguageModel, block_size

app = FastAPI(title="StoryGPT API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

device = "cuda" if torch.cuda.is_available() else "cpu"

# 🌟 SETUP TOKENIZER
base_enc = tiktoken.get_encoding("gpt2")
enc = tiktoken.Encoding(
    name="scratch_model_sft",
    pat_str=base_enc._pat_str,
    mergeable_ranks=base_enc._mergeable_ranks,
    special_tokens={
        **base_enc._special_tokens,
        "<|startoftext|>": 50256,
        "<|endoftext|>": 50256
    }
)
vocab_size = enc.n_vocab

# Load model weights
model = GPTLanguageModel(vocab_size)
model.load_state_dict(torch.load("gpt_base_english.pt", map_location=device))
m = model.to(device)
m.eval()

total_params = sum(p.numel() for p in model.parameters())
print("==================================================")
print(f"🚀 NARRATIVE ENGINE INITIALIZED SUCCESSFULLY!")
print(f"📦 Total Model Parameters: {total_params:,}")
print("==================================================")

class ChatRequest(BaseModel):
    prompt: str
    temperature: float = 0.7 


@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest):
    try:
        if not request.prompt.strip():
            return {"response": ""}

        # 🌟 Clean up formatting: Match the dominant structure in conversational_stories.txt
        # If your dataset rows don't explicitly use the word "Input:", drop it here so weights trace smoothly!
        full_prompt = f"<|startoftext|>\nHuman: {request.prompt.strip()}\nAssistant:"
        
        encoded_prompt = enc.encode(full_prompt, allowed_special={"<|startoftext|>"})
        x = torch.tensor([encoded_prompt], dtype=torch.long, device=device)

        # 🌟 Loosen the generation constraints so the tokens can flow out naturally
        max_tokens_to_generate = 250 
        
        # Force a balanced, healthy testing temperature and lower top_k
        target_temperature = 0.8  
        strict_top_k = 50            

        with torch.no_grad():
            generated_tensor = m.generate(
                x,
                max_new_tokens=max_tokens_to_generate,
                temperature=target_temperature,
                repetition_penalty=1.25, # 🛡️ Turn this OFF (set to 1.0) temporarily to check raw baseline text flow
                top_k=strict_top_k
            )
            generated_tokens = generated_tensor[0].tolist()

        new_tokens = generated_tokens[len(encoded_prompt):]
        generated_story = enc.decode(new_tokens).strip()
        
        if "<|endoftext|>" in generated_story:
            generated_story = generated_story.split("<|endoftext|>")[0].strip()

        if not generated_story:
            generated_story = "The engine generated an empty sequence. Try adjusting the temperature parameters."

        return {"response": generated_story}

    except Exception as e:
        return {"error": str(e)}


if __name__ == "__main__":
    import uvicorn
    print("Launching Narrative Studio Server locally...")
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)