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
    temperature: float = 0.4
    top_k: int = 30 


@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest):
    try:
        user_input = request.prompt.strip()
        if not user_input:
            return {"response": ""}

        # Align with the training data layout
        full_prompt = f"<|endoftext|>\nPrompt: {user_input}\nStory:\n"
        encoded_prompt = enc.encode(full_prompt, allowed_special={"<|endoftext|>"})
        x = torch.tensor([encoded_prompt], dtype=torch.long, device=device)
        
        generated_tokens = []
        max_new_tokens = 200  
        min_required_tokens = 40  # Give it a safe 3-4 sentence minimum floor

        with torch.no_grad():
            for i in range(max_new_tokens):
                logits, _ = model(x)
                
                # 1. Extract the last token's logits and scale by temperature
                # Try 0.85 for a balanced structure, or 0.90 for high descriptive creativity
                next_token_logits = logits[:, -1, :] / request.temperature
                
                # 2. 🌟 SAFELY BAN THE STOP TOKEN UNTIL MINIMUM LENGTH IS MET
                # Instead of running Top-K first, we actively force the stop token 
                # to a terrible score so it's naturally filtered out.
                if len(generated_tokens) < min_required_tokens:
                    next_token_logits[0, 50256] = -1e9  # Severe penalty, but avoids NaN breaks
                
                # 3. 🛡️ CRITICAL TOP-K GUARDRAILS:
                # We extract the top 50 values safely
                top_k = min(50, next_token_logits.size(-1))
                v, _ = torch.topk(next_token_logits, top_k)
                
                # Find the value threshold of the 50th token
                threshold = v[:, [-1]]
                
                # Apply the mask safely
                next_token_logits[next_token_logits < threshold] = -float('Inf')
                
                # 4. Turn scores into clean probability percentages
                probs = torch.nn.functional.softmax(next_token_logits, dim=-1)
                
                # 5. Multinomial random sampling based on your percentages
                next_token = torch.multinomial(probs, num_samples=1)
                token_id = next_token.item()
                
                # Break instantly if it predicts EOT and it's allowed to stop
                if token_id == 50256:
                    break
                    
                generated_tokens.append(token_id)
                x = torch.cat((x, next_token), dim=1)
                
                # 🛑 COMPACT STOP MECHANISM: 
                # Once it passes 100 tokens, allow it to exit cleanly at any period, exclamation, or question mark
                if len(generated_tokens) >= 100 and token_id in {13, 0, 30}: # . ! ?
                    break

        # Decode tokens back to readable text string
        story_output = enc.decode(generated_tokens).strip()
        
        # 🛡️ THE PRODUCTION STRIP FILTERS:
        # Erase any dataset repetitions or formatting artifacts that bled through the edges
        for trigger in ["Once upon a time", "Once upon a time,", "One day,", "The end.", "\n\n"]:
            if trigger in story_output:
                story_output = story_output.split(trigger)[0].strip()
                
        # Final punctuation sweep to make sure it looks like a clean story block
        if not story_output.endswith(('.', '!', '"', '”', '?')):
            last_period = max(story_output.rfind('.'), story_output.rfind('!'), story_output.rfind('?'))
            if last_period != -1:
                story_output = story_output[:last_period + 1]

        # 🚨 FINAL RECOVERY SAFETY NET:
        # If everything somehow got stripped or filtered into an empty string,
        # return a fallback to let you know the model generated data but filters were too tight
        if not story_output:
            return {"response": enc.decode(generated_tokens).strip()[:150] + "..."}

        return {"response": story_output}

    except Exception as e:
        print(f"❌ Backend Generation Error: {str(e)}")
        return {"response": f"Server processing error: {str(e)}"}


if __name__ == "__main__":
    import uvicorn
    print("Launching Narrative Studio Server locally...")
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)