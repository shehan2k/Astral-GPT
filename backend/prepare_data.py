# prepare_data.py
import numpy as np
import tiktoken
import re

# 1. Setup exact tokenizer match
base_enc = tiktoken.get_encoding("gpt2")
enc = tiktoken.Encoding(
    name="scratch_model_sft",
    pat_str=base_enc._pat_str,
    mergeable_ranks=base_enc._mergeable_ranks,
    special_tokens={
        **base_enc._special_tokens,
        "<|startoftext| warm>": 50256,
        "<|endoftext|>": 50256
    }
)

EOT_TOKEN = 50256

print("📖 Reading the massive dataset...")
with open("conversational_stories.txt", "r", encoding="utf-8") as f:
    content = f.read()

# Split out entries safely
chunks = content.split("<|endoftext|>")
all_tokens = []

print("⚡ Tokenizing and packing bytes directly into an integer array...")
for chunk in chunks:
    chunk = chunk.strip()
    if not chunk or "selectedRelevantSnippets" in chunk:
        continue
        
    # Standardize to our clean 2-attribute layout
    chunk = chunk.replace("<|startoftext|>", "").strip()
    
    # Merge any lingering Input fields into the Human prompt safely
    if "Human:" in chunk and "Assistant:" in chunk:
        parts = chunk.split("Assistant:")
        human_part = parts[0].replace("Human:", "").strip()
        assistant_part = parts[1].strip()
        human_part = re.sub(r"Input:\s*$", "", human_part).strip()
        human_part = re.sub(r"\n\s*Input:\s*\n", "\n", human_part).strip()
        
        full_block = f"<|startoftext|>\nHuman: {human_part}\nAssistant: {assistant_part}\n<|endoftext|>\n"
    else:
        full_block = f"<|startoftext|>\n{chunk}\n<|endoftext|>\n"
        
    # Append tokens to our master list
    all_tokens.extend(enc.encode(full_block, allowed_special={"<|startoftext|>", "<|endoftext|>"}))

# 2. Export straight out to a massive high-speed binary array
print(f"💾 Saving {len(all_tokens):,} total processed tokens to disk...")
token_array = np.array(all_tokens, dtype=np.uint16)
token_array.tofile("train_tokens.bin")
print("🎉 Success! Your 50MB file is now a lightning-fast 'train_tokens.bin' matrix.")