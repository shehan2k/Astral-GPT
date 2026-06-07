import os
import numpy as np
import tiktoken

input_file = "conversational_stories.txt"
train_output_file = "train_tokens.bin"
val_output_file = "val_tokens.bin"

enc = tiktoken.get_encoding("gpt2")
eot_token = 50256  # Native <|endoftext|>

print("📖 Reading raw text corpus...")
with open(input_file, "r", encoding="utf-8") as f:
    raw_content = f.read()

# Normalize variations to make splitting completely bulletproof
raw_content = raw_content.replace("Prompt:", "<SPLIT>Prompt:")
chunks = raw_content.split("<SPLIT>")

all_tokens = []
processed_count = 0

print("⚡ Extracting and packing text sequences safely...")
for chunk in chunks:
    chunk = chunk.strip()
    if not chunk or "Story:" not in chunk:
        continue
    
    try:
        # Isolate the prompt and story cleanly regardless of newline structures
        parts = chunk.split("Story:")
        prompt_segment = parts[0].replace("Prompt:", "").strip()
        story_segment = parts[1].strip()
        
        if not prompt_segment or not story_segment:
            continue
            
        # Reconstruct into a tight, universally readable sequence block
        formatted_block = f"<|endoftext|>\nPrompt: {prompt_segment}\nStory:\n{story_segment}\n"
        
        # Turn into tokens and append to the continuous stream
        tokens = enc.encode(formatted_block, allowed_special={"<|endoftext|>"})
        all_tokens.extend(tokens)
        processed_count += 1
        
    except Exception:
        continue

# Convert to numpy binary matrix array
token_matrix = np.array(all_tokens, dtype=np.uint16)
print(f"\n✅ Done! Successfully saved {processed_count:,} stories.")
print(f"📊 New array length: {len(token_matrix):,} tokens.")

# Split 90/10
split_idx = int(len(token_matrix) * 0.9)
train_data = token_matrix[:split_idx]
val_data = token_matrix[split_idx:]

print(f"💾 Saving train file ({train_data.nbytes / (1024*1024):.2f} MB)...")
train_data.tofile(train_output_file)

print(f"💾 Saving val file ({val_data.nbytes / (1024*1024):.2f} MB)...")
val_data.tofile(val_output_file)