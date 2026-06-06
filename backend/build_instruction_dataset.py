# build_instruction_dataset.py
from datasets import load_dataset
import tiktoken
import random
import os

print("📥 Initializing Pure High-Density Instruction Dataset...")
enc = tiktoken.get_encoding("gpt2")
EOT_TOKEN = 50256
BLOCK_SIZE = 256

# Markers
human_prefix = "\nHuman: "
assistant_prefix = "\nAssistant: "

conversational_blocks = []

try:
    alpaca = load_dataset("tatsu-lab/alpaca", split="train")
    print("⚙️ Processing and uniform-padding QA data pairs...")
    
    for item in alpaca:
        instruction = item.get("instruction", "").strip()
        input_text = item.get("input", "").strip()
        output = item.get("output", "").strip()
        
        # Skip long contextual prompts or massive prose blocks
        if input_text or len(output.split()) > 60 or len(instruction.split()) > 20:
            continue
            
        if instruction and output:
            # Format the text template cleanly
            full_text = f"<|startoftext|>{human_prefix}{instruction}{assistant_prefix}{output}"
            tokens = enc.encode_ordinary(full_text)
            
            # Ensure it fits comfortably within our 256 window with room to spare
            if len(tokens) < (BLOCK_SIZE - 2):
                tokens.append(EOT_TOKEN) # Append real EOT cutoff
                
                # Dynamic uniform pad out to exactly 256 elements
                padding_needed = BLOCK_SIZE - len(tokens)
                tokens.extend([EOT_TOKEN] * padding_needed)
                
                conversational_blocks.append(tokens)
                
except Exception as e:
    print(f"❌ Error loading data: {e}")

print(f"✅ Processed {len(conversational_blocks):,} token-aligned sequences.")

# Scale up via repetitions to reach our 50MB training block footprint
random.shuffle(conversational_blocks)
final_token_stream = []
target_size_bytes = 52 * 1024 * 1024 # 52MB target
current_bytes = 0

print("⚖️ Packing binary array matrix...")
while current_bytes < target_size_bytes:
    for token_seq in conversational_blocks:
        final_token_stream.extend(token_seq)
        if len(final_token_stream) % 100000 == 0:
            current_bytes = len(final_token_stream) * 2 # 2 bytes per uint16 token
            if current_bytes >= target_size_bytes:
                break

import numpy as np
print("💾 Writing token matrix down to train_tokens.bin...")
np_tokens = np.array(final_token_stream, dtype=np.uint16)
np_tokens.tofile("train_tokens.bin")
print(f"🎉 Done! Finalized perfectly padded binary matrix file.")