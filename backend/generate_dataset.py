# build_50mb_dataset.py
from datasets import load_dataset
import random
import re
import os

print("📥 Initializing Hugging Face Pure English Data Pipeline...")

conversational_blocks = []

# 1. Pull down Alpaca (Strict English Instruction Dataset)
print("Pulling primary English instruction data from tatsu-lab/alpaca...")
try:
    alpaca = load_dataset("tatsu-lab/alpaca", split="train")
    
    print("⚙️  Parsing and formatting English sequences...")
    for item in alpaca:
        instruction = item.get("instruction", "").strip()
        input_text = item.get("input", "").strip()
        output = item.get("output", "").strip()
        
        # Combine instruction and input cleanly if input context exists
        if input_text:
            prompt = f"{instruction}\nContext: {input_text}"
        else:
            prompt = instruction
            
        if prompt and output:
            # Enforce your exact formatting rules
            block = f"<|startoftext|>\nHuman: {prompt}\nAssistant: {output}\n<|endoftext|>\n"
            conversational_blocks.append(block)
            
except Exception as e:
    print(f"❌ Failed to load Alpaca dataset: {e}")

print(f"✅ Extracted {len(conversational_blocks):,} pure English conversational blocks.")

# 2. Gather your original local narrative creative blocks
story_blocks = []
try:
    print("⚓ Gathering story anchor elements from local file...")
    with open("conversational_stories.txt", "r", encoding="utf-8") as f:
        content = f.read()
        raw_chunks = content.split("<|endoftext|>")
        
        for chunk in raw_chunks:
            chunk = chunk.strip()
            if not chunk:
                continue
            
            chunk = chunk.replace("<|startoftext|>", "").strip()
            
            # Formally clean local history anchors
            if "Human:" in chunk and "Assistant:" in chunk:
                parts = chunk.split("Assistant:")
                h_part = parts[0].replace("Human:", "").strip()
                a_part = parts[1].strip()
                clean_block = f"<|startoftext|>\nHuman: {h_part}\nAssistant: {a_part}\n<|endoftext|>\n"
            else:
                clean_block = f"<|startoftext|>\n{chunk}\n<|endoftext|>\n"
                
            story_blocks.append(clean_block)
            
    print(f"✅ Found {len(story_blocks)} core creative narrative anchor blocks.")
except FileNotFoundError:
    print("⚠️  'conversational_stories.txt' not found to use as an anchor. Proceeding with pure instruction rows.")

# 3. Scale text elements up to match target size requirements
print("⚖️  Compiling dataset distribution matrix...")

# Shuffle structural entries
random.shuffle(conversational_blocks)

# We will cycle through the pure English blocks until we comfortably fill a target volume on disk
final_pool = []
target_file_size_mb = 52.0  # target slightly above 50MB
current_estimated_mb = 0.0

# Mix story anchors in first if they exist
if story_blocks:
    final_pool.extend(story_blocks)

# Continuously pack the text matrix array until it meets your exact size specifications
while current_estimated_mb < target_file_size_mb:
    for block in conversational_blocks:
        final_pool.append(block)
        # Approximate size checking on the fly (1 character ~ 1 byte in UTF-8)
        if len(final_pool) % 5000 == 0:
            total_chars = sum(len(b) for b in final_pool)
            current_estimated_mb = total_chars / (1024 * 1024)
            if current_estimated_mb >= target_file_size_mb:
                break

# Final shuffle to mix cloned variations up uniformly
random.shuffle(final_pool)

# 4. Save file down to disk
output_filename = "conversational_stories.txt"
print(f"💾 Saving clean text array block out to '{output_filename}'...")

with open(output_filename, "w", encoding="utf-8") as out_f:
    for block in final_pool:
        out_f.write(block)

actual_size_mb = os.path.getsize(output_filename) / (1024 * 1024)
print(f"\n🎉 Success! Pure English text dataset compiled.")
print(f"📊 Final File Volume: {actual_size_mb:.2f} MB ({len(final_pool):,} structured text sequences).")