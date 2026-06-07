# build_instruction_dataset.py
from datasets import load_dataset
import os

target_file = "conversational_stories.txt"
target_size_mb = 500.0  

print(f"📥 Connecting to Hugging Face and streaming TinyStories splits...")
# Load both train and validation splits to maximize our data pool
train_dataset = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
val_dataset = load_dataset("roneneldan/TinyStories", split="validation", streaming=True)

# Combine them into a single stream iterator
from itertools import chain
full_stream = chain(train_dataset, val_dataset)

print(f"⚙️ Compiling and formatting prompt-conditioned matrix blocks...")
with open(target_file, "w", encoding="utf-8") as f:
    current_size_mb = 0.0
    count = 0
    
    for item in full_stream:
        text = item.get("text", "").strip()
        words = text.split()
        
        # 🌟 SLIGHTLY WIDENED FILTER: Allows more stories while remaining perfectly 
        # safe for your 256 token block size limits
        if len(words) < 30 or len(words) > 180:
            continue
            
        # Synthesize a clean, direct instruction prompt using the opening phrase
        prompt = f"Write a short story starting with: {' '.join(words[:5])}..."
        
        # Wrap everything in our rigid structural boundary layout
        formatted_block = f"<|startoftext|>\nPrompt: {prompt}\nStory:\n{text}\n<|endoftext|>\n\n"
        
        f.write(formatted_block)
        count += 1
        
        # Print progress logs every 5,000 blocks
        if count % 5000 == 0:
            current_size_mb = os.path.getsize(target_file) / (1024 * 1024)
            print(f"▓▒░ Progress: {current_size_mb:.2f} MB written ({count:,} stories)...")
            
            if current_size_mb >= target_size_mb:
                break

final_size = os.path.getsize(target_file) / (1024 * 1024)
print(f"\n🎉 Success! Combined {count:,} prompt-conditioned stories into a single {final_size:.2f} MB file.")