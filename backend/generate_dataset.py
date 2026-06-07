# download_mega_stories.py
from datasets import load_dataset
import os

target_file = "conversational_stories.txt"
target_size_mb = 500.0  # 🔥 Set how big you want your final text file to be!

print(f"📥 Streaming high-quality stories down from Hugging Face...")
# Using streaming=True allows us to process gigabytes of data on the fly without running out of RAM
dataset = load_dataset("roneneldan/TinyStories", split="train", streaming=True)

print(f"💾 Writing continuous prose rows out to '{target_file}'...")
with open(target_file, "w", encoding="utf-8") as f:
    current_size_mb = 0.0
    count = 0
    
    for item in dataset:
        story_text = item.get("text", "").strip()
        
        if story_text:
            # Wrap each story in a sequence token boundary so the model learns narrative pacing
            f.write(f"<|startoftext|>\n{story_text}\n<|endoftext|>\n\n")
            count += 1
            
            # Periodically check file size
            if count % 2000 == 0:
                current_size_mb = os.path.getsize(target_file) / (1024 * 1024)
                print(f"▓▒░ Progress: {current_size_mb:.2f} MB compiled...")
                
                if current_size_mb >= target_size_mb:
                    break

final_size = os.path.getsize(target_file) / (1024 * 1024)
print(f"\n🎉 Success! Combined {count:,} unique stories into a single {final_size:.2f} MB raw file.")