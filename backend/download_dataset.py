from datasets import load_dataset

# Example: Loading a clean, structured subset of text
dataset = load_dataset("roneneldan/TinyStories", split="train")

# Save a raw 50MB to 100MB chunk as your general_english.txt
with open("general_english.txt", "w", encoding="utf-8") as f:
    for i in range(80000):  # Adjust row count based on desired file size
        f.write(dataset[i]["text"] + "\n")
print("general_english.txt created successfully!")