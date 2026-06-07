# train.py
import random
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import tiktoken
import numpy as np
from model import GPTLanguageModel, block_size, n_embd, n_head, n_layer

# 🚀 PARAMETERS OPTIMIZED FOR THE 50MB STREAMING DATASET
batch_size = 4            # 📉 Keeps physical VRAM footprint low to comfortably fit 8GB VRAM
accumulation_steps = 16    # 🚀 8 micro-steps * batch of 4 = Stable simulated batch size of 32
max_iters = 5000          # 🎯 Scaled up for the massive token pool; prevents underfitting broad data
eval_interval = 250
learning_rate = 2e-4      # 🛡️ Highly conservative learning rate to preserve core base English rules
device = "cuda" if torch.cuda.is_available() else "cpu"
eval_iters = 50

torch.manual_seed(1337)

# Setup encoder with explicit special SFT boundaries for your scratch model
enc = tiktoken.get_encoding("gpt2")
vocab_size = 50257

# --- [HIGH-SPEED BINARY STREAMING DATA PIPELINE] ---
print("🚀 Memory-mapping 'train_tokens.bin' into streaming system arrays...")
try:
    # Directly point to the binary file on disk without loading any text into RAM
    data_matrix = np.memmap("train_tokens.bin", dtype=np.uint16, mode="r")
except FileNotFoundError:
    raise FileNotFoundError("❌ 'train_tokens.bin' not found! Please run your 'prepare_data.py' compiler script first.")

# Balanced 90/10 Train/Validation Split on raw tokens
split_idx = int(len(data_matrix) * 0.9)
train_data = data_matrix[:split_idx]
val_data = data_matrix[split_idx:]

print(f"Streaming Matrices initialized: {len(train_data):,} training tokens, {len(val_data):,} validation tokens.")

# Target tokens for the dynamic assistant isolation mask
story_marker_tokens = enc.encode_ordinary("\nStory:\n")
marker_len = len(story_marker_tokens)

# --- [DYNAMIC MASKED STREAMING VECTOR SAMPLING] ---
# Updated get_batch in train.py for fixed-block binary arrays
def get_batch(split):
    # Select the dense, fully loaded training or validation binary stream
    data = train_data if split == 'train' else val_data
    
    # Pick random starting indices across your new large token array
    ix = torch.randint(len(data) - block_size, (batch_size,))
    
    # Stack the sequences into tensors (uint16 from disk -> int64 for PyTorch)
    x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i+1:i+block_size+1]).astype(np.int64)) for i in ix])
    
    # Move to GPU (CUDA) or CPU
    x, y = x.to(device), y.to(device)
    
    return x, y


@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()  # Switch model to evaluation mode
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            # 🌟 FIX: Unpack ONLY X and Y (Remove ', mask')
            X, Y = get_batch(split)
            
            with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()  # Switch model back to training mode
    return out


# Initialize Architecture Blueprint
model = GPTLanguageModel(vocab_size)
m = model.to(device)

# =====================================================================
# LOAD PRE-TRAINED ENGLISH RULES (500MB BASE CHECKPOINT)
# =====================================================================
print("Loading base structural language rules from gpt_base_english.pt...")
m.load_state_dict(torch.load("gpt_base_english.pt", map_location=device))
# =====================================================================

# 🛡️ ANTI-OVERFITTING OPTIMIZATION SETUP
# Using a conservative decay parameter to prevent memorizing conversational lines
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.1)
scaler = torch.amp.GradScaler('cuda')

def get_lr_multiplier(step):
    warmup_steps = 300  # Give the model 400 steps to adjust to the new text structure
    if step < warmup_steps:
        return float(step) / float(warmup_steps)  # Linear warmup
    
    # Progress tracking across the remaining 5,600 iterations
    progress = float(step - warmup_steps) / float(max_iters - warmup_steps)
    # Decay the learning rate down smoothly to a minimum floor of 10% of its initial value
    return max(0.1, 1.0 - progress)

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=get_lr_multiplier)

best_val_loss = float('inf')

print(f"Fine-tuning 123M Parameter model on {device} with AMP and Binary Token Streaming...")

# Zero out gradients cleanly right before the loop starts
optimizer.zero_grad(set_to_none=True)

for iter in range(max_iters):
    # --- 1. Evaluation Checkpoint ---
    if iter % eval_interval == 0 or iter == max_iters - 1:
        # Ensure estimate_loss() internal get_batch calls only expect xb, yb!
        losses = estimate_loss() 
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

        if losses['val'] < best_val_loss:
            best_val_loss = losses['val']
            # Save the underlying module weights safely
            torch.save(model.state_dict(), "conversational_gpt.pt")
            print(f"--> Found better model! Saved checkpoint to conversational_gpt.pt")

    # --- 2. 🚀 GRADIENT ACCUMULATION SUB-LOOP ---
    accumulated_loss = 0.0
    for micro_step in range(accumulation_steps):
        # 🎯 FIX 1: Unpack strictly xb and yb from your updated unmasked loader
        xb, yb = get_batch("train") 
        
        # Run forward pass inside an Automatic Mixed Precision context
        with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
            # 🎯 FIX 2: Pass the actual micro-batch variables into the model
            logits, loss = model(xb, yb) 
            loss = loss / accumulation_steps
            
        # Scale loss and backpropagate gradients into accumulation buffers
        scaler.scale(loss).backward()
        accumulated_loss += loss.item()

    # --- 3. 🚀 OPTIMIZER STEP WITH GRADIENT CLIPPING ---
    # 🎯 FIX 3: Unscale gradients before clipping them
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

    # Step the optimizer and update your float16 scale factor
    scaler.step(optimizer)
    scaler.update()
    
    # 📈 Step your learning rate scheduler (Cosine annealing or linear warmup)
    scheduler.step()
    
    # Fully flush memory reference pointers to keep VRAM clean
    optimizer.zero_grad(set_to_none=True)

print("\nTraining run completed.")
print(f"The fine-tuned weight file is saved to 'conversational_gpt.pt' (Best Val Loss: {best_val_loss:.4f})")