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
accumulation_steps = 8    # 🚀 8 micro-steps * batch of 4 = Stable simulated batch size of 32
max_iters = 2000          # 🎯 Scaled up for the massive token pool; prevents underfitting broad data
eval_interval = 100
learning_rate = 2e-4      # 🛡️ Highly conservative learning rate to preserve core base English rules
device = "cuda" if torch.cuda.is_available() else "cpu"
eval_iters = 50

torch.manual_seed(1337)

# Setup encoder with explicit special SFT boundaries for your scratch model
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
marker_tokens = enc.encode("\nAssistant:", allowed_special=set())
marker_len = len(marker_tokens)

# --- [DYNAMIC MASKED STREAMING VECTOR SAMPLING] ---
# Updated get_batch in train.py for fixed-block binary arrays
def get_batch(split):
    # Read directly from our compiled 256-padded array matrix
    data = train_data if split == "train" else val_data
    
    # Select random start points that line up exactly with our 256-sized matrix blocks
    num_blocks = (len(data) - 1) // block_size
    ix = torch.randint(0, num_blocks, (batch_size,)) * block_size
    
    x_list, y_list, mask_list = [], [], []
    
    for start_idx in ix:
        # Pull the absolute uniform block sequence
        full_sequence = data[start_idx : start_idx + block_size + 1].astype(np.int64).tolist()
        
        x_seq = full_sequence[:block_size]
        y_seq = full_sequence[1:block_size + 1]
        
        # Track where Assistant begins in the input window
        target_start_token_idx = 0
        for i in range(len(x_seq) - marker_len + 1):
            if x_seq[i : i + marker_len] == marker_tokens:
                target_start_token_idx = i + marker_len
                break
                
        # Generate our training mask
        mask_seq = [0.0] * target_start_token_idx + [1.0] * (len(x_seq) - target_start_token_idx)
        
        # Zero out padding tokens (50256) inside the mask so the loss calculation 
        # focuses entirely on the actual text response instead of empty padding
        for idx_pos, token_id in enumerate(y_seq):
            if token_id == 50256:
                mask_seq[idx_pos] = 0.0
                
        x_list.append(x_seq)
        y_list.append(y_seq)
        mask_list.append(mask_seq)
        
    x = torch.tensor(x_list, dtype=torch.long, device=device)
    y = torch.tensor(y_list, dtype=torch.long, device=device)
    mask = torch.tensor(mask_list, dtype=torch.float32, device=device)
    return x, y, mask


@torch.no_grad()
def estimate_loss():
    out = {}
    m.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y, mask = get_batch(split)
            with torch.amp.autocast('cuda'):
                _, loss = m(X, Y, loss_mask=mask)
            losses[k] = loss.item()
        out[split] = losses.mean()
    m.train()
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
    if step < 150:
        return float(step) / 150.0  # Warm up smoothly for the first 150 steps
    progress = float(step - 150) / float(max_iters - 150)
    return max(0.01, 1.0 - progress)

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=get_lr_multiplier)

best_val_loss = float('inf')

print(f"Fine-tuning 123M Parameter model on {device} with AMP and Binary Token Streaming...")

# Zero out gradients cleanly right before the loop starts
optimizer.zero_grad(set_to_none=True)

for iter in range(max_iters):
    # Evaluation Checkpoint
    if iter % eval_interval == 0 or iter == max_iters - 1:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

        if losses['val'] < best_val_loss:
            best_val_loss = losses['val']
            torch.save(m.state_dict(), "conversational_gpt.pt")
            print(f"--> Found better model! Saved checkpoint to conversational_gpt.pt")

    # 🚀 GRADIENT ACCUMULATION SUB-LOOP
    accumulated_loss = 0.0
    for micro_step in range(accumulation_steps):
        xb, yb, mask = get_batch("train")
        
        # Run forward pass inside an Automatic Mixed Precision context
        with torch.amp.autocast('cuda'):
            logits, loss = m(xb, yb, loss_mask=mask)
            loss = loss / accumulation_steps
            
        # Scale loss and backpropagate gradients into accumulation buffers
        scaler.scale(loss).backward()
        accumulated_loss += loss.item()

    # 🚀 OPTIMIZER STEP (Runs exclusively after building a simulated batch of 32)
    scaler.step(optimizer)
    scaler.update()
    
    # 📈 STEP THE LR COOLDOWN HERE
    scheduler.step()
    
    # Fully flush memory references
    optimizer.zero_grad(set_to_none=True)

print("\nTraining run completed.")
print(f"The fine-tuned weight file is saved to 'conversational_gpt.pt' (Best Val Loss: {best_val_loss:.4f})")