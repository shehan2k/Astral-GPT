import random
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import tiktoken
from model import GPTLanguageModel, block_size, n_embd, n_head, n_layer

# --- 1. PARAMETERS & HYPERPARAMETERS ---
batch_size = 4            # 📉 Tiny physical footprint to avoid 8GB VRAM swap death-loops
accumulation_steps = 8    # 🚀 4 steps * batch of 4 = Simulated stable batch size of 16!
max_iters = 5000          # 🎯 Expanded to 1500 for a solid base language pre-training pass
eval_interval = 250
learning_rate = 3e-4      # 🌟 Kept at 2e-4 to protect deep structural weight paths
device = "cuda" if torch.cuda.is_available() else "cpu"
eval_iters = 50

# 🔥 CONTROL TOGGLE
PRETRAIN_MODE = True  # True = Stage 1 (Stories), False = Stage 2 (Slang Translator)

torch.manual_seed(1337)

# --- 2. INITIALIZE ENCODER & VOCABULARY ---
enc = tiktoken.get_encoding("gpt2")
vocab_size = enc.n_vocab
EOT_TOKEN = enc.eot_token  # 50256

# --- 3. CONDITIONALLY LOAD DATASETS ---
if PRETRAIN_MODE:
    print("--- STAGE 1: LOADING GENERAL ENGLISH STORIES ---")
    with open("general_english.txt", "r", encoding="utf-8") as f:
        pretrain_text = f.read()
    
    # Tokenize everything once into a giant stream
    all_pretrain_tokens = enc.encode(pretrain_text)
    print(f"Total pre-training tokens loaded: {len(all_pretrain_tokens)}")
    
    # Create an artificial Train/Val split directly from our token stream
    split_pt = int(len(all_pretrain_tokens) * 0.9)
    train_tokens = all_pretrain_tokens[:split_pt]
    val_tokens = all_pretrain_tokens[split_pt:]
    
    # Placeholders so the script structure stays intact
    train_X = val_X = train_Y = val_Y = train_Mask = val_Mask = None

else:
    print("--- STAGE 2: LOADING SLANG TRANSLATION DATASET ---")
    all_x_tokens = []
    all_y_tokens = []
    all_masks = []

    with open("genz.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            try:
                data = json.loads(line)
                source_str = f"STANDARD: {data['source'].strip()}\nSLANG:"
                target_str = f" {data['target'].strip()}<|endoftext|>"
                
                source_tokens = enc.encode(source_str, allowed_special={"<|endoftext|>"})
                target_tokens = enc.encode(target_str, allowed_special={"<|endoftext|>"})
                full_sequence = source_tokens + target_tokens
                mask = [0.0] * len(source_tokens) + [1.0] * len(target_tokens)
                
                if len(full_sequence) > block_size + 1:
                    full_sequence = full_sequence[:block_size + 1]
                    mask = mask[:block_size + 1]
                else:
                    padding_len = (block_size + 1) - len(full_sequence)
                    full_sequence += [EOT_TOKEN] * padding_len
                    mask += [0.0] * padding_len
                
                all_x_tokens.append(full_sequence[:block_size])
                all_y_tokens.append(full_sequence[1:block_size + 1])
                all_masks.append(mask[1:block_size + 1])
            except Exception as e:
                pass

    X_tensor = torch.tensor(all_x_tokens, dtype=torch.long)
    Y_tensor = torch.tensor(all_y_tokens, dtype=torch.long)
    Mask_tensor = torch.tensor(all_masks, dtype=torch.float32)

    split_idx = int(len(X_tensor) * 0.9)
    train_X, val_X = X_tensor[:split_idx], X_tensor[split_idx:]
    train_Y, val_Y = Y_tensor[:split_idx], Y_tensor[split_idx:]
    train_Mask, val_Mask = Mask_tensor[:split_idx], Mask_tensor[split_idx:]
    print(f"Slang dataset compiled: {len(train_X)} train lines, {len(val_X)} validation lines.")


# --- 4. ULTRA-FAST BATCH SAMPLER ---
def get_batch(split):
    if PRETRAIN_MODE:
        # Sample directly from our continuous story stream based on train or validation split
        tokens_source = train_tokens if split == "train" else val_tokens
        x_batches = []
        y_batches = []
        for _ in range(batch_size):
            start_idx = random.randint(0, len(tokens_source) - block_size - 1)
            chunk = tokens_source[start_idx : start_idx + block_size + 1]
            x_batches.append(chunk[:-1])
            y_batches.append(chunk[1:])
        return (torch.tensor(x_batches, dtype=torch.long).to(device), 
                torch.tensor(y_batches, dtype=torch.long).to(device), 
                None)
    else:
        # Standard slang fine-tuning row sampler
        if split == "train":
            X_data, Y_data, M_data = train_X, train_Y, train_Mask
        else:
            X_data, Y_data, M_data = val_X, val_Y, val_Mask
        
        ix = torch.randint(0, len(X_data), (batch_size,))
        return X_data[ix].to(device), Y_data[ix].to(device), M_data[ix].to(device)


# --- 5. CLEAN ESTIMATE LOSS FUNCTION ---
@torch.no_grad()
def estimate_loss():
    out = {}
    m.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y, mask = get_batch(split)
            with torch.amp.autocast('cuda'):
                if PRETRAIN_MODE:
                    _, loss = m(X, Y)  # Pretraining doesn't require a mask
                else:
                    _, loss = m(X, Y, loss_mask=mask)
            losses[k] = loss.item()
        out[split] = losses.mean()
    m.train()
    return out


# --- 6. INITIALIZE ARCHITECTURE & OPTIMIZERS ---
model = GPTLanguageModel(vocab_size)
m = model.to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
scaler = torch.amp.GradScaler('cuda')
best_val_loss = float('inf')

# 💡 IF STAGE 2: Automatically load the base weights learned from Stage 1
if not PRETRAIN_MODE:
    print("Loading base structural rules from gpt_base_english.pt...")
    m.load_state_dict(torch.load("gpt_base_english.pt"))

print(f"Training on {device} with AMP and Gradient Accumulation...")
optimizer.zero_grad(set_to_none=True)

# --- 7. MAIN TRAINING LOOP ---
for iter in range(max_iters):
    
    # Evaluation Checkpoint
    if iter % eval_interval == 0 or iter == max_iters - 1:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

        if losses['val'] < best_val_loss:
            best_val_loss = losses['val']
            checkpoint_name = "gpt_base_english.pt" if PRETRAIN_MODE else "genz_subword_gpt.pt"
            torch.save(m.state_dict(), checkpoint_name)
            print(f"--> Found better model! Saved checkpoint to {checkpoint_name}")

    # Gradient Accumulation Sub-Loop
    for micro_step in range(accumulation_steps):
        xb, yb, mask = get_batch("train")
        
        with torch.amp.autocast('cuda'):
            if PRETRAIN_MODE:
                logits, loss = m(xb, yb)
            else:
                logits, loss = m(xb, yb, loss_mask=mask)
            loss = loss / accumulation_steps
            
        scaler.scale(loss).backward()

    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)

print("\nTraining run completed.")
if PRETRAIN_MODE:
    print("Stage 1 Complete! Weights exported safely to 'gpt_base_english.pt'")
else:
    print(f"Stage 2 Complete! Final slang weights exported safely to 'genz_subword_gpt.pt' (Val Loss: {best_val_loss:.4f})")