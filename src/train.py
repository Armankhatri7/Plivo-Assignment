import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
import numpy as np

from dataset import PIIDataset, collate_batch
from labels import LABELS, LABEL2ID
from model import create_model

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", default="distilbert-base-uncased")
    ap.add_argument("--train", default="data/train.jsonl") # Updated path based on your structure
    ap.add_argument("--dev", default="data/dev.jsonl")     # Updated path based on your structure
    ap.add_argument("--out_dir", default="out")
    ap.add_argument("--batch_size", type=int, default=16)  # Increased slightly for stability
    ap.add_argument("--epochs", type=int, default=5)       # Increased epochs (early stopping will handle it)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max_length", type=int, default=128) # Reduced max_length to speed up training
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()

def calculate_class_weights(device):
    """
    Creates a weight tensor. 
    'O' (Outside) gets weight 1.0. 
    PII entities get higher weight (e.g., 10.0) to force the model to pay attention.
    """
    weights = torch.ones(len(LABELS)).to(device)
    
    # Find the ID for 'O' label to keep it at 1.0
    # Assuming 'O' is in your LABELS list. If using BIO, usually 'O' is index 0 or similar.
    # We apply higher weights to EVERYTHING that is not 'O'.
    
    for label_name, label_id in LABEL2ID.items():
        if label_name == 'O':
            weights[label_id] = 1.0
        else:
            # Aggressive weighting for entities
            weights[label_id] = 10.0 
            
    return weights

def evaluate(model, dataloader, device, loss_fct):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for batch in dataloader:
            input_ids = torch.tensor(batch["input_ids"], device=device)
            attention_mask = torch.tensor(batch["attention_mask"], device=device)
            labels = torch.tensor(batch["labels"], device=device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            
            # Reshape for loss calculation: (batch * seq_len, num_classes)
            loss = loss_fct(logits.view(-1, len(LABELS)), labels.view(-1))
            total_loss += loss.item()
            
    return total_loss / len(dataloader)

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    
    print(f"Loading data from {args.train} and {args.dev}...")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    
    # Load TRAIN
    train_ds = PIIDataset(args.train, tokenizer, LABELS, max_length=args.max_length, is_train=True)
    train_dl = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_batch(b, pad_token_id=tokenizer.pad_token_id),
    )

    # Load DEV (New addition)
    dev_ds = PIIDataset(args.dev, tokenizer, LABELS, max_length=args.max_length, is_train=True)
    dev_dl = DataLoader(
        dev_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_batch(b, pad_token_id=tokenizer.pad_token_id),
    )

    model = create_model(args.model_name)
    model.to(args.device)

    # --- IMPROVEMENT 1: Class Weighting ---
    # We define a custom CrossEntropyLoss with weights
    class_weights = calculate_class_weights(args.device)
    loss_fct = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = len(train_dl) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )

    best_val_loss = float('inf')

    for epoch in range(args.epochs):
        # Training Loop
        model.train()
        running_loss = 0.0
        
        progress_bar = tqdm(train_dl, desc=f"Epoch {epoch+1}/{args.epochs}")
        
        for batch in progress_bar:
            input_ids = torch.tensor(batch["input_ids"], device=args.device)
            attention_mask = torch.tensor(batch["attention_mask"], device=args.device)
            labels = torch.tensor(batch["labels"], device=args.device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            
            # --- Manual Loss Calculation ---
            # Transformers computes loss automatically, but we want to use our weighted loss_fct
            # Flatten logits to [batch_size * seq_len, num_labels]
            logits = outputs.logits
            loss = loss_fct(logits.view(-1, len(LABELS)), labels.view(-1))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()
            progress_bar.set_postfix({'loss': loss.item()})

        avg_train_loss = running_loss / len(train_dl)
        
        # --- IMPROVEMENT 2: Validation Loop ---
        val_loss = evaluate(model, dev_dl, args.device, loss_fct)
        print(f"Epoch {epoch+1}: Train Loss = {avg_train_loss:.4f} | Val Loss = {val_loss:.4f}")

        # --- IMPROVEMENT 3: Save Only Best Model ---
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            print(f"Validation loss improved. Saving model to {args.out_dir}")
            model.save_pretrained(args.out_dir)
            tokenizer.save_pretrained(args.out_dir)
        else:
            print("Validation loss did not improve.")

if __name__ == "__main__":
    main()