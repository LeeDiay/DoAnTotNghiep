"""
Simple SQL Injection Detection - Version 3
Without BiLSTM - Direct encoder to classifier
Using WeightedRandomSampler for balance
"""

import os
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from transformers import RobertaModel, RobertaConfig
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, confusion_matrix
from tqdm import tqdm
import sys
import torch.nn.functional as F

# ============================================================================
# NUMPY COMPATIBILITY PATCH
# ============================================================================

def apply_numpy_compatibility_patch():
    if not hasattr(np, '_core'):
        np._core = type(sys)('_core')
        np._core.multiarray = np.core.multiarray
        np._core.umath = np.core.umath
        sys.modules['numpy._core'] = np._core
        sys.modules['numpy._core.multiarray'] = np.core.multiarray
        sys.modules['numpy._core.umath'] = np.core.umath

    original_pickle_load = pickle.load
    class NumpyUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module.startswith('numpy._core'):
                module = module.replace('numpy._core', 'numpy.core')
            return super().find_class(module, name)
    
    def patched_pickle_load(file, **kwargs):
        return NumpyUnpickler(file).load()
    
    pickle.load = patched_pickle_load

apply_numpy_compatibility_patch()

# ============================================================================
# CONFIGURATION
# ============================================================================

PROCESSED_DIR = "processed_graphcodebert_sqli"
MODEL_SAVE_DIR = "models_simple_v3"
PLOT_SAVE_DIR = "plots_simple_v3"

BATCH_SIZE = 16
NUM_EPOCHS = 30
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[+] Device: {device}")

# ============================================================================
# MODEL (WITHOUT BiLSTM)
# ============================================================================

class SimpleSQLInjectionDetectorV3(nn.Module):
    """
    Simplified model without BiLSTM
    Architecture: GraphCodeBERT -> Attention Pooling -> Classifier
    """
    def __init__(self, model_name='microsoft/graphcodebert-base', num_labels=2):
        super(SimpleSQLInjectionDetectorV3, self).__init__()
        
        print(f"[+] Loading GraphCodeBERT...")
        
        try:
            cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
            os.makedirs(cache_dir, exist_ok=True)
            
            self.config = RobertaConfig.from_pretrained(model_name, cache_dir=cache_dir)
            self.encoder = RobertaModel.from_pretrained(model_name, cache_dir=cache_dir)
            print("    ✅ Loaded pretrained model")
        except:
            print("    ⚠️  Using model from scratch")
            self.config = RobertaConfig(
                vocab_size=50265,
                hidden_size=768,
                num_hidden_layers=6,
                num_attention_heads=12,
                intermediate_size=3072,
                max_position_embeddings=514
            )
            self.encoder = RobertaModel(self.config)
        
        hidden_size = self.config.hidden_size
        
        # Self-attention pooling layer
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.Tanh(),
            nn.Dropout(0.1),
            nn.Linear(256, 1)
        )
        
        # Classifier head
        self.classifier = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(hidden_size * 2, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.3),
            nn.Linear(256, num_labels)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights for better training"""
        for m in self.classifier:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        
        for m in self.attention:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, input_ids, attention_mask):
        # Get encoder output
        encoder_output = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        sequence_output = encoder_output.last_hidden_state  # [batch, seq_len, hidden]
        cls_output = sequence_output[:, 0, :]  # [batch, hidden]
        
        # Apply attention pooling
        attention_scores = self.attention(sequence_output)  # [batch, seq_len, 1]
        
        # Mask attention scores
        attention_scores = attention_scores.masked_fill(
            ~attention_mask.unsqueeze(-1).bool(), 
            float('-inf')
        )
        
        # Compute attention weights
        attention_weights = F.softmax(attention_scores, dim=1)  # [batch, seq_len, 1]
        
        # Weighted sum of sequence output
        pooled_output = (sequence_output * attention_weights).sum(dim=1)  # [batch, hidden]
        
        # Concatenate CLS and pooled output
        final_features = torch.cat([cls_output, pooled_output], dim=-1)  # [batch, hidden*2]
        
        # Classification
        logits = self.classifier(final_features)  # [batch, num_labels]
        
        return logits


# ============================================================================
# DATASET
# ============================================================================

class SimpleDataset(Dataset):
    def __init__(self, pkl_file):
        print(f"[+] Loading: {pkl_file}")
        
        with open(pkl_file, 'rb') as f:
            data = pickle.load(f)
        
        if isinstance(data, dict):
            self.samples = data.get('data', data.get('train', []))
        else:
            self.samples = data
        
        self.num_vulnerable = sum(1 for s in self.samples if s['label'] == 1)
        self.num_safe = len(self.samples) - self.num_vulnerable
        
        print(f"    Total: {len(self.samples)}")
        print(f"    Safe: {self.num_safe} ({self.num_safe/len(self.samples):.1%})")
        print(f"    Vulnerable: {self.num_vulnerable} ({self.num_vulnerable/len(self.samples):.1%})")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        return {
            'input_ids': torch.tensor(sample['input_ids'], dtype=torch.long),
            'attention_mask': torch.tensor(sample['attention_mask'], dtype=torch.long),
            'label': torch.tensor(sample['label'], dtype=torch.long)
        }


def collate_fn_simple(batch):
    return {
        'input_ids': torch.stack([item['input_ids'] for item in batch]),
        'attention_mask': torch.stack([item['attention_mask'] for item in batch]),
        'label': torch.stack([item['label'] for item in batch])
    }


# ============================================================================
# TRAINING
# ============================================================================

def train_epoch(model, dataloader, optimizer, scheduler, criterion, device):
    model.train()
    
    total_loss = 0
    all_preds = []
    all_labels = []
    
    progress_bar = tqdm(dataloader, desc="Training")
    
    for batch in progress_bar:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)
        
        optimizer.zero_grad()
        
        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        if scheduler is not None:
            scheduler.step()
        
        total_loss += loss.item()
        
        with torch.no_grad():
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
        
        if len(all_labels) > 0:
            acc = accuracy_score(all_labels, all_preds)
            f1 = f1_score(all_labels, all_preds, average='binary', zero_division=0)
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{acc:.4f}', 'f1': f'{f1:.4f}'})
    
    avg_loss = total_loss / len(dataloader)
    return avg_loss, np.array(all_preds), np.array(all_labels)


@torch.no_grad()
def validate(model, dataloader, criterion, device):
    model.eval()
    
    total_loss = 0
    all_preds = []
    all_labels = []
    all_probs = []
    
    for batch in tqdm(dataloader, desc="Validation"):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)
        
        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)
        
        total_loss += loss.item()
        
        probs = F.softmax(logits, dim=1)
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs[:, 1].cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    return avg_loss, np.array(all_preds), np.array(all_labels), np.array(all_probs)


# ============================================================================
# MAIN
# ============================================================================

def main():
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    os.makedirs(PLOT_SAVE_DIR, exist_ok=True)
    
    print("\n" + "="*80)
    print("SIMPLE SQL INJECTION DETECTION V3")
    print("WITHOUT BiLSTM - Direct Encoder to Classifier")
    print("Using WeightedRandomSampler")
    print("="*80)
    
    # Load data
    train_pkl = os.path.join(PROCESSED_DIR, "train.pkl")
    val_pkl = os.path.join(PROCESSED_DIR, "val.pkl")
    
    train_dataset = SimpleDataset(train_pkl)
    val_dataset = SimpleDataset(val_pkl)
    
    # Calculate sample weights for balanced sampling
    class_counts = [train_dataset.num_safe, train_dataset.num_vulnerable]
    class_weights = 1.0 / torch.tensor(class_counts, dtype=torch.float)
    
    sample_weights = []
    for sample in train_dataset.samples:
        label = sample['label']
        sample_weights.append(class_weights[label].item())
    
    print(f"\n[+] Creating weighted sampler...")
    print(f"    Class weights: Safe={class_weights[0]:.4f}, Vuln={class_weights[1]:.4f}")
    
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        collate_fn=collate_fn_simple,
        num_workers=0,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn_simple,
        num_workers=0,
        pin_memory=True
    )
    
    print(f"\n[+] Batches: Train={len(train_loader)}, Val={len(val_loader)}")
    
    # Model
    model = SimpleSQLInjectionDetectorV3(num_labels=2)
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[+] Model Parameters:")
    print(f"    Total: {total_params:,}")
    print(f"    Trainable: {trainable_params:,}")
    
    # Loss
    criterion = nn.CrossEntropyLoss()
    
    # Optimizer
    optimizer = optim.AdamW([
        {'params': model.encoder.parameters(), 'lr': LEARNING_RATE * 0.1},
        {'params': model.attention.parameters(), 'lr': LEARNING_RATE},
        {'params': model.classifier.parameters(), 'lr': LEARNING_RATE}
    ], weight_decay=WEIGHT_DECAY)
    
    # Scheduler
    total_steps = len(train_loader) * NUM_EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        return max(0.0, float(total_steps - step) / float(max(1, total_steps - warmup_steps)))
    
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    # Training
    best_f1 = 0.0
    patience = 0
    max_patience = 5
    
    print(f"\n[+] Training for {NUM_EPOCHS} epochs...")
    print("="*80)
    
    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")
        print("-"*80)
        
        train_loss, train_preds, train_labels = train_epoch(
            model, train_loader, optimizer, scheduler, criterion, device
        )
        
        val_loss, val_preds, val_labels, val_probs = validate(
            model, val_loader, criterion, device
        )
        
        # Metrics
        train_acc = accuracy_score(train_labels, train_preds)
        train_f1 = f1_score(train_labels, train_preds, average='binary', zero_division=0)
        
        val_acc = accuracy_score(val_labels, val_preds)
        val_f1 = f1_score(val_labels, val_preds, average='binary', zero_division=0)
        val_recall = recall_score(val_labels, val_preds, average='binary', zero_division=0)
        val_precision = precision_score(val_labels, val_preds, average='binary', zero_division=0)
        
        print(f"\n📊 Results:")
        print(f"  Train: Loss={train_loss:.4f}, Acc={train_acc:.4f}, F1={train_f1:.4f}")
        print(f"  Val:   Loss={val_loss:.4f}, Acc={val_acc:.4f}, F1={val_f1:.4f}, Rec={val_recall:.4f}, Pre={val_precision:.4f}")
        
        cm = confusion_matrix(val_labels, val_preds)
        print(f"\n  Confusion Matrix:")
        print(f"    TN={cm[0,0]}, FP={cm[0,1]}")
        print(f"    FN={cm[1,0]}, TP={cm[1,1]}")
        
        num_safe_pred = np.sum(val_preds == 0)
        num_vuln_pred = np.sum(val_preds == 1)
        print(f"\n  Prediction Distribution:")
        print(f"    Predicted Safe: {num_safe_pred} ({num_safe_pred/len(val_preds):.1%})")
        print(f"    Predicted Vuln: {num_vuln_pred} ({num_vuln_pred/len(val_preds):.1%})")
        
        if val_f1 > best_f1:
            best_f1 = val_f1
            patience = 0
            
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_f1': best_f1,
            }, os.path.join(MODEL_SAVE_DIR, 'simple_v3_best.pt'))
            
            print(f"  ✅ Best model saved! F1={best_f1:.4f}")
        else:
            patience += 1
            if patience >= max_patience:
                print(f"\n⚠️  Early stopping")
                break
    
    print("\n" + "="*80)
    print(f"🎉 Training completed! Best F1: {best_f1:.4f}")
    print("="*80)


if __name__ == "__main__":
    main()

# Export
__all__ = ['SimpleSQLInjectionDetectorV3', 'SimpleDataset']
