"""
Fast Crop Disease Classification Training Script
Optimized for GTX GPU - Trains in 2-4 hours

Usage:
    python train.py

Requirements:
    - NVIDIA GPU with CUDA
    - PyTorch, timm, spacy, scikit-learn, PIL
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms, models
from torchvision.datasets import ImageFolder
from torch.cuda.amp import GradScaler, autocast
import timm
import spacy
import numpy as np
import pickle
from tqdm import tqdm
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, classification_report
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

# ==================== CONFIGURATION ====================
# RESNET18 FULL FINE-TUNING (2-3 hours on GTX GPU)
BASE_DIR = "E:/PEC/CropWise"  
TRAIN_DIR = os.path.join(BASE_DIR, "data/Train")
TEST_DIR = os.path.join(BASE_DIR, "data/Validation")
OUT_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(OUT_DIR, exist_ok=True)

# Optimized for ResNet18 full fine-tuning
IMG_SIZE = 160  # Good balance for ResNet18
BATCH_SIZE = 32  # Can handle larger batches
NUM_EPOCHS = 10  # Sufficient with full fine-tuning
LEARNING_RATE = 5e-4  # Conservative for full training
BACKBONE = "resnet18"  # Fast and accurate with full fine-tuning
USE_TIMM = True
NUM_WORKERS = 4  # Parallel data loading

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n{'='*60}")
print(f" RESNET18 FULL FINE-TUNING - Target: 2-3 hours")
print(f"   Expected accuracy: 82-87% (vs 60-65% with frozen layers)")
print(f"{'='*60}")
print(f"Device: {DEVICE}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
print(f"{'='*60}\n")

# Model paths
MODEL_PATH = os.path.join(OUT_DIR, "new_crop_disease_resnet18.pth")
CROP_ENCODER_PATH = os.path.join(OUT_DIR, "new_crop_encoder.pkl")
DISEASE_ENCODER_PATH = os.path.join(OUT_DIR, "new_disease_encoder.pkl")
CHECKPOINT_PATH = os.path.join(OUT_DIR, "checkpoint_latest.pth")

# Load spacy
nlp = spacy.load("en_core_web_sm")

# ==================== DATA TRANSFORMS ====================
train_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(0.5),
    transforms.RandomRotation(10),  # Light augmentation
    transforms.ColorJitter(brightness=0.1, contrast=0.1),  # Slight color variation
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ==================== NLP PARSING ====================
def parse_folder_name(folder_name):
    """Extract crop and disease from folder name using NLP"""
    folder_name = folder_name.lower().strip()
    doc = nlp(folder_name)
    common_crops = {"cotton", "maize", "rice", "sugarcane", "wheat", "corn", "paddy"}
    crop, disease = "unknown", "unknown"

    if " on " in folder_name:
        disease, crop = folder_name.split(" on ")
    elif " in " in folder_name:
        disease, crop = folder_name.split(" in ")
    else:
        tokens = [token.text for token in doc]
        for token in tokens:
            if token in common_crops:
                crop = token
                disease = folder_name.replace(crop, "").strip()
                break
        if crop == "unknown":
            disease = " ".join(tokens[:-1]) if len(tokens) > 1 else "unknown"
            crop = tokens[-1] if tokens else "unknown"

    if disease == "healthy":
        disease = "none"
    return crop, disease

# ==================== CUSTOM DATASET ====================
class CropDiseaseDataset(Dataset):
    def __init__(self, dataset, crop_encoder, disease_encoder, transform=None):
        self.dataset = dataset
        self.crop_encoder = crop_encoder
        self.disease_encoder = disease_encoder
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        if hasattr(self.dataset, 'samples'):
            path, _ = self.dataset.samples[index]
        else:
            actual_idx = self.dataset.indices[index]
            path, _ = self.dataset.dataset.samples[actual_idx]
        
        folder_name = os.path.basename(os.path.dirname(path))
        crop, disease = parse_folder_name(folder_name)

        crop_label = self.crop_encoder.transform([crop])[0]
        disease_label = self.disease_encoder.transform([disease])[0]

        image = Image.open(path)
        if image.mode == 'P' and 'transparency' in image.info:
            image = image.convert('RGBA').convert('RGB')
        elif image.mode != 'RGB':
            image = image.convert('RGB')
        
        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(crop_label, dtype=torch.long), torch.tensor(disease_label, dtype=torch.long)

# ==================== MODEL ====================
class DualHeadResNet(nn.Module):
    def __init__(self, backbone="resnet18", num_crops=10, num_diseases=15):
        super().__init__()
        if USE_TIMM:
            self.base = timm.create_model(backbone, pretrained=True)
            in_features = self.base.num_features
            self.base.reset_classifier(0)
        else:
            self.base = getattr(models, backbone)(weights='IMAGENET1K_V1')
            in_features = self.base.fc.in_features
            self.base.fc = nn.Identity()

        self.crop_head = nn.Linear(in_features, num_crops)
        self.disease_head = nn.Linear(in_features, num_diseases)

    def forward(self, x):
        feats = self.base(x)
        return self.crop_head(feats), self.disease_head(feats)

# ==================== TRAINING FUNCTIONS ====================
def train_one_epoch(model, loader, optimizer, scaler, criterion_crop, criterion_disease):
    model.train()
    total_loss = 0
    
    for imgs, crop_labels, disease_labels in tqdm(loader, desc="Training", leave=False):
        imgs = imgs.to(DEVICE, non_blocking=True)
        crop_labels = crop_labels.to(DEVICE, non_blocking=True)
        disease_labels = disease_labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad()
        
        with torch.amp.autocast('cuda'):
            crop_out, disease_out = model(imgs)
            loss = criterion_crop(crop_out, crop_labels) + criterion_disease(disease_out, disease_labels)
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += loss.item()
    
    return total_loss / len(loader)

def validate(model, loader, criterion_crop, criterion_disease):
    model.eval()
    total_loss = 0
    
    with torch.no_grad():
        for imgs, crop_labels, disease_labels in tqdm(loader, desc="Validating", leave=False):
            imgs = imgs.to(DEVICE, non_blocking=True)
            crop_labels = crop_labels.to(DEVICE, non_blocking=True)
            disease_labels = disease_labels.to(DEVICE, non_blocking=True)

            crop_out, disease_out = model(imgs)
            loss = criterion_crop(crop_out, crop_labels) + criterion_disease(disease_out, disease_labels)
            total_loss += loss.item()
    
    return total_loss / len(loader)

def test_model(model, loader, crop_encoder, disease_encoder, criterion_crop, criterion_disease):
    model.eval()
    all_crop_preds, all_crop_labels = [], []
    all_disease_preds, all_disease_labels = [], []
    total_loss = 0
    
    with torch.no_grad():
        for imgs, crop_labels, disease_labels in tqdm(loader, desc="Testing"):
            imgs = imgs.to(DEVICE, non_blocking=True)
            crop_labels = crop_labels.to(DEVICE, non_blocking=True)
            disease_labels = disease_labels.to(DEVICE, non_blocking=True)
            
            crop_out, disease_out = model(imgs)
            loss = criterion_crop(crop_out, crop_labels) + criterion_disease(disease_out, disease_labels)
            total_loss += loss.item()
            
            crop_preds = torch.argmax(crop_out, dim=1)
            disease_preds = torch.argmax(disease_out, dim=1)
            
            all_crop_preds.extend(crop_preds.cpu().numpy())
            all_crop_labels.extend(crop_labels.cpu().numpy())
            all_disease_preds.extend(disease_preds.cpu().numpy())
            all_disease_labels.extend(disease_labels.cpu().numpy())
    
    crop_acc = accuracy_score(all_crop_labels, all_crop_preds)
    disease_acc = accuracy_score(all_disease_labels, all_disease_preds)
    avg_loss = total_loss / len(loader)
    
    print("\n" + "="*60)
    print("FINAL TEST RESULTS")
    print("="*60)
    print(f"Test Loss: {avg_loss:.4f}")
    print(f"Crop Accuracy: {crop_acc*100:.2f}%")
    print(f"Disease Accuracy: {disease_acc*100:.2f}%")
    print(f"Overall Accuracy: {(crop_acc + disease_acc)/2*100:.2f}%")
    print("="*60)
    
    print("\n CROP CLASSIFICATION REPORT:")
    print(classification_report(all_crop_labels, all_crop_preds, 
                                target_names=crop_encoder.classes_, zero_division=0))
    
    print("\n DISEASE CLASSIFICATION REPORT:")
    print(classification_report(all_disease_labels, all_disease_preds, 
                                target_names=disease_encoder.classes_, zero_division=0))

# ==================== MAIN TRAINING ====================
def main():
    print(" Loading datasets...")
    raw_dataset = ImageFolder(TRAIN_DIR)
    
    # Extract labels
    all_crop, all_disease = [], []
    for path, _ in raw_dataset.samples:
        folder_name = os.path.basename(os.path.dirname(path))
        crop, disease = parse_folder_name(folder_name)
        all_crop.append(crop)
        all_disease.append(disease)
    
    # Create encoders
    crop_encoder = LabelEncoder().fit(all_crop)
    disease_encoder = LabelEncoder().fit(all_disease)
    
    print(f" Found {len(crop_encoder.classes_)} crops, {len(disease_encoder.classes_)} diseases")
    
    # Compute class weights
    crop_encoded = crop_encoder.transform(all_crop)
    disease_encoded = disease_encoder.transform(all_disease)
    crop_weights = compute_class_weight("balanced", classes=np.unique(np.asarray(crop_encoded)), y=crop_encoded)
    disease_weights = compute_class_weight("balanced", classes=np.unique(np.asarray(disease_encoded)), y=disease_encoded)
    
    criterion_crop = nn.CrossEntropyLoss(weight=torch.tensor(crop_weights, dtype=torch.float).to(DEVICE))
    criterion_disease = nn.CrossEntropyLoss(weight=torch.tensor(disease_weights, dtype=torch.float).to(DEVICE))
    
    # Split data
    np.random.seed(42)
    indices = list(range(len(raw_dataset)))
    np.random.shuffle(indices)
    train_size = int(0.8 * len(raw_dataset))
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]
    
    train_raw = Subset(raw_dataset, train_indices)
    val_raw = Subset(raw_dataset, val_indices)
    
    # Create datasets
    train_dataset = CropDiseaseDataset(train_raw, crop_encoder, disease_encoder, train_transforms)
    val_dataset = CropDiseaseDataset(val_raw, crop_encoder, disease_encoder, val_transforms)
    
    # Create loaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, 
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, 
                           num_workers=NUM_WORKERS, pin_memory=True)
    
    print(f" Train: {len(train_dataset)} | Val: {len(val_dataset)}")
    
    # Create model
    model = DualHeadResNet(BACKBONE, len(crop_encoder.classes_), len(disease_encoder.classes_)).to(DEVICE)
    print(f" Model created: {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler('cuda')
    
    # Training loop
    best_loss = float('inf')
    start_epoch = 0
    
    # Resume from checkpoint if exists
    if os.path.exists(CHECKPOINT_PATH):
        print(f" Resuming from checkpoint...")
        checkpoint = torch.load(CHECKPOINT_PATH)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_loss = checkpoint['best_loss']
        print(f" Resuming from epoch {start_epoch}")
    
    print(f"\n Starting training for {NUM_EPOCHS} epochs...")
    print(f"{'='*60}\n")
    
    for epoch in range(start_epoch, NUM_EPOCHS):
        train_loss = train_one_epoch(model, train_loader, optimizer, scaler, criterion_crop, criterion_disease)
        val_loss = validate(model, val_loader, criterion_crop, criterion_disease)
        scheduler.step(val_loss)
        
        print(f"Epoch {epoch+1}/{NUM_EPOCHS} | Train: {train_loss:.4f} | Val: {val_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Save checkpoint
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_loss': best_loss,
        }, CHECKPOINT_PATH)
        
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), MODEL_PATH)
            with open(CROP_ENCODER_PATH, "wb") as f:
                pickle.dump(crop_encoder, f)
            with open(DISEASE_ENCODER_PATH, "wb") as f:
                pickle.dump(disease_encoder, f)
            print("Best model saved!")
    
    print(f"\n{'='*60}")
    print(" Training completed!")
    print(f"{'='*60}\n")
    
    # Final testing
    print(" Running final test evaluation...")
    model.load_state_dict(torch.load(MODEL_PATH))
    
    test_dataset = CropDiseaseDataset(ImageFolder(TEST_DIR), crop_encoder, disease_encoder, val_transforms)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, 
                            num_workers=NUM_WORKERS, pin_memory=True)
    
    test_model(model, test_loader, crop_encoder, disease_encoder, criterion_crop, criterion_disease)
    
    print(f"\n All files saved to: {OUT_DIR}")
    print(f"  - Model: {MODEL_PATH}")
    print(f"  - Encoders: {CROP_ENCODER_PATH}, {DISEASE_ENCODER_PATH}")

if __name__ == "__main__":
    main()