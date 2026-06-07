import os
import glob
import random
import numpy as np
import h5py
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
import time
import json
import matplotlib.pyplot as plt

# ─── CONFIG ───
DATA_DIR = "/content/drive/MyDrive/data"
RESULTS_DIR = "comparison_results"
BATCH_SIZE = 8
EPOCHS = 25
LR = 1e-4
NUM_CLASSES = 4
IN_CHANNELS = 4
IMG_SIZE = 240
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
MAX_TRAIN_SAMPLES = 2000
MAX_VAL_SAMPLES = 500

os.makedirs(RESULTS_DIR, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

class BraTSDataset(Dataset):
    def __init__(self, file_paths, augment=False):
        self.file_paths = file_paths
        self.augment = augment
    
    def __len__(self):
        return len(self.file_paths)
    
    def __getitem__(self, idx):
        path = self.file_paths[idx]
        with h5py.File(path, 'r') as f:
            image = f['image'][()]
            mask = f['mask'][()]
        
        label = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.int64)
        label[mask[:, :, 0] == 1] = 1
        label[mask[:, :, 1] == 1] = 2
        label[mask[:, :, 2] == 1] = 3
        
        image = image.transpose(2, 0, 1).astype(np.float32)
        
        # Pad from 240x240 to 256x256 (pad 8 pixels on all sides)
        image = np.pad(image, ((0, 0), (8, 8), (8, 8)), mode='constant')
        label = np.pad(label, ((8, 8), (8, 8)), mode='constant')
        
        if self.augment:
            if random.random() > 0.5:
                image = np.flip(image, axis=2).copy()
                label = np.flip(label, axis=1).copy()
            if random.random() > 0.5:
                image = np.flip(image, axis=1).copy()
                label = np.flip(label, axis=0).copy()
            if random.random() > 0.5:
                k_rot = random.randint(1, 3)
                image = np.rot90(image, k=k_rot, axes=(1, 2)).copy()
                label = np.rot90(label, k=k_rot).copy()
        
        return torch.tensor(image), torch.tensor(label)


def dice_score(pred, target, num_classes=4, smooth=1e-6):
    dices = []
    for c in range(num_classes):
        pred_c = (pred == c).float()
        target_c = (target == c).float()
        intersection = (pred_c * target_c).sum()
        dice = (2. * intersection + smooth) / (pred_c.sum() + target_c.sum() + smooth)
        dices.append(dice.item())
    return dices


class CombinedLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(
            weight=torch.tensor([0.05, 0.4, 0.8, 1.2]).to(DEVICE)
        )

    def forward(self, pred, target):
        ce_loss = self.ce(pred, target)

        pred_probs = torch.softmax(pred, dim=1)
        dice_loss = 0
        smooth = 1e-5

        # focus more on ET
        weights = [0.2, 0.3, 0.5]  # WT, TC, ET

        for i, c in enumerate(range(1, 4)):
            pred_c = pred_probs[:, c]
            target_c = (target == c).float()

            intersection = (pred_c * target_c).sum()
            union = pred_c.sum() + target_c.sum()

            dice = (2 * intersection + smooth) / (union + smooth)
            dice_loss += weights[i] * (1 - dice)

        return ce_loss + dice_loss


def train_model(model_name, model, train_loader, val_loader):
    print(f"\nTraining {model_name}...")
    model = model.to(DEVICE)
    criterion = CombinedLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    
    history = {
        'train_loss': [], 'val_loss': [],
        'train_dice': [], 'val_dice': [],
        'wt_dice': [], 'tc_dice': [], 'et_dice': []
    }
    
    for epoch in range(EPOCHS):
        start = time.time()
        
        # Train
        model.train()
        train_loss = 0.0
        train_dices = [0.0] * NUM_CLASSES
        
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            train_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            batch_dices = dice_score(preds, labels)
            for c in range(NUM_CLASSES):
                train_dices[c] += batch_dices[c]
        
        num_train_batches = len(train_loader)
        train_loss /= num_train_batches
        train_dices = [d / num_train_batches for d in train_dices]
        mean_train_dice = np.mean(train_dices[1:])
        
        # Validate
        model.eval()
        val_loss = 0.0
        val_dices = [0.0] * NUM_CLASSES
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                preds = torch.argmax(outputs, dim=1)
                batch_dices = dice_score(preds, labels)
                for c in range(NUM_CLASSES):
                    val_dices[c] += batch_dices[c]
        
        num_val_batches = len(val_loader)
        val_loss /= num_val_batches
        val_dices = [d / num_val_batches for d in val_dices]
        mean_val_dice = np.mean(val_dices[1:])
        
        elapsed = time.time() - start
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_dice'].append(float(mean_train_dice))
        history['val_dice'].append(float(mean_val_dice))
        history['wt_dice'].append(val_dices[1])
        history['tc_dice'].append(val_dices[2])
        history['et_dice'].append(val_dices[3])
        
        print(f"   Epoch {epoch+1}/{EPOCHS} ({elapsed:.0f}s) | Train Dice: {mean_train_dice:.4f} | Val Dice: {mean_val_dice:.4f} | Val Loss: {val_loss:.4f}")
    
    return history


def generate_graphs(all_histories):
    print("\nGenerating Comparison Graphs...")
    epochs = range(1, EPOCHS + 1)
    
    # Plot 1: Validation Dice Score Comparison
    plt.figure(figsize=(10, 6))
    for model_name, hist in all_histories.items():
        plt.plot(epochs, hist['val_dice'], marker='o', label=model_name)
    plt.title('Validation Dice Score Comparison')
    plt.xlabel('Epochs')
    plt.ylabel('Mean Dice Score (Tumor Regions)')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(RESULTS_DIR, 'val_dice_comparison.png'))
    plt.close()

    # Plot 2: Validation Loss Comparison
    plt.figure(figsize=(10, 6))
    for model_name, hist in all_histories.items():
        plt.plot(epochs, hist['val_loss'], marker='o', label=model_name)
    plt.title('Validation Loss Comparison')
    plt.xlabel('Epochs')
    plt.ylabel('Combined Loss (CE + Dice)')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(RESULTS_DIR, 'val_loss_comparison.png'))
    plt.close()

    # Plot 3: Bar chart of Final Metrics
    final_wt = [hist['wt_dice'][-1] for hist in all_histories.values()]
    final_tc = [hist['tc_dice'][-1] for hist in all_histories.values()]
    final_et = [hist['et_dice'][-1] for hist in all_histories.values()]
    
    x = np.arange(len(all_histories))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width, final_wt, width, label='WT (Edema)')
    ax.bar(x, final_tc, width, label='TC (Core)')
    ax.bar(x + width, final_et, width, label='ET (Enhancing)')
    
    ax.set_ylabel('Dice Score')
    ax.set_title('Final Dice Scores per Region by Model')
    ax.set_xticks(x)
    ax.set_xticklabels(all_histories.keys())
    ax.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.savefig(os.path.join(RESULTS_DIR, 'final_metrics_bar_chart.png'))
    plt.close()


def main():
    print(f"Model Comparison Mode")
    print(f"   Device: {DEVICE}")
    
    all_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.h5")))
    valid_files = [f for f in all_files if os.path.getsize(f) > 20000]
    random.shuffle(valid_files)
    
    train_files = valid_files[:MAX_TRAIN_SAMPLES]
    val_files = valid_files[MAX_TRAIN_SAMPLES:MAX_TRAIN_SAMPLES + MAX_VAL_SAMPLES]
    print(f"   Train Slices: {len(train_files)}, Val Slices: {len(val_files)}\n")
    
    if len(train_files) == 0:
        print("Error: No valid data found in 'data' directory.")
        return

    train_loader = DataLoader(BraTSDataset(train_files, augment=True), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(BraTSDataset(val_files), batch_size=BATCH_SIZE, shuffle=False)
    
    # Define models to compare - Fair comparison with ResNet50
    models_to_test = {
        "U-Net (Baseline)": smp.Unet(encoder_name="resnet50", encoder_weights="imagenet", in_channels=IN_CHANNELS, classes=NUM_CLASSES),
        "FPN": smp.FPN(encoder_name="resnet50", encoder_weights="imagenet", in_channels=IN_CHANNELS, classes=NUM_CLASSES),
        "Linknet": smp.Linknet(encoder_name="resnet50", encoder_weights="imagenet", in_channels=IN_CHANNELS, classes=NUM_CLASSES)
    }
    
    all_histories = {}
    
    for model_name, model in models_to_test.items():
        hist = train_model(model_name, model, train_loader, val_loader)
        all_histories[model_name] = hist
        
    # Generate graphs
    generate_graphs(all_histories)
    
    # Output metrics to file
    metrics_path = os.path.join(RESULTS_DIR, "comparison_metrics.txt")
    with open(metrics_path, "w") as f:
        f.write("Brain Tumor Segmentation - Model Comparison Report\n")
        f.write("="*50 + "\n\n")
        
        for model_name, hist in all_histories.items():
            f.write(f"Model: {model_name}\n")
            f.write("-" * 30 + "\n")
            f.write(f"Final Validation Loss: {hist['val_loss'][-1]:.4f}\n")
            f.write(f"Final Overall Dice:    {hist['val_dice'][-1]:.4f}\n")
            f.write(f"Final WT (Edema) Dice: {hist['wt_dice'][-1]:.4f}\n")
            f.write(f"Final TC (Core) Dice:  {hist['tc_dice'][-1]:.4f}\n")
            f.write(f"Final ET (Enhancing):  {hist['et_dice'][-1]:.4f}\n\n")
            
    # Also save as JSON for potential frontend use later
    with open(os.path.join(RESULTS_DIR, "comparison_history.json"), "w") as f:
        json.dump(all_histories, f, indent=2)
        
    print(f"\nComparison complete! Results saved in '{RESULTS_DIR}' directory:")
    print(f"   - {RESULTS_DIR}/val_dice_comparison.png")
    print(f"   - {RESULTS_DIR}/val_loss_comparison.png")
    print(f"   - {RESULTS_DIR}/final_metrics_bar_chart.png")
    print(f"   - {RESULTS_DIR}/comparison_metrics.txt")

if __name__ == "__main__":
    main()
