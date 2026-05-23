import os
from glob import glob
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
import rasterio
import timm
import warnings

warnings.filterwarnings("ignore")
torch.cuda.empty_cache()

print("=== Script 2: Multi-Spectral VRAM-Optimized Training Engine ===")

# 1. PATHS & HARDWARE SETUP
DATA_ROOT = r"C:\Users\sreer\AOI_2_Vegas_Train"
IMAGE_DIR = os.path.join(DATA_ROOT, "MUL")
MASK_DIR = os.path.join(DATA_ROOT, "generated_masks")
MODEL_SAVE_PATH = "geovision_weights.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Compute Hardware: {device}")

# 2. DATASET CLASS
class SpaceNetTransformerDataset(Dataset):
    def __init__(self, image_paths, mask_paths, target_size=256):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.target_size = target_size

    def __len__(self): return len(self.image_paths)

    def normalize_radiometry(self, img_array):
        normalized_bands = []
        for band in img_array:
            valid = band[band > 0]
            if len(valid) == 0:
                normalized_bands.append(np.zeros_like(band, dtype=np.float32))
                continue
            p2, p98 = np.percentile(valid, (2, 98))
            if p98 == p2: p98 += 1e-8
            clipped = np.clip(band, p2, p98)
            normalized_bands.append((clipped - p2) / (p98 - p2))
        return np.stack(normalized_bands).astype(np.float32)

    def __getitem__(self, idx):
        with rasterio.open(self.image_paths[idx]) as src: img_array = src.read() 
        with rasterio.open(self.mask_paths[idx]) as src: mask_array = src.read(1)

        img_tensor = torch.from_numpy(self.normalize_radiometry(img_array))
        mask_tensor = torch.from_numpy(mask_array).long()

        h_pad = self.target_size - img_tensor.shape[1]
        w_pad = self.target_size - img_tensor.shape[2]
        img_tensor = F.pad(img_tensor, (0, w_pad, 0, h_pad), mode='constant', value=0.0)
        mask_tensor = F.pad(mask_tensor, (0, w_pad, 0, h_pad), mode='constant', value=0)

        return img_tensor, mask_tensor

# 3. ARCHITECTURE & LOSS
class GeospatialSegModel(nn.Module):
    def __init__(self, in_channels=8, num_classes=2):
        super().__init__()
        self.backbone = timm.create_model('resnet18', pretrained=True, features_only=True)
        orig_conv = self.backbone.conv1
        self.backbone.conv1 = nn.Conv2d(in_channels, orig_conv.out_channels, kernel_size=orig_conv.kernel_size, stride=orig_conv.stride, padding=orig_conv.padding, bias=False)
        feature_channels = self.backbone.feature_info.channels()
        
        embedding_dim = 128
        self.enc_projections = nn.ModuleList([nn.Conv2d(ch, embedding_dim, kernel_size=1) for ch in feature_channels])
        self.linear_fuse = nn.Conv2d(embedding_dim * len(feature_channels), embedding_dim, kernel_size=1)
        self.classifier = nn.Conv2d(embedding_dim, num_classes, kernel_size=1)

    def forward(self, x):
        features = self.backbone(x)
        orig_size = x.shape[2:]
        target_decode_size = (orig_size[0] // 4, orig_size[1] // 4)
        
        projected = [F.interpolate(self.enc_projections[i](feat), size=target_decode_size, mode='bilinear', align_corners=False) for i, feat in enumerate(features)]
        fused = self.linear_fuse(torch.cat(projected, dim=1))
        return F.interpolate(self.classifier(fused), size=orig_size, mode='bilinear', align_corners=False)

class BCEDiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth
        self.ce = nn.CrossEntropyLoss()

    def forward(self, logits, targets):
        ce_loss = self.ce(logits, targets)
        probs = F.softmax(logits, dim=1)
        pred_building = probs[:, 1, :, :] 
        targets_float = targets.float()
        
        intersection = (pred_building * targets_float).sum(dim=(1, 2))
        total = pred_building.sum(dim=(1, 2)) + targets_float.sum(dim=(1, 2))
        dice_loss = 1.0 - ((2.0 * intersection + self.smooth) / (total + self.smooth)).mean()
        return ce_loss + dice_loss

def calculate_iou(logits, targets, smooth=1e-6):
    with torch.no_grad():
        preds = torch.argmax(logits, dim=1)
        intersection = (preds & targets).float().sum((1, 2))
        union = (preds | targets).float().sum((1, 2))
        return ((intersection + smooth) / (union + smooth)).mean().item()

# 4. EXECUTION CONFIGURATION
all_images = sorted(glob(os.path.join(IMAGE_DIR, "*.tif")))
all_masks = sorted(glob(os.path.join(MASK_DIR, "mask_*.tif")))

# Use first 2000 images for training to save time, leaving the rest for inference
train_images = all_images[:2000]
train_masks = [os.path.join(MASK_DIR, f"mask_{os.path.basename(img).replace('MUL_', '').replace('.tif', '')}.tif") for img in train_images]

BATCH_SIZE = 2
ACCUMULATION_STEPS = 4
NUM_EPOCHS = 20

dataset = SpaceNetTransformerDataset(train_images, train_masks, target_size=256)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

model = GeospatialSegModel().to(device)
criterion = BCEDiceLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-6)

# 5. TRAINING LOOP
print(f"Commencing Deep Convergence. Target IoU: > 0.65")
for epoch in range(NUM_EPOCHS):
    model.train()
    running_loss, running_iou = 0.0, 0.0
    optimizer.zero_grad()
    
    for batch_idx, (images, masks) in enumerate(dataloader):
        images, masks = images.to(device), masks.to(device)
        outputs = model(images)
        loss = criterion(outputs, masks) / ACCUMULATION_STEPS
        iou = calculate_iou(outputs, masks)
        loss.backward()
        
        running_loss += (loss.item() * ACCUMULATION_STEPS)
        running_iou += iou
        
        if (batch_idx + 1) % ACCUMULATION_STEPS == 0 or (batch_idx + 1) == len(dataloader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()
            
    scheduler.step()
    epoch_loss = running_loss / len(dataloader)
    epoch_iou = running_iou / len(dataloader)
    print(f"Epoch [{epoch+1}/{NUM_EPOCHS}] | LR: {optimizer.param_groups[0]['lr']:.6f} | Loss: {epoch_loss:.4f} | IoU: {epoch_iou:.4f}")

# 6. SAVE ARTIFACTS
torch.save(model.state_dict(), MODEL_SAVE_PATH)
print(f"\nTraining Complete. Model weights saved to {MODEL_SAVE_PATH}")
print("Proceed to execute 3_run_inference.py")