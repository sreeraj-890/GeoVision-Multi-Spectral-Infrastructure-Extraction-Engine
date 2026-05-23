import os
from glob import glob
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import rasterio
import timm
import warnings

warnings.filterwarnings("ignore")

print("=== Script 3: Georeferenced Batch Inference ===")

# 1. PATHS
DATA_ROOT = r"C:\Users\sreer\AOI_2_Vegas_Train"
IMAGE_DIR = os.path.join(DATA_ROOT, "MUL")
EXPORT_DIR = os.path.join(DATA_ROOT, "inference_outputs")
MODEL_LOAD_PATH = "geovision_weights.pth"

os.makedirs(EXPORT_DIR, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. REBUILD ARCHITECTURE & LOAD WEIGHTS
class GeospatialSegModel(nn.Module):
    def __init__(self, in_channels=8, num_classes=2):
        super().__init__()
        self.backbone = timm.create_model('resnet18', pretrained=False, features_only=True)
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

model = GeospatialSegModel().to(device)

if not os.path.exists(MODEL_LOAD_PATH):
    raise FileNotFoundError(f"Weights file not found at {MODEL_LOAD_PATH}. Did you run Script 2?")

model.load_state_dict(torch.load(MODEL_LOAD_PATH, map_location=device))
model.eval()
print("Model architecture loaded and weights applied successfully.")

# 3. SELECT UNSEEN IMAGES
all_raw_images = sorted(glob(os.path.join(IMAGE_DIR, "*.tif")))
unseen_images = all_raw_images[-50:] # Grab the last 50 images for a blind test
print(f"Deploying extraction model across {len(unseen_images)} unseen satellite tiles...")

# 4. INFERENCE PIPELINE
processed_count = 0
with torch.no_grad():
    for img_path in unseen_images:
        img_id = os.path.basename(img_path)
        output_pred_path = os.path.join(EXPORT_DIR, f"pred_{img_id}")
        
        with rasterio.open(img_path) as src:
            raw_img = src.read()
            transform = src.transform
            crs = src.crs
            orig_h, orig_w = src.height, src.width
            
        normalized_bands = []
        for band in raw_img:
            valid = band[band > 0]
            if len(valid) == 0:
                normalized_bands.append(np.zeros_like(band, dtype=np.float32))
                continue
            p2, p98 = np.percentile(valid, (2, 98))
            if p98 == p2: p98 += 1e-8
            clipped = np.clip(band, p2, p98)
            normalized_bands.append((clipped - p2) / (p98 - p2))
            
        img_tensor = torch.from_numpy(np.stack(normalized_bands).astype(np.float32)).unsqueeze(0)
        
        h_pad = 256 - orig_h
        w_pad = 256 - orig_w
        padded_tensor = F.pad(img_tensor, (0, w_pad, 0, h_pad), mode='constant', value=0.0).to(device)
        
        logits = model(padded_tensor)
        prediction = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()
        
        # Strip structural padding
        final_mask = prediction[:orig_h, :orig_w].astype(rasterio.uint8)

        # SPATIAL EXPORT
        with rasterio.open(
            output_pred_path, 'w',
            driver='GTiff',
            height=orig_h,
            width=orig_w,
            count=1,
            dtype=final_mask.dtype,
            crs=crs,
            transform=transform,
            compress='lzw'
        ) as dst:
            dst.write(final_mask, 1)
            
        processed_count += 1
        if processed_count % 10 == 0:
            print(f"Processed {processed_count}/{len(unseen_images)} tiles...")

print(f"\nPipeline Complete. {processed_count} Georeferenced maps written to:")
print(EXPORT_DIR)