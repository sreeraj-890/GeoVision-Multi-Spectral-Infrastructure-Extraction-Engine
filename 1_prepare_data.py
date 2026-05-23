import os
from glob import glob
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
import warnings

# Suppress standard geospatial warnings for cleaner terminal output
warnings.filterwarnings("ignore")

print("=== Script 1: Geospatial Rasterization Engine ===")

# 1. ABSOLUTE PATH CONFIGURATIONS
DATA_ROOT = r"C:\Users\sreer\AOI_2_Vegas_Train"
IMAGE_DIR = os.path.join(DATA_ROOT, "MUL")
GEOJSON_DIR = os.path.join(DATA_ROOT, "geojson", "buildings")
MASK_DIR = os.path.join(DATA_ROOT, "generated_masks")

os.makedirs(MASK_DIR, exist_ok=True)

def create_binary_mask(raster_path, vector_path, output_mask_path):
    with rasterio.open(raster_path) as src:
        transform = src.transform
        out_shape = (src.height, src.width)
        crs = src.crs

    if os.path.exists(vector_path) and os.path.getsize(vector_path) > 0:
        gdf = gpd.read_file(vector_path)
    else:
        gdf = gpd.GeoDataFrame(geometry=[])

    if gdf.empty:
        mask = np.zeros(out_shape, dtype=np.uint8)
    else:
        shapes = ((geom, 1) for geom in gdf.geometry if geom.is_valid)
        mask = rasterize(
            shapes=shapes,
            out_shape=out_shape,
            transform=transform,
            fill=0,
            dtype=rasterio.uint8
        )

    with rasterio.open(
        output_mask_path, 'w',
        driver='GTiff',
        height=out_shape[0],
        width=out_shape[1],
        count=1,
        dtype=mask.dtype,
        crs=crs,
        transform=transform,
        compress='lzw'
    ) as dst:
        dst.write(mask, 1)

# 2. RUN BULK PRE-PROCESSING
image_files = sorted(glob(os.path.join(IMAGE_DIR, "*.tif")))
print(f"Found {len(image_files)} raw multi-spectral satellite images.")

processed_count = 0
for img_path in image_files:
    file_name = os.path.basename(img_path)
    img_id = file_name.replace("MUL_", "").replace(".tif", "")
    
    geojson_options = [
        os.path.join(GEOJSON_DIR, f"Geo_{img_id}.geojson"),
        os.path.join(GEOJSON_DIR, f"buildings_{img_id}.geojson"),
        os.path.join(GEOJSON_DIR, f"Train_Building_{img_id}.geojson"),
        os.path.join(GEOJSON_DIR, f"{img_id}.geojson")
    ]
    
    selected_geojson = next((opt for opt in geojson_options if os.path.exists(opt)), None)
    output_mask_path = os.path.join(MASK_DIR, f"mask_{img_id}.tif")
    
    create_binary_mask(img_path, selected_geojson if selected_geojson else "", output_mask_path)
    
    processed_count += 1
    if processed_count % 500 == 0:
        print(f"Processed {processed_count}/{len(image_files)} masks...")

print(f"Success. Generated {processed_count} georeferenced binary masks.")
print("Proceed to execute 2_train_engine.py")