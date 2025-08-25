import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter

# --- PARAMETERS YOU'LL CHANGE FOR EXPERIMENTS ---
INPUT_FOLDER = "input_images"
OUTPUT_FOLDER = "output_images"
MEDIAN_SIZE = 3        # try 3, 5, 7
GAMMA_POW = 1.5        # try 0.5, 1.0, 2.0

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

def gamma_correction(image, gamma):
    norm = image.astype(np.float32) / 255.0
    corrected = np.power(norm, gamma)
    return np.uint8(np.clip(corrected * 255.0, 0, 255))

# Process each image
for fname in os.listdir(INPUT_FOLDER):
    if fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")):
        in_path = os.path.join(INPUT_FOLDER, fname)
        img_bgr = cv2.imread(in_path)
        if img_bgr is None:
            print(f"Skipping unreadable file: {fname}")
            continue

        # 1) Grayscale
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        # 2) Median Filtering
        denoised = median_filter(gray, size=MEDIAN_SIZE)

        # 3) Gamma Transformation
        enhanced = gamma_correction(denoised, GAMMA_POW)

        # Show intermediate results
        plt.figure(figsize=(12, 6))
        plt.subplot(1, 4, 1); plt.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)); plt.title("Original"); plt.axis("off")
        plt.subplot(1, 4, 2); plt.imshow(gray, cmap="gray"); plt.title("Grayscale"); plt.axis("off")
        plt.subplot(1, 4, 3); plt.imshow(denoised, cmap="gray"); plt.title(f"Median (size={MEDIAN_SIZE})"); plt.axis("off")
        plt.subplot(1, 4, 4); plt.imshow(enhanced, cmap="gray"); plt.title(f"Gamma={GAMMA_POW}"); plt.axis("off")
        plt.tight_layout()
        plt.show()

        # Save final enhanced image
        out_name = f"enhanced_m{MEDIAN_SIZE}_g{GAMMA_POW}_{fname}"
        out_path = os.path.join(OUTPUT_FOLDER, out_name)
        cv2.imwrite(out_path, enhanced)
        print(f"Saved: {out_path}")

print("Done. Check the output_images folder.")
