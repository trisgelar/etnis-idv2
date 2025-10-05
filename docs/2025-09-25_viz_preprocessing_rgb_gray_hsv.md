# Preprocessing Visualizations (RGB → Grayscale/HSV)

Date: 2025-09-25

## Side-by-Side Example
```python
import matplotlib.pyplot as plt
import cv2

img = images[0]
gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

fig, ax = plt.subplots(1, 3, figsize=(14, 5))
ax[0].imshow(img); ax[0].set_title('RGB'); ax[0].axis('off')
ax[1].imshow(gray, cmap='gray'); ax[1].set_title('Grayscale'); ax[1].axis('off')
ax[2].imshow(hsv, cmap='hsv'); ax[2].set_title('HSV'); ax[2].axis('off')
savefig('logs/analysis/preprocess_rgb_gray_hsv.png')
```

## HSV Channels (H, S, V)
```python
H, S, V = hsv[...,0], hsv[...,1], hsv[...,2]
fig, ax = plt.subplots(1, 3, figsize=(14, 5))
ax[0].imshow(H, cmap='hsv'); ax[0].set_title('H')
ax[1].imshow(S, cmap='gray'); ax[1].set_title('S')
ax[2].imshow(V, cmap='gray'); ax[2].set_title('V')
savefig('logs/analysis/preprocess_hsv_channels.png')
```


