Boolean indexing (a.k.a. boolean masks)

What it is: using a boolean array (mask) to select elements or rows/columns from another NumPy array.

Basic idea
import numpy as np
arr = np.arange(12).reshape(3,4)
# arr =
# [[ 0  1  2  3]
#  [ 4  5  6  7]
#  [ 8  9 10 11]]

mask = arr > 5              # same shape as arr
print(mask)
# [[False False False False]
#  [False False  True  True]
#  [ True  True  True  True]]

print(arr[mask])            # selects elements where mask True -> 1D array
# [ 6  7  8  9 10 11]

If the boolean mask has the same shape as the array, arr[mask] returns a 1-D array of the selected elements (order: row-major / C-order).

If the boolean mask is 1-D and its length equals the first axis (arr.shape[0]), then arr[mask] selects rows (returns a 2-D array of selected rows).

row_mask = np.array([True, False, True])   # length == 3 (rows)
print(arr[row_mask].shape)  # (2,4): rows 0 and 2 selected

#--MINI PROJECT----##
let’s build that NumPy Image Transformer properly.
1) Theory — what we’ll do & why
Flip (horizontal):
Effect: mirror image left↔right.
Why: simple augmentation that preserves label (a “6” flipped may look like “9” in some datasets — always sanity-check).
How (NumPy): img[:, ::-1] reverses columns. This is vectorized and fast (returns a view with negative stride unless you copy()).

Crop (center):
Effect: extract center square (or region) of image.
Why: simulate zoom/cropping, focus on central features, reduce input size for experiments.
Edge cases: requested crop may be larger than image — we’ll pad instead of crashing.

To-grayscale:
Effect: convert RGB → single-channel intensity.
Why: many classic datasets (like our digits) are grayscale; color-to-gray is common if model expects single-channel input.
How: use weighted sum (luminosity) 0.2989 R + 0.5870 G + 0.1140 B for perceptual correctness (or mean as a quick fallback).

Important practical points:
Flattened vectors (shape (64,)) ↔ images (8,8): always check ndim and shape before transforms.
Dtype & scale: convert to float32 before math; normalize (0–1) where appropriate.
Avoid Python loops — use NumPy vectorized ops for speed.
Return copy() for outputs when you don’t want negative-stride/view surprises.

