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