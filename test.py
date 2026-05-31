import numpy as np

a = np.array([
    [1, 2, 5],
    [3, 4, 2]
])

flat_index = np.argmax(a)
multi_dim_index = np.unravel_index(flat_index, a.shape)

print(multi_dim_index)  # Output: (1, 1)