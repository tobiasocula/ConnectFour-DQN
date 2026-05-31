import numpy as np

a = np.array([-1, -1, -1])
print(np.all(a == -1))

np.random.choice(a, weights=np.ones(3)/3)