import numpy as np
import matplotlib.pyplot as plt

positions = np.arange(0, 100)

values = np.sin(positions/10)

plt.plot(values)
plt.title("Sinusoidal Positional Encoding")

plt.show()