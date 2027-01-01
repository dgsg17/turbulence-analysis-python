import numpy as np
import matplotlib.pyplot as plt
from simson_reader import read_from_simson

# Files
files = [
    "field.0500.u",
    "field.1000.u",
    "field.1500.u",
    "field.2000.u"
]

u_all = []

for file in files:
    UVW, P, x, y, z, Re, t = read_from_simson(file)

    # Streamwise velocity
    u = UVW[:, :, :, 0]

    u_all.append(u)

# Convert to numpy array
u_all = np.array(u_all)

# Mean velocity
U_mean = np.mean(u_all, axis=(0,1,3))

# Plot
plt.figure(figsize=(6,4))
plt.plot(U_mean, y, linewidth=2)

plt.xlabel(r'$\langle u \rangle$')
plt.ylabel(r'$y/H$')
plt.title('Mean Streamwise Velocity')
plt.grid(True)

plt.show()