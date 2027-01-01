import numpy as np
import matplotlib.pyplot as plt

from simson_reader import read_from_simson

# ---------------------------------------------------
# Read files
# ---------------------------------------------------

files = [
    "field.0500.u",
    "field.1000.u",
    "field.1500.u",
    "field.2000.u"
]

u_list = []

for file in files:

    UVW, P, x, y, z, Re, t = read_from_simson(file)

    # Streamwise velocity
    u = UVW[:, :, :, 0]

    u_list.append(u)

# Convert to numpy array
u_all = np.array(u_list)

# Shape:
# (Nt, Nx, Ny, Nz)

# ---------------------------------------------------
# Mean velocity
# ---------------------------------------------------

U_mean = np.mean(u_all, axis=(0,1,3))

# ---------------------------------------------------
# Method 1:
# <u'u'>
# ---------------------------------------------------

u_fluc = u_all - U_mean[None,None,:,None]

uu_1 = np.mean(u_fluc * u_fluc,
               axis=(0,1,3))

# ---------------------------------------------------
# Method 2:
# <u²> - <u>²
# ---------------------------------------------------

u2_mean = np.mean(u_all * u_all,
                  axis=(0,1,3))

uu_2 = u2_mean - U_mean**2

# ---------------------------------------------------
# Difference
# ---------------------------------------------------

difference = uu_1 - uu_2

# ---------------------------------------------------
# Plot comparison
# ---------------------------------------------------

plt.figure(figsize=(7,5))

plt.plot(y.flatten(),
         uu_1,
         label=r"$\langle u'u' \rangle$",
         linewidth=2)

plt.plot(y.flatten(),
         uu_2,
         '--',
         label=r"$\langle u^2 \rangle - \langle u \rangle^2$",
         linewidth=2)

plt.xlabel(r"$y/H$")
plt.ylabel("Value")

plt.title("Comparison of Reynolds Stress Definitions")

plt.grid(True)
plt.legend()

plt.show()

# ---------------------------------------------------
# Plot difference
# ---------------------------------------------------

plt.figure(figsize=(7,5))

plt.plot(y.flatten(),
         difference,
         linewidth=2)

plt.xlabel(r"$y/H$")
plt.ylabel("Difference")

plt.title("Difference Between the Two Definitions")

plt.grid(True)

plt.show()

# ---------------------------------------------------
# Print maximum error
# ---------------------------------------------------

print("Maximum absolute difference =",
      np.max(np.abs(difference)))