import numpy as np
import matplotlib.pyplot as plt
import h5py as h5

from simson_reader import read_from_simson

# =========================================================
# PART 1
# EXERCISE 2 STATISTICS (single HDF5 snapshot)
# =========================================================

fname = r'C:\Projects\Turbulence1\Homework1\Turbulence1_HW1\8PIx3PI_1440x161x864_field.6000.h5'

with h5.File(fname, "r") as snap_file:

    # Coordinates
    x_ex2 = np.array(snap_file['x']).flatten()
    y_ex2 = np.array(snap_file['y']).flatten()
    z_ex2 = np.array(snap_file['z']).flatten()

    # Velocity fields
    velx = np.array(snap_file['U'])
    vely = np.array(snap_file['V'])
    velz = np.array(snap_file['W'])

    # Convert MATLAB ordering to Python ordering
    velx = np.permute_dims(velx, (2,1,0))
    vely = np.permute_dims(vely, (2,1,0))
    velz = np.permute_dims(velz, (2,1,0))

# ---------------------------------------------------------
# Mean velocities from Exercise 2
# Average over x and z
# ---------------------------------------------------------

U_ex2 = np.mean(velx, axis=(0,2))

# ---------------------------------------------------------
# Fluctuations
# ---------------------------------------------------------

u_fluc_ex2 = velx - U_ex2[None,:,None]

# ---------------------------------------------------------
# Reynolds stress
# ---------------------------------------------------------

uu_ex2 = np.mean(u_fluc_ex2 * u_fluc_ex2,
                 axis=(0,2))

# =========================================================
# PART 2
# HOMEWORK 1.3 STATISTICS (multiple snapshots)
# =========================================================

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
    u = UVW[:,:,:,0]

    u_list.append(u)

# Convert list to array
u_all = np.array(u_list)

# ---------------------------------------------------------
# Mean velocity
# Average over time, x and z
# ---------------------------------------------------------

U_hw = np.mean(u_all, axis=(0,1,3))

# ---------------------------------------------------------
# Fluctuations
# ---------------------------------------------------------

u_fluc_hw = u_all - U_hw[None,None,:,None]

# ---------------------------------------------------------
# Reynolds stress
# ---------------------------------------------------------

uu_hw = np.mean(u_fluc_hw * u_fluc_hw,
                axis=(0,1,3))

# =========================================================
# PART 3
# DIFFERENCES
# =========================================================

U_diff = U_hw - U_ex2

uu_diff = uu_hw - uu_ex2

# =========================================================
# PART 4
# PLOTS
# =========================================================

# ---------------------------------------------------------
# Mean velocity comparison
# ---------------------------------------------------------

plt.figure(figsize=(7,5))

plt.plot(y_ex2,
         U_ex2,
         label='Exercise 2',
         linewidth=2)

plt.plot(y.flatten(),
         U_hw,
         '--',
         label='Task 1.3',
         linewidth=2)

plt.xlabel(r'$y/H$')
plt.ylabel(r'$\langle u \rangle$')

plt.title('Comparison of Mean Velocity')

plt.grid(True)
plt.legend()

plt.show()

# ---------------------------------------------------------
# Mean velocity difference
# ---------------------------------------------------------

plt.figure(figsize=(7,5))

plt.plot(y.flatten(),
         U_diff,
         linewidth=2)

plt.xlabel(r'$y/H$')
plt.ylabel('Difference')

plt.title('Difference in Mean Velocity')

plt.grid(True)

plt.show()

# ---------------------------------------------------------
# Reynolds stress comparison
# ---------------------------------------------------------

plt.figure(figsize=(7,5))

plt.plot(y_ex2,
         uu_ex2,
         label='Exercise 2',
         linewidth=2)

plt.plot(y.flatten(),
         uu_hw,
         '--',
         label='Task 1.3',
         linewidth=2)

plt.xlabel(r'$y/H$')
plt.ylabel(r"$\langle u'u' \rangle$")

plt.title('Comparison of Reynolds Stress')

plt.grid(True)
plt.legend()

plt.show()

# ---------------------------------------------------------
# Reynolds stress difference
# ---------------------------------------------------------

plt.figure(figsize=(7,5))

plt.plot(y.flatten(),
         uu_diff,
         linewidth=2)

plt.xlabel(r'$y/H$')
plt.ylabel('Difference')

plt.title('Difference in Reynolds Stress')

plt.grid(True)

plt.show()

# =========================================================
# PRINT MAX DIFFERENCES
# =========================================================

print("Maximum difference in mean velocity =",
      np.max(np.abs(U_diff)))

print("Maximum difference in Reynolds stress =",
      np.max(np.abs(uu_diff)))