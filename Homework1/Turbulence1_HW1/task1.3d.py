import numpy as np
import matplotlib.pyplot as plt

from simson_reader import read_from_simson

# ---------------------------------------------------
# Files
# ---------------------------------------------------

files = [
    "field.0500.u",
    "field.1000.u",
    "field.1500.u",
    "field.2000.u"
]

# ---------------------------------------------------
# Store velocity fields
# ---------------------------------------------------

u_list = []
v_list = []
w_list = []

for file in files:

    UVW, P, x, y, z, Re, t = read_from_simson(file)

    u = UVW[:, :, :, 0]
    v = UVW[:, :, :, 1]
    w = UVW[:, :, :, 2]

    u_list.append(u)
    v_list.append(v)
    w_list.append(w)

# Convert to arrays
u_all = np.array(u_list)
v_all = np.array(v_list)
w_all = np.array(w_list)

# ---------------------------------------------------
# Mean velocities
# Average over t, x, z
# ---------------------------------------------------

U_mean = np.mean(u_all, axis=(0,1,3))
V_mean = np.mean(v_all, axis=(0,1,3))
W_mean = np.mean(w_all, axis=(0,1,3))

# ---------------------------------------------------
# Velocity fluctuations
# ---------------------------------------------------

u_fluc = u_all - U_mean[None, None, :, None]
v_fluc = v_all - V_mean[None, None, :, None]
w_fluc = w_all - W_mean[None, None, :, None]

# ---------------------------------------------------
# Reynolds stresses
# ---------------------------------------------------

uu = np.mean(u_fluc * u_fluc, axis=(0,1,3))

vv = np.mean(v_fluc * v_fluc, axis=(0,1,3))

ww = np.mean(w_fluc * w_fluc, axis=(0,1,3))

uv = np.mean(u_fluc * v_fluc, axis=(0,1,3))

uw = np.mean(u_fluc * w_fluc, axis=(0,1,3))

vw = np.mean(v_fluc * w_fluc, axis=(0,1,3))

# ---------------------------------------------------
# Plot Reynolds stresses
# ---------------------------------------------------

plt.figure(figsize=(8,6))

plt.plot(y.flatten(), uu,
         label=r"$\langle u'u' \rangle$",
         linewidth=2)

plt.plot(y.flatten(), vv,
         label=r"$\langle v'v' \rangle$",
         linewidth=2)

plt.plot(y.flatten(), ww,
         label=r"$\langle w'w' \rangle$",
         linewidth=2)

plt.plot(y.flatten(), uv,
         label=r"$\langle u'v' \rangle$",
         linewidth=2)

plt.plot(y.flatten(), uw,
         '--',
         label=r"$\langle u'w' \rangle$",
         linewidth=2)

plt.plot(y.flatten(), vw,
         '--',
         label=r"$\langle v'w' \rangle$",
         linewidth=2)

plt.xlabel(r"$y/H$")
plt.ylabel("Reynolds stress")

plt.title("Reynolds Stress Profiles")

plt.grid(True)
plt.legend()

plt.show()

# ---------------------------------------------------
# Print maximum values
# ---------------------------------------------------

print("Maximum uu =", np.max(np.abs(uu)))
print("Maximum vv =", np.max(np.abs(vv)))
print("Maximum ww =", np.max(np.abs(ww)))
print("Maximum uv =", np.max(np.abs(uv)))
print("Maximum uw =", np.max(np.abs(uw)))
print("Maximum vw =", np.max(np.abs(vw)))