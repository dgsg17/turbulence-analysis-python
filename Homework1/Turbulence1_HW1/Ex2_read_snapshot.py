#%%
import h5py as h5
import numpy as np
import os
from matplotlib import pyplot as plt

fname = 'C:\Projects\Turbulence1\ex2\8PIx3PI_1440x161x864_field.6000.h5'
fname = os.path.expanduser(fname)

with h5.File(fname, "r") as snap_file:
    print(list(snap_file.keys()))

    x = np.array( snap_file['x'] ).flatten()
    y = np.array( snap_file['y'] ).flatten()
    z = np.array( snap_file['z'] ).flatten()

    # read x-velocity and permute array
    velx = np.array( snap_file['U'] )
    vely = np.array( snap_file['V'] )
    velz = np.array( snap_file['W'] )

    print(np.shape(velx))
    print('Nx, Ny, Nz: ' , np.size(x) , np.size(y), np.size(z) )

    # The change in size is because the file was originally 
    # written with matlab with uses fortran orderin of arrays, 
    # but is read in python with uses C ordering of arrays
    velx = np.permute_dims(velx,(2,1,0))
    vely = np.permute_dims(vely,(2,1,0))
    velz = np.permute_dims(velz,(2,1,0))


#%% pseudocolor plot at an x-normal plane
ix=0    # x index
plt.figure()
plt.pcolormesh(z,y,velx[ix,:,:],shading='nearest',cmap='seismic')
plt.gca().set_aspect('equal', adjustable='box')
plt.ylim(np.min(y), np.max(y))
plt.xlim(np.min(z), np.max(z))
plt.ylabel('$y/H$')
plt.xlabel('$z/H$')
plt.colorbar()

# %% pseudocolor plot at a z-normal plane
iz=0    # z index
plt.figure()
plt.pcolormesh(x,y,velx[:,:,iz].T,shading='nearest',cmap='seismic')
plt.gca().set_aspect('equal', adjustable='box')
plt.ylim(np.min(y), np.max(y))
plt.xlim(np.min(x), np.max(x))
plt.ylabel('$y/H$')
plt.xlabel('$x/H$')
plt.colorbar()

#%% pseudocolor plot at a y-normal plane
iy=20   # y index
plt.figure()
plt.pcolormesh(x,z,velx[:,iy,:].T,shading='nearest',cmap='seismic')
plt.gca().set_aspect('equal', adjustable='box')
plt.xlim(np.min(x), np.max(x))
plt.ylim(np.min(z), np.max(z))
plt.xlabel('$x/H$')
plt.ylabel('$z/H$')
plt.colorbar()

plt.show()