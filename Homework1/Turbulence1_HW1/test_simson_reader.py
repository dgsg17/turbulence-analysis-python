#%%
import numpy as np
from matplotlib import pyplot as plt
import simson_reader as sr

#%%
filename_u   = './field.1500.u'

UVW, P, x, y, z, Re, t = sr.read_from_simson(filename_u)

plt.figure(1)
plt.pcolor(np.squeeze(x),np.squeeze(y),UVW[:,:,0,0].T,shading='nearest',cmap='jet')
plt.colorbar()
plt.axis('equal')
plt.show()
