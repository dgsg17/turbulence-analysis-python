import numpy as np
import matplotlib.pyplot as plt

# Reynolds number based on x
Re_x = np.logspace(5, 8, 600)

# Laminar skin-friction coefficient
cf_laminar = 0.664 * Re_x**(-1/2)

# Turbulent skin-friction coefficient
cf_turbulent = 0.0593 * Re_x**(-1/5)

# Reynolds number based on momentum thickness
Re_theta = 0.0371 * Re_x**(4/5)

fig, ax1 = plt.subplots(figsize=(10, 6))

ax1.loglog(Re_x, cf_turbulent, 'g-', linewidth=2.0,label=r'Turbulent: $c_f = 0.0593\,Re_x^{-1/5}$')
ax1.loglog(Re_x, cf_laminar, 'm--', linewidth=2.0,label=r'Laminar (Blasius): $c_f = 0.664\,Re_x^{-1/2}$')

# Critical Reynolds number
ax1.axvline(x=5e5, color='k', linestyle=':', linewidth=1.2)
ax1.text(6e5, 3.5e-3,r'$Re_{x,cr}=5\times10^5$',fontsize=9)

ax1.set_xlabel(r'$Re_x = U_\infty x/\nu$', fontsize=13)
ax1.set_ylabel(r'$c_f$', fontsize=13)
ax1.set_xlim([1e5, 1e8])
ax1.grid(True, which='both', linestyle=':', alpha=0.6)
ax1.legend(fontsize=11, loc='upper right')

ax2 = ax1.twiny()
ax2.set_xscale('log')
ax2.set_xlim([Re_theta[0], Re_theta[-1]])
ax2.set_xlabel(r'$Re_\theta = U_\infty\theta/\nu$', fontsize=13)
plt.title(r'Skin-friction coefficient $c_f$ vs $Re_x$ and $Re_\theta$',fontsize=12, pad=15)

plt.tight_layout()
plt.show()