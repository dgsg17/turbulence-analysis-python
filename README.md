# Turbulence Analysis with Python

Most flows in engineering are turbulent: air over a car, water in a pipe, coolant in a heat exchanger. This repository shows what I learned in the **Turbulence I** course of my Master's at FAU Erlangen-Nürnberg, and the Python code I used to put it into practice.

<table>
  <tr>
    <td align="center"><img src="figures/mean_velocity.png" width="400"><br><sub>Mean velocity across the channel</sub></td>
    <td align="center"><img src="figures/reynolds_stresses.png" width="400"><br><sub>Reynolds stresses across the channel</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="figures/stress_balance_Re950.png" width="400"><br><sub>Viscous and turbulent stress in a channel</sub></td>
    <td align="center"><img src="figures/turbulent_energy_budget_Re950.png" width="400"><br><sub>Turbulent energy budget</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="figures/mean_energy_budget_Re950.png" width="400"><br><sub>Mean flow energy budget</sub></td>
    <td align="center"><img src="figures/skin_friction.png" width="400"><br><sub>Laminar and turbulent skin friction</sub></td>
  </tr>
</table>

## What I learned

- **Chaos and sensitivity:** why a tiny change in the starting conditions leads to a completely different flow later, and why turbulence is therefore studied with statistics
- **Flow stability:** how small disturbances grow or die out, and how this leads to transition from laminar to turbulent flow
- **Averaging:** how to split a flow into a mean and a fluctuating part, and in which directions it makes sense to average
- **Reynolds stresses:** how turbulent fluctuations transport momentum and act like an extra stress on the mean flow
- **Near-wall turbulence:** why viscosity dominates at the wall and turbulence takes over further away
- **Energy budgets:** how energy moves from the mean flow into turbulence and is finally lost as heat
- **Boundary layers:** how skin friction changes along a flat plate for laminar and turbulent flow

## What I implemented

| Topic | Code | Result |
|---|---|---|
| Mean velocity | `task1.3c.py` | Velocity profile across a channel, averaged over four 3D simulation snapshots |
| Reynolds stresses | `task1.3d.py` | All six stress components across the channel |
| Comparison of datasets | `task1.3e.py` | Mean velocity and stress compared with a second simulation |
| Check of the method | `task1.3f.py` | The same stress calculated in two ways, to confirm that they agree |
| Skin friction | `aerotask8.py` | Laminar and turbulent friction plotted against Reynolds number |

The `task1.3` files are in `Homework1/Turbulence1_HW1`, and `aerotask8.py` is in `Homework1`.

I also worked with a notebook from the course, `Homework2/hw2_reader.ipynb`, to study the energy budgets in channel flow.

## Main findings

- **The mean velocity profile is flat in the middle and steep at the walls.** Turbulent mixing evens out the velocity in the centre, so most of the change happens in a thin layer near each wall.
- **The strongest fluctuations are in the flow direction,** with sharp peaks close to both walls.
- **The shear stress ⟨u'v'⟩ changes sign at the centre,** and the two components ⟨u'w'⟩ and ⟨v'w'⟩ stay close to zero, as expected from symmetry. Small differences between the two halves remain because only four snapshots were averaged.
- **Near the wall, two stresses share the work.** Viscous stress is strongest at the wall, and turbulent stress takes over further out. Their sum follows a straight line.
- **About 54% of the supplied energy feeds turbulence.** The other 46% is lost directly through the viscosity of the mean flow (channel flow at Re_τ ≈ 950).
- **Turbulence is produced very close to the wall,** with a peak at about y⁺ = 11.
- **Turbulent flow causes much more friction** than laminar flow at the same Reynolds number.

## Tools

Python, NumPy, Matplotlib, h5py, Jupyter

## How to run

```bash
pip install "numpy>=2.0" matplotlib h5py jupyter
python Homework1/aerotask8.py
```

The `task1.3` scripts need large simulation files that are not included here. The notebook uses the public [UPM channel flow data](https://torroja.dmt.upm.es/channels/data/statistics/) (Hoyas and Jiménez, 2008).

<sub>Course material: the simulation snapshots, the file readers and the energy budget notebook were provided by the course.</sub>
