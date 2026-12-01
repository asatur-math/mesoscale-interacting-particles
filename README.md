# A mesoscale model of particle-reinforced composites with interacting particles

Code accompanying the paper *A mesoscale model of particle-reinforced composites with interacting particles* (As. Zh. Khurshudyan).

Each particle carries stress, thermal-stress and heat dipoles. Their effective fields are found from a self-consistent (Foldy–Lax) system with ball-averaged Kelvin and Laplace kernels. Interactions renormalise the coefficients of the Dirac functions in the material parameters.

## Requirements
- Python 3.9 or later.
- `pip install -r requirements.txt`.
- The finite-element references (`fe_*.py`, `cell.py`, `fe3d.py`) also need gmsh, scikit-fem and pyamg, and 4–6 GB of memory.

## Model
| file | content |
|---|---|
| `tensors.py` | Mandel notation, Hill tensor, dipole tensors of a sphere. |
| `interact.py` | Kelvin and Laplace kernels with the R²/10 ball-averaging correction, the thermoelastic coupling kernel, the interaction system for clusters (`solve_cluster`), and the lattice formula for cubic arrays (`lattice_Q`, `lattice_effective`). Run `python interact.py` for the kernel checks. |
| `beam_interact.py` | Smeared-cell (structural) form of the system: sparse, mixed particle types, complex (viscoelastic) moduli, lateral condition (`lateral="yz"`), beam section stiffnesses. |
| `conduct_interact.py` | Conduction part of the smeared-cell system (cell conductivities). |

## Applications
| file | content |
|---|---|
| `app_beam.py` | Dense beam designs under a moving load; immovable ends: backbone, thermal buckling and postbuckling. |
| `app_ve.py` | Damping designs (SiC and viscoelastic particles) under a train of loads. |
| `app_transient.py` | Transient temperature field and thermal deformation of a locally heated beam, without and with interactions. Figures: `p3_figs_transient.py`. |

## Finite-element references and figures
- `fe_pairs.py`, `run_pairs.py`, `compare_pairs.py`: pairs and clusters of particles.
- `fe_slice.py`: beam-section slices.
- `p3_*.py`: tables (`tables/`) and figures (`figures/`) from the results (`results/`, `*.json`).
