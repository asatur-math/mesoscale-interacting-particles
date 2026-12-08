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

## Comparison with experiments (`experiments/`)
Glass spheres in epoxy, measured Young's modulus and Poisson's ratio up to 50 vol% (J. C. Smith, J. Res. NBS 80A (1976) 45-49).
| file | content |
|---|---|
| `smith_data.py` | The measured data (both series) and the constituent properties. |
| `smith_model.py` | Non-interacting and Mori-Tanaka estimates; random hard-sphere packings; the interaction system on a spherical sample and the effective stiffness. |
| `run_random.py` | Interaction model on random packings, e.g. `python run_random.py 0.05 1500 2` (aged) and `python run_random.py 0.05 1500 1 2.68` (fresh). |
| `smith_fig.py` | Figure `figures/experiments_smith.pdf` and error statistics `smith_errors.json`. |

Spherical pores on SC/BCC/FCC lattices in printed ABS (Kowalczyk-Gajewska et al., Arch. Civ. Mech. Eng. 24 (2024) 34).
| file | content |
|---|---|
| `pores_model.py` | Lattice samples, interaction system, directional Young's moduli. |
| `pores_run.py` | Model, Mori-Tanaka and measured values for every tested specimen (`pores_results.json`). |
| `pores_curves.py` | Model curves for each lattice (`pores_curves.json`). |
| `pores_fe.py` | Resolved unit cells (loading along the cube edge), `pores_fe.json`. |
| `pores_fig.py` | Figure `figures/experiments_pores.pdf`. |

## Finite-element references and figures
- `fe_pairs.py`, `run_pairs.py`, `compare_pairs.py`: pairs and clusters of particles.
- `fe_slice.py`: beam-section slices.
- `p3_*.py`: tables (`tables/`) and figures (`figures/`) from the results (`results/`, `*.json`).
