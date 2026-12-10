# Fully Scaled Multi-Output PINNs for Nonlinear Aeroelastic Systems

Python implementation of **Fully Scaled Multi-Output Physics-Informed Neural Networks (PINNs)** for reconstructing nonlinear aeroelastic responses from sparse and noisy observations. This repository contains the numerical examples and computational codes presented in the article below.

> **Paper:** *Fully Scaled Multi-Output PINNs for Nonlinear Aeroelastic Systems with Limited Observations*
> Mohsen Rezaei, Hamed Haddad Khodaparast, Mohammadreza Amoozgar, Kourosh Heidari Shirazi, Touraj Farsadi
>
> [*Aerospace*](https://www.mdpi.com/journal/aerospace) 2026, 13(12), 1124 · MDPI · DOI: [10.3390/aerospace13121124](https://doi.org/10.3390/aerospace13121124)

---

## Abstract

Physics-informed neural networks (PINNs) can reconstruct the nonlinear response of dynamical systems from observations, but training becomes unstable when states and governing operators span very different scales, as in aeroelastic wings. This study proposes a fully scaled PINN in which time, states, derivatives, and governing operators are transformed simultaneously through affine mappings, giving a better-conditioned loss. The formulation is tested on a cubic oscillator: with parameter scales two orders of magnitude apart, scaling reduces the relative errors of displacements and velocities from 5.4–40.4% to 0.5–1.0% at similar training cost, while matching the conventional formulation when scales are comparable. It is applied to a nonlinear pitch–plunge wing section, whose response decays below the linear flutter speed and becomes a limit-cycle oscillation beyond it. The framework captures both regimes from 39 displacement observations with relative errors of 1.1–4.0%, whereas the conventional PINN and the data-driven network show errors above 50% and fail to reconstruct it. Accuracy remains good with few observations, errors grow gradually with synthetic measurement noise, and non-uniform sampling outperforms a uniform grid. Based on simulated observations with known governing equations, including sparse and noisy data, fully scaled PINNs offer a practical route to response reconstruction for nonlinear aeroelastic systems.

**Keywords:** nonlinear aeroelasticity; physics-informed neural networks (PINNs); nonlinear response prediction; data-efficient learning; fully scaled PINN

---

## The Idea in Brief

In aeroelastic problems, plunge displacement (~10⁻³ m) and pitch angle (~10⁻¹ rad) differ by orders of magnitude, and so do the coefficients of the governing equations. A standard PINN then suffers from unbalanced gradients and a badly conditioned loss, and training stalls.

The **fully scaled PINN** removes this imbalance at its root. Time, states, velocities, accelerations, and the governing operators (mass, damping, stiffness, nonlinear terms) are all transformed together through affine maps:

```
q̃ = S_q · q + m_q          t̃ = s_t · t + m_t
M̃ = s_t² · M · S_q⁻¹       C̃ = s_t · C · S_q⁻¹       K̃ = K · S_q⁻¹
f̃_nl = f_nl − K · S_q⁻¹ · m_q
```

The residual, the data loss, and the initial-condition losses are then all evaluated in the same scaled space. The transformation is exact: for a given network function, the scaled residual equals the physical one. The full derivation is in Appendix A of the paper.

The paper does not claim a new scaling principle. Its contribution is the complete, consistent formulation for general second-order multi-DOF nonlinear systems, and a systematic assessment of its effect on coupled nonlinear aeroelastic problems. Scaling is complementary to loss balancing and adaptive weighting and can be combined with them.

---

## Highlights

- **Two-mass system with cubic stiffness.** With parameter scales two orders of magnitude apart (Case 2), relative errors fall from 5.4–40.4% (classic PINN) to 0.5–1.0% (fully scaled PINN) at essentially the same training cost. With comparable scales (Case 1), both formulations perform similarly.
- **Nonlinear pitch–plunge wing section** under quasi-steady aerodynamics. From only 39 displacement observations (no velocity data), the method reconstructs both the decaying response below the linear flutter speed (U = 10 m/s) and the limit-cycle oscillation above it (U = 23 m/s), with relative errors of 1.1–4.0%.
- **Baselines fail on the same problem.** The conventional PINN and the data-driven network show errors above 50%.
- **Dynamics are preserved.** At U = 10 m/s the dominant frequency is reproduced to within 0.01% and the decay rate to within 3%. At U = 23 m/s the limit-cycle amplitude is reproduced to within 1.6%.
- **Parametric studies** on the number of observations (about 30 uniformly spaced points give near-optimal accuracy), measurement noise (error grows gradually, with no abrupt breakdown up to 20%), and sampling strategy (non-uniform sampling outperforms a uniform grid).

### Main results (pitch–plunge section, relative L2 error, physical units)

| U (m/s) | Method | ε(h) % | ε(α) % | ε(ḣ) % | ε(α̇) % |
|:---:|---|:---:|:---:|:---:|:---:|
| 10 | Data-driven NN | 72.8 | 85.2 | 87.5 | 95.3 |
| 10 | Classic PINN | 74.5 | 91.3 | 84.9 | 88.1 |
| 10 | **Fully scaled PINN** | **1.31** | **1.64** | **1.81** | **1.97** |
| 23 | Data-driven NN | 56.8 | 61.3 | 70.1 | 64.6 |
| 23 | Classic PINN | 74.7 | 67.0 | 68.0 | 75.2 |
| 23 | **Fully scaled PINN** | **1.06** | **1.71** | **2.04** | **4.00** |

---

## Repository Structure

Each folder is a self-contained example corresponding to a section of the paper.

| Folder | Content | Paper section |
|---|---|---|
| `mass-spring/` | Nonlinear two-mass system with cubic stiffness (Case 1 and Case 2), classic vs. fully scaled PINN | Section 4.1 |
| `pitch-plunge-2d-u10/` | Pitch–plunge wing section at U = 10 m/s (subcritical, decaying response) | Section 4.2 |
| `pitch-plunge-2d-u23/` | Pitch–plunge wing section at U = 23 m/s (post-flutter, limit-cycle oscillation) | Section 4.2 |
| `pitch-plunge-2d-u10-l2er/` | Training and relative L2 error evaluation at U = 10 m/s | Section 4.2 |
| `pitch-plunge-2d-u10-observed-number-data/` | Effect of the number of observations | Section 4.2.1 |
| `pitch-plunge-2d-u10 -observed-uniform-noisy-data/` | Effect of Gaussian measurement noise | Section 4.2.2 |
| `pitch-plunge-2d-u10-data-distribution/` | Effect of sampling strategy at U = 10 m/s (Uniform Grid, Uniform Random, LHS, Sobol) | Section 4.2.3 |
| `pitch-plunge-2d-u23-data-distribution/` | Effect of sampling strategy at U = 23 m/s | Section 4.2.3 |
| `Code_Construction.txt` | Notes on the construction of the code | — |
| `requirements.txt` | Python dependencies | — |

---

## Installation

The results in the paper were produced with the following environment:

| Item | Version |
|---|---|
| Python | 3.12.7 |
| PyTorch | 2.6.0 |
| CUDA | 12.4 |
| GPU | NVIDIA GeForce GTX 1650 (4 GB) |
| OS | Windows 11 |

A GPU is not required, but training on CPU will be slower.

```bash
# 1. Clone the repository
git clone https://github.com/drrezaeicode/Fully-Scaled-Multi-Output-PINNs-Aeroelasticity.git
cd Fully-Scaled-Multi-Output-PINNs-Aeroelasticity

# 2. (Recommended) create a virtual environment
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

If you want GPU support, install the PyTorch build that matches your CUDA version from the [official PyTorch page](https://pytorch.org/get-started/locally/) before installing the remaining requirements.

---

## Usage

1. Open the folder of the example you want to reproduce (see the table above).
2. Run the Python script (or notebook) inside it. Each example generates the reference solution, trains the network(s), and produces the error metrics and figures.
3. Compare the results with the corresponding tables and figures of the paper.

### Reference training settings

| Setting | Two-mass system | Pitch–plunge section |
|---|---|---|
| Network | MLP 1–128–128–2, tanh | MLP 1–128–128–2, tanh |
| Scaling | Min–Max, t and states → [−1, 1] | Min–Max, t and states → [−1, 1] |
| Optimizer | Adam, 60,000 epochs | Adam (100,000 epochs), then L-BFGS |
| Learning rate | 10⁻³ → 10⁻⁴ (MultiStepLR) | 10⁻³ (constant) |
| Collocation points | 2000 | 6000 |
| Observations | 14 (Case 1), 39 (Case 2) | 39 |
| Reference solver | BDF, rtol = atol = 10⁻⁷ | BDF, rtol = atol = 10⁻⁷ |
| Random seed | 42 | 42 |

Loss weights were tuned manually and are reported in Tables 2 and 5 of the paper.

---

## Scope and Limitations

- Results are based on **simulated observations** of systems with **known governing equations and parameters**. Validation on measured (for example, wind-tunnel) data is planned as future work.
- The loss weights were tuned manually against a reference solution. A systematic sensitivity analysis of the loss weights, and the combination of the scaling with adaptive loss weighting, have not yet been studied.
- The framework was demonstrated on two-degree-of-freedom systems. Higher-dimensional or more strongly coupled aeroelastic configurations (for example, multi-mode wings or unsteady aerodynamics) have not been assessed.
- The reported improvements refer to a comparison with the conventional PINN under identical settings. They should not be read as superiority over PINNs equipped with input/output normalization, residual balancing, adaptive weighting, or extensive hyperparameter tuning.

---

## License and Terms of Use

**This code is free to use.** You are welcome to use, copy, modify, and build on it for academic, educational, and commercial purposes, **provided that you give proper credit to the original work by citing the paper below.**

The software is provided "as is", without warranty of any kind, express or implied. The authors are not liable for any claim, damages, or other liability arising from the use of the code.

---

## How to Cite

If you use this code, or any part of it, in your research, please cite:

**Text**

> Rezaei, M.; Haddad Khodaparast, H.; Amoozgar, M.; Heidari Shirazi, K.; Farsadi, T. Fully Scaled Multi-Output PINNs for Nonlinear Aeroelastic Systems with Limited Observations. *Aerospace* **2026**, *13*(12), 1124. https://doi.org/10.3390/aerospace13121124

**BibTeX**

```bibtex
@article{Rezaei2026FullyScaledPINN,
  title     = {Fully Scaled Multi-Output PINNs for Nonlinear Aeroelastic Systems with Limited Observations},
  author    = {Rezaei, Mohsen and Haddad Khodaparast, Hamed and Amoozgar, Mohammadreza and Heidari Shirazi, Kourosh and Farsadi, Touraj},
  journal   = {Aerospace},
  publisher = {MDPI},
  year      = {2026},
  volume    = {13},
  number    = {12},
  pages     = {1124},
  doi       = {10.3390/aerospace13121124},
  url       = {https://doi.org/10.3390/aerospace13121124}
}
```

---
---

## Software DOI and Archive

The source code and data associated with this research are archived on Zenodo.

**Version:** 1.0.0

**Zenodo DOI:** [10.5281/zenodo.25045144](https://doi.org/10.5281/zenodo.25045144)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25045144.svg)](https://doi.org/10.5281/zenodo.25045144)

For reproducibility and proper citation, please refer to the archived version of the software.
## Acknowledgements

This study was supported by the Scientific and Technological Research Council of Türkiye (TÜBİTAK) under Project No. 125M679.

## Contact

- **Mohsen Rezaei** (first author), School of Mechanical Engineering, Shiraz University, Iran: m.rezaei@shirazu.ac.ir
- **Mohammadreza Amoozgar** (corresponding author), University of Nottingham, UK: m.amoozgar@nottingham.ac.uk

For questions, bug reports, or suggestions, please open an [issue](https://github.com/drrezaeicode/Fully-Scaled-Multi-Output-PINNs-Aeroelasticity/issues) in this repository.
