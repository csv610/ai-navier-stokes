# AI-Assisted Fluid-Singularity Prototype

[![tests](https://github.com/csv610/ai-navier-stocks/actions/workflows/tests.yml/badge.svg)](https://github.com/csv610/ai-navier-stocks/actions/workflows/tests.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch >= 2.5](https://img.shields.io/badge/PyTorch-%E2%89%A52.5-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A reproducible, CPU-only research-education codebase exploring physics-informed neural networks (PINNs) for self-similar fluid equations. It implements the computational ingredients used in neural-network searches for unstable fluid singularities: automatic differentiation, trainable similarity parameters, structured profile ansatzes, residual weighting, and independent dense-grid validation.

The accompanying technical report is [`ai_fluid.pdf`](ai_fluid.pdf), built from [`ai_fluid.tex`](ai_fluid.tex).

> **Research status.** This is an educational reproduction of the public methodology, not a reproduction of the published CCF, IPM, Boussinesq, Euler, or Navier–Stokes experiments. It does not establish a singularity and does not provide a computer-assisted proof. See [Scope and limitations](#scope-and-limitations).

---

## Overview

The project is organized around two tiers of experiments:

| Component | Purpose | Status |
| --- | --- | --- |
| [`ai_fluid_pinn.py`](ai_fluid_pinn.py) | Scalar self-similar PINN prototype with exact boundary conditions and trainable $\lambda$ | Working prototype |
| [`paper_style_pinn.py`](paper_style_pinn.py) | CPU reconstruction of public training ideas ($d_0/d_1/d_2$ losses, adaptive resampling, L-BFGS) | Works on the scalar surrogate |
| [`ccf_pinn.py`](ccf_pinn.py) | Self-similar CCF residual and periodic, finite-interval, and real-line Hilbert-transform references | CPU reference operators |
| [`ccf_profile.py`](ccf_profile.py) | Compactified neural profile with even symmetry and far-field envelope | Explicit scaffold |
| [`ccf_reference.py`](ccf_reference.py) | End-to-end differentiable profile → Hilbert velocity → CCF residual pipeline | Bounded CPU reference |
| [`ccf_train.py`](ccf_train.py) | Fixed-$\lambda$ and joint positive-$\lambda$ training on the reference pipeline | Training smoke tests |
| [`ai_fluid.tex`](ai_fluid.tex) / [`ai_fluid.pdf`](ai_fluid.pdf) | Methodology, equations, verification, and limitations report | Compiled |

---

## Mathematical background

### Scalar prototype

The primary prototype solves the nonlinear boundary-value problem

$$
U''(x) + \lambda x U'(x) + U(x)^2 - 1 = 0,
\qquad -1 \leq x \leq 1,
$$

with exact boundary conditions

$$
U(-1) = U(1) = 0.
$$

The network represents $U_\theta(x)$ with an explicit $(1-x^2)$ factor enforcing the Dirichlet conditions, while $\lambda = e^{\log\lambda}$ is optimized jointly with the network weights. The residual is evaluated by automatic differentiation at fresh collocation points and independently checked on a uniform dense grid.

This equation is a deliberately small pedagogical surrogate. It is **not** the CCF, IPM, Boussinesq, Euler, or Navier–Stokes equation.

### CCF reference pipeline

The CCF module implements the local profile equation from Eq. (4) of Wang et al. (2025), arXiv:2511.22819:

$$
\Omega + \bigl((1+\lambda)y - U\bigr)\Omega_y - \Omega U_y = 0,
\qquad U_y = H[\Omega],
$$

obtained from the Córdoba–Córdoba–Fontelos equation $\theta_t - H[\theta]\theta_x = 0$ with $\omega = \theta_x$.

Because the real line is unbounded, the profile is parameterized in the compactified coordinate

$$
y = \frac{z}{1-z^2}, \qquad -1 < z < 1,
$$

with far-field envelope $(1-z^2)^{\text{tail\_order}}$. The reference pipeline differentiates the profile in $z$, maps derivatives to $y$, evaluates the Hilbert transform with an $O(N^2)$ principal-value quadrature on the compactified grid, integrates $U_y$ to recover $U$, and assembles the CCF residual. Periodic and finite-interval Hilbert transforms are retained for operator validation and comparison.

The compactification, envelope, and discretization are documented assumptions rather than the authors' unavailable production configuration. Results from this pipeline are compositional diagnostics, not CCF branch identifications.

---

## Installation

Requires **Python 3.9 or newer**.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Or with [`uv`](https://docs.astral.sh/uv/):

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Runtime dependencies are PyTorch (`torch>=2.5`) and NumPy (`numpy>=2.0`). The implementation intentionally runs on CPU for a portable, reproducible baseline and uses double precision when invoked from the command line.

---

## Verification

Run the full test suite (23 tests):

```bash
PYTHONPATH=. .venv/bin/python -m unittest discover -v -p 'test_*.py'
```

Individual test modules can also be run directly:

```bash
PYTHONPATH=. .venv/bin/python -m unittest -v test_ai_fluid_pinn.py
PYTHONPATH=. .venv/bin/python -m unittest -v test_ccf_pinn.py
PYTHONPATH=. .venv/bin/python -m unittest -v test_ccf_profile.py
PYTHONPATH=. .venv/bin/python -m unittest -v test_ccf_reference.py
PYTHONPATH=. .venv/bin/python -m unittest -v test_ccf_train.py
```

CI runs the same suite on Python 3.9 and 3.12 via [`.github/workflows/tests.yml`](.github/workflows/tests.yml).

---

## Usage

### Scalar PINN prototype

```bash
PYTHONPATH=. .venv/bin/python ai_fluid_pinn.py \
  --steps 500 \
  --collocation-points 256 \
  --width 32 \
  --depth 3 \
  --report-every 100
```

### Paper-style training reconstruction

```bash
PYTHONPATH=. .venv/bin/python paper_style_pinn.py \
  --adam-steps 20 \
  --adam-batch 32 \
  --lbfgs-steps 3 \
  --resample-every 10
```

This implements the public training structure: separate zeroth-, first-, and second-derivative residual losses, fixed collocation batches, residual-adaptive resampling, an amplitude normalization constraint, Adam pretraining, and CPU L-BFGS refinement. L-BFGS is a practical CPU stand-in for the paper's full-matrix Gauss–Newton phase, not an exact reimplementation.

### CCF reference training

Fixed-$\lambda$ smoke test:

```bash
PYTHONPATH=. .venv/bin/python ccf_train.py \
  --steps 20 --collocation-points 32 --width 8 --depth 2
```

Jointly train a positive $\lambda$:

```bash
PYTHONPATH=. .venv/bin/python ccf_train.py \
  --train-lambda --steps 20 --collocation-points 32 --width 8 --depth 2
```

### Building the report

With a TeX installation that includes `pdflatex`:

```bash
pdflatex -interaction=errorstopmode -halt-on-error ai_fluid.tex
pdflatex -interaction=errorstopmode -halt-on-error ai_fluid.tex
```

---

## Representative outputs

The following CPU smoke runs are recorded in [`prototype_run.txt`](prototype_run.txt), [`paper_style_run.txt`](paper_style_run.txt), and [`cpu_run_check.txt`](cpu_run_check.txt). They verify that training and diagnostics execute end to end; they are **not** research benchmark values.

| Script configuration | Learned $\lambda$ | Max dense residual |
| --- | ---: | ---: |
| `ai_fluid_pinn.py --steps 500 --collocation-points 256 --width 32 --depth 3` | 0.991600 | $1.81 \times 10^{-2}$ |
| `paper_style_pinn.py --adam-steps 20 --adam-batch 32 --lbfgs-steps 3 --resample-every 10` | 1.015879 | $2.62 \times 10^{-1}$ |

For comparison, the research papers report maximum residuals of roughly $10^{-8}$–$10^{-14}$ for their equation-specific, high-precision pipelines on GPU. The gap is expected: those results require equation-specific architecture and normalization choices, compactified infinite domains, multi-stage correction networks, and full-matrix Gauss–Newton optimization that are not implemented here.

---

## Repository layout

```text
.
├── ai_fluid_pinn.py          # Scalar PINN prototype and diagnostics
├── paper_style_pinn.py       # Public-paper-style training on the scalar surrogate
├── ccf_pinn.py               # CCF residual and Hilbert-transform references
├── ccf_profile.py            # Compactified profile scaffold
├── ccf_reference.py          # Differentiable CCF reference pipeline
├── ccf_train.py              # Fixed-/joint-lambda training smoke tests
├── test_*.py                 # Unit and smoke tests (23 tests)
├── ai_fluid.tex              # Technical report source
├── ai_fluid.pdf              # Compiled technical report
├── prototype_run.txt         # Recorded scalar PINN output
├── paper_style_run.txt       # Recorded paper-style output
├── cpu_run_check.txt         # Recorded short runtime check
├── requirements.txt          # Runtime dependencies
├── LICENSE                   # MIT License
└── .github/workflows/tests.yml
```

---

## Scope and limitations

- **Pedagogical surrogate.** The scalar equation and the compactified CCF scaffold are not the published target equations or full experiments.
- **No singularity claim.** A small dense-grid residual is numerical evidence for an approximate solution of the stated surrogate, not a proof of blowup.
- **Unavailable production details.** The exact supplementary residuals, sampling schemes, normalizations, and ansatz configurations are not present in the public arXiv source archive; assumptions made here are documented in module docstrings.
- **CPU reference operators.** The compactified real-line Hilbert transform is an explicit $O(N^2)$ diagnostic discretization, not the authors' production operator.
- **Smoke-test training.** `ccf_train.py` tests composition and optimization only; it does not identify admissible CCF branches using origin-regularity or funnel/secant procedures.
- **Hardware sensitivity.** Numerical results depend on hardware, PyTorch version, random seed, collocation strategy, and precision.

The correct conclusion from a successful prototype run is: *the PINN found a numerically consistent approximate profile for the stated surrogate equation.* It is not that a Navier–Stokes singularity has been proved.

---

## References

1. Y. Wang et al., *Discovery of Unstable Singularities*, arXiv:2509.14185, 2025. <https://arxiv.org/abs/2509.14185>
2. Y. Wang, T. Léger, C.-Y. Lai, and T. Buckmaster, *Resolving Sharp Gradients of Unstable Singularities to Machine Precision via Neural Networks*, arXiv:2511.22819, 2025. <https://arxiv.org/abs/2511.22819>
3. C. Wood, *Using AI, Mathematicians Find Hidden Glitches in Fluid Equations*, Quanta Magazine, January 9, 2026. <https://www.quantamagazine.org/using-ai-mathematicians-find-hidden-glitches-in-fluid-equations-20260109/>

The third-party papers used as background while writing the report are not redistributed in this repository; the arXiv links above are the canonical sources.

---

## License

Released under the [MIT License](LICENSE).
