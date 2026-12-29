# AI-Assisted Fluid-Singularity Prototype

A reproducible, CPU-only educational PINN implementation for the scalar boundary-value problem

$$
U''(x) + \lambda x U'(x) + U(x)^2 - 1 = 0,
\qquad -1 \leq x \leq 1,
$$

with exact boundary conditions $U(-1)=U(1)=0$.

The code demonstrates the numerical ingredients used in neural-network searches for self-similar fluid singularities: automatic differentiation, trainable similarity parameters, collocation residuals, residual weighting, and independent dense-grid validation.

> **Scope.** This is not an implementation of the published CCF, IPM, Boussinesq, Euler, or Navier--Stokes experiments. It does not establish a singularity or provide a computer-assisted proof. See [Reproducibility and scope](#reproducibility-and-scope).

The accompanying technical report is [`ai_fluid.pdf`](ai_fluid.pdf), built from [`ai_fluid.tex`](ai_fluid.tex).

## Quick start

Requires Python 3.9 or newer. A virtual environment is recommended:

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Or with [`uv`](https://docs.astral.sh/uv/):

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

The implementation intentionally runs on CPU for a small, portable reproducibility baseline. It uses double precision when invoked from the command line.

## Verification

Run the complete test suite (23 tests):

```bash
PYTHONPATH=. .venv/bin/python -m unittest discover -v -p 'test_*.py'
```

Individual test modules can also be run directly, for example:

```bash
PYTHONPATH=. .venv/bin/python -m unittest -v test_ai_fluid_pinn.py
PYTHONPATH=. .venv/bin/python -m unittest -v test_ccf_pinn.py
PYTHONPATH=. .venv/bin/python -m unittest -v test_ccf_profile.py
PYTHONPATH=. .venv/bin/python -m unittest -v test_ccf_reference.py
```

## Usage

Run a short prototype experiment:

```bash
PYTHONPATH=. .venv/bin/python ai_fluid_pinn.py \
  --steps 500 \
  --collocation-points 256 \
  --width 32 \
  --depth 3 \
  --report-every 100
```

Run the paper-style training pipeline:

```bash
PYTHONPATH=. .venv/bin/python paper_style_pinn.py \
  --adam-steps 20 \
  --adam-batch 32 \
  --lbfgs-steps 3 \
  --resample-every 10
```

Run a short fixed-$\lambda$ CPU training smoke test:

```bash
PYTHONPATH=. .venv/bin/python ccf_train.py \
  --steps 20 --collocation-points 32 --width 8 --depth 2
```

Run the joint positive-$\lambda$ baseline:

```bash
PYTHONPATH=. .venv/bin/python ccf_train.py \
  --train-lambda --steps 20 --collocation-points 32 --width 8 --depth 2
```

## Files

- `ai_fluid_pinn.py` — primary scalar PINN, training configuration, residual, and structured diagnostics.
- `paper_style_pinn.py` — CPU reconstruction of the public training strategy on the same scalar prototype.
- `ccf_pinn.py` — CPU reference implementation of the published local self-similar CCF residual and a periodic spectral Hilbert-transform operator.
- `ccf_profile.py` — CPU compactification and explicitly parameterized structured-profile scaffold.
- `ccf_reference.py` — bounded CPU pipeline connecting the profile to derivatives, Hilbert velocity, and the CCF residual.
- `ccf_train.py` — deterministic fixed-$\lambda$ and joint positive-$\lambda$ CPU training scaffolds for the bounded reference residual.
- `test_ai_fluid_pinn.py` — unit tests for boundary enforcement, automatic differentiation, finite residuals, configuration validation, and diagnostics.
- `test_ccf_pinn.py` — CCF equation and Hilbert-transform tests.
- `test_ccf_profile.py` — compactification, symmetry, envelope, and domain tests.
- `test_ccf_reference.py` — end-to-end bounded reference-pipeline tests.
- `test_ccf_train.py` — fixed-$\lambda$ configuration and training smoke tests.
- `ai_fluid.tex` / `ai_fluid.pdf` — technical reproducibility report and its compiled PDF.
- `prototype_run.txt`, `paper_style_run.txt`, `cpu_run_check.txt` — recorded sample CPU outputs from the scripts above.
- `requirements.txt` — runtime dependencies.
- `.github/workflows/tests.yml` — GitHub Actions CI running the test suite on Python 3.9 and 3.12.

## Building the report

With a TeX installation that includes `pdflatex`:

```bash
pdflatex -interaction=errorstopmode -halt-on-error ai_fluid.tex
pdflatex -interaction=errorstopmode -halt-on-error ai_fluid.tex
```

## Reproducibility and scope

Each training run records the seed, architecture, optimizer settings, device, learned similarity rate, training residual, dense-grid residual, and exact endpoint values. `evaluate()` returns these validation quantities as an immutable `Diagnostics` record, while the command-line interface prints them for archival logs. The final diagnostics must be interpreted as numerical validation of the scalar prototype only; they are not research-paper benchmark values.

For an actual reproduction of the published fluid experiments, the exact equation-specific residuals, domains, symmetries, normalizations, sampling schemes, and supplementary numerical details must be transcribed and independently validated before extending this code.

The current CCF module implements the local equation from Eq. (4) of arXiv:2511.22819v1 and provides a periodic Fourier Hilbert transform for operator testing. The periodic operator is a CPU reference only; it is not yet the paper's infinite-domain compactified discretization.

`ccf_profile.py` now supplies an explicit bounded-coordinate/profile scaffold, but its map and envelope remain documented assumptions until the missing CCF supplementary configuration is recovered.

`ccf_reference.py` connects that scaffold to a differentiable residual evaluation. The training path now uses compactified real-line principal-value quadrature, with finite-interval and periodic operators retained for tests and comparisons. These are diagnostic CPU approximations, not the authors' unavailable production CCF operator.

`ccf_train.py` supports fixed-$\lambda$ training and joint positive-$\lambda$ training. Both modes are composition and optimization smoke tests; neither yet identifies an admissible CCF branch using the paper's origin-regularity or funnel/secant procedures.

## References

1. Y. Wang et al., *Discovery of Unstable Singularities*, arXiv:2509.14185, 2025. <https://arxiv.org/abs/2509.14185>
2. Y. Wang, T. Léger, C.-Y. Lai, and T. Buckmaster, *Resolving Sharp Gradients of Unstable Singularities to Machine Precision via Neural Networks*, arXiv:2511.22819, 2025. <https://arxiv.org/abs/2511.22819>
3. C. Wood, *Using AI, Mathematicians Find Hidden Glitches in Fluid Equations*, Quanta Magazine, January 9, 2026. <https://www.quantamagazine.org/using-ai-mathematicians-find-hidden-glitches-in-fluid-equations-20260109/>

The third-party papers used as background while writing the report are not redistributed in this repository; the arXiv links above are the canonical sources.

## License

Released under the [MIT License](LICENSE).
