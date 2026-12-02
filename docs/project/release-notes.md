# Release notes

Source: https://pianistpy.com/docs/project/release-notes

## Ver. 1.0.2

### New features

- `LosTable(model, losvd=False)` builds the line-of-sight table without the line-of-sight velocity
distributions. `sigma_r`, `sigma_t`, `pdf_v`, `sigma_los` and `sigma_los_aperture` do not read them
and accept a table built this way; for the model of [Representative computing time](https://pianistpy.com/docs/start/computing-time), the build takes 9.0 s
instead of 13 min. `losvd`, `aperture_losvd` and `ProjectedSampler` read the velocity distributions and
raise `InputError` for a `LosTable(model, losvd=False)` input. As of ver. 1.0.2, the default is
`losvd=True`.

- `Model.evaluate` returns the distribution function of a model at arbitrary values of \(\mathcal{K}\), as
`DistributionFunction.evaluate` does for an untruncated distribution function. In ver. 1.0.1, a model gave its
distribution function only at the nodes of its table (`Model.table`).

- `losvd` called with a model, in place of a `LosTable`, now computes only the rows of the line-of-sight table
near the requested projected radii. In ver. 1.0.1, the same call built the whole table first.

- The lengths of an `Aperture` (`r_off`, `r_ap`, `side_x`, `side_y`) accept an Astropy quantity of any
unit of length, for a model or `Data` in the physical unit system.

### Changes

- The radius of a circular aperture is `r_ap` (\(R_{\rm ap}\) of [Chiang+(2026d)](https://arxiv.org/abs/2610.28758)). The former name `r_ape` is
accepted with a `DeprecationWarning` and is planned to be removed in ver. 1.1.0.

- `sigma_los_aperture` given a `LosTable` returns the same value as `sigma_los_aperture` given the model,
the surface-density weighted average of \(\sigma_{\rm los}^2\). In ver. 1.0.1, the call given a
`LosTable` took the second moment of the aperture’s velocity distribution; the two values differ by
\(3\times10^{-7}\) at most. For the model of [Representative computing time](https://pianistpy.com/docs/start/computing-time), the call given a `LosTable`
takes 2.27 ms, against 13 s in ver. 1.0.1.

- An Astropy quantity given outside the physical unit system raises `InputError` that names the argument.

- Where the log-likelihood is minus infinity, the gradient of the log-likelihood is zero. Gauss-Hermite moments
at projected radii beyond the last row of the model’s table give a log-likelihood of minus infinity, as
`"sigma_los"` data do.

- At anisotropy parameters where the model of a free component cannot be built, `Likelihood` returns minus
infinity and `Differentiable` returns NaN, each with a zero gradient.

- The tier that `pdf_v` reports at a radius is the worse of the tier of the checks of `pdf_v` and the tier of
the model.

- The minimum versions of JAX and SymPy are 0.7.2 and 1.3 (0.6.0 and 1.2 in ver. 1.0.1). With the earlier minimums, a
few tests of the suite fail, and JAX 0.6.0 can refuse to draw particles from the second session on.

### Fixes

- `likelihood` and `log_likelihood` return the right value for `"sigma_los"` data at the outermost projected
radius of the model’s table. In ver. 1.0.1, such data could take a model dispersion of zero, with no error.

- The gradients through the table of a model whose distribution function has no central form (for example a
constant central anisotropy of 0.5) are finite. In ver. 1.0.1, the gradient at the table’s top node was NaN.

- After a parallel process ends during a call, the call raises `WorkerError` and the next call on the same
table is served. In ver. 1.0.1, the next call could wait without end.

- The accuracy tables of truncated models now properly account for rounding error; the tables of ver. 1.0.0 and
1.0.1 are regenerated accordingly ([Accuracy by release](https://pianistpy.com/docs/project/accuracy)).

### Known limitations

- With binned velocity distributions or Gauss-Hermite moments in apertures in the data, a fit holds the length
scale fixed at the model’s own: any other length scale gives a log-likelihood of minus infinity.

- The derivative of the distribution function in \(\beta_{\rm c}\) from `make_inversion_rows` and
`make_inversion_table` can depend on the order of the calls, by a relative \(8.6\times10^{-7}\) and
\(2.7\times10^{-5}\) in the two cases measured. The docstring of `make_inversion_rows` in ver. 1.0.1
stated that the derivative does not depend on earlier calls.

- After a parallel process fails to start, every later call on the same table raises `WorkerError`. Building
the table again restores the calls.

## Ver. 1.0.1

### New features

- `DistributionFunction.evaluate` returns the distribution function at given values of \(\mathcal{K}\).

- `round_trip` integrates a distribution function to its density, solves the Poisson equation for the potential,
and reports the relative difference from the input density profile at each radius.

- A model’s profile continues inside its innermost tabulated radius by the inner series of its input density,
corrected to first order for the truncation; the particle sampler reads the same series.

### Changes

- The energy-like variable is written \(\mathcal{K}\) throughout: in docstrings, messages and generated tables,
and in the names `EnergyGrid` (now `KGrid`), `n_energy_nodes` and `energy_layer_ratio` (now `n_k_nodes`
and `k_layer_ratio`), the timing stage `"energy_grid"` (now `"k_grid"`) and the accuracy files’ column
“lowest energy of the support” (now “lowest K of the support”). Likewise `"edge_law"` is `"boundary_form"`,
and “edge law”, “Kepler form”, “truncation energy” and “Poisson solve” read “boundary form”, “point-mass
(Keplerian) potential”, “truncation value” and “Poisson solver”. Every former name is accepted through ver. 1.0.x
and planned to be removed in ver. 1.1.0; the known limitations of ver. 1.0.0 stand.

## Ver. 1.0.0

The initial public release of PIANISTpy, described in [Chiang+(2026d)](https://arxiv.org/abs/2610.28758).

### Known limitations

- Spherical, non-rotating systems with a double-power-law input density profile.

- One density profile per potential ([Upcoming features](https://pianistpy.com/docs/project/upcoming-features)).

- Gradients in the anisotropy parameters are available only for Method II models, whose input density profile
is the truncated density profile of another model. A Method I truncated model raises
`InputError`. Separately, for Cuddeford-Osipkov-Merritt (COM) Type II models, the
distribution function and every observable have no gradient in the anisotropy parameters
([End-to-end differentiability](https://pianistpy.com/docs/guide/differentiability)).

- With `Settings(check_rows=True)`, the gradient of `losvd` and `aperture_losvd` recomputes each row of
the line-of-sight table that the gradient reads and requires the recomputed row to equal the stored row bit for
bit, and a JAX copy of the row’s computation to reproduce the row to \(10^{-12}\) of the row’s largest
value. On a GPU, whose order of summation does not promise the same bits, the comparison can fail a row and the
gradient raises `ResultError` instead of returning an inexact value ([Differentiable observables](https://pianistpy.com/docs/guide/differentiable)). The
default, `check_rows=False`, recomputes and compares no row.

- The derivative of `losvd` and `aperture_losvd` through the line-of-sight table takes minutes to hours
([Differentiable observables](https://pianistpy.com/docs/guide/differentiable)).

Dependencies: the standard and the minimum versions are listed on [Install](https://pianistpy.com/docs/start/install).
