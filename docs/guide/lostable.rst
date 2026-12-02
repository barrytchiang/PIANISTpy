Line-of-sight table
===================

:class:`pianistpy.LosTable`, :func:`pianistpy.losvd`, :func:`pianistpy.sigma_los`,
:func:`pianistpy.sigma_los_aperture`, :func:`pianistpy.sigma_r`, :func:`pianistpy.sigma_t`, :func:`pianistpy.pdf_v`

``LosTable(model)`` computes, once, everything the observables of a model read:

- the intrinsic dispersion profile (:doc:`sigma_r`);
- the surface density :math:`\Sigma(R_{\rm 2D})` and the line-of-sight dispersion
  :math:`\sigma_{\rm los}(R_{\rm 2D})` over projected radius;
- the line-of-sight velocity distributions :math:`D(R_{\rm 2D}, V_{\rm los})` (:doc:`losvd`), one row per projected
  radius, from the center outward.

``LosTable(model, losvd=False)`` computes the dispersion profile, the surface density and the line-of-sight
dispersion only, without the line-of-sight velocity distributions, and needs no ``if __name__ == "__main__":`` guard. Its accuracy report,
``table.validation``, holds no check: the six checks of a table (Accuracy report below) are checks of the velocity
distributions. As of ver. 1.0.2, the default is ``losvd=True``, and ``losvd``, ``aperture_losvd`` and
``ProjectedSampler`` raise :class:`~pianistpy.InputError` for a table built with ``losvd=False``. In a later
version the default is planned to become ``False``, with those three calls building the velocity distributions they
read.

Every observable function accepts a ``LosTable`` in place of the model. A call given the model computes the
projection each time; a call given the table reads it. Build a table when the same model is asked for several
observables, or for one observable many times, as in a fit or on a grid of apertures. As in |paper|, the
dispersion inside an aperture is the surface-density weighted average of :math:`\sigma_{\rm los}^2`. A centered
circular aperture of radius :math:`R_{\rm ap}` gives

.. math::

   \overline{\sigma}_{\rm los}^2(R_{\rm ap}) =
   \frac{\int_0^{R_{\rm ap}} \Sigma(R_{\rm 2D})\,\sigma_{\rm los}^2(R_{\rm 2D})\,R_{\rm 2D}\,{\rm d}R_{\rm 2D}}
   {\int_0^{R_{\rm ap}} \Sigma(R_{\rm 2D})\,R_{\rm 2D}\,{\rm d}R_{\rm 2D}},

and an offset circular aperture or a rectangular aperture gives the same average over its own area.
:func:`~pianistpy.sigma_los_aperture` computes this average from :math:`\sigma_{\rm los}` and the surface density,
never from the velocity distributions:

- Given the model, ``sigma_los_aperture`` computes :math:`\sigma_{\rm los}` only at the projected radii inside the
  aperture.
- Given the table, ``sigma_los_aperture`` reads :math:`\sigma_{\rm los}` from the table, with or without velocity
  distributions in the table, and returns the same value as given the model.

``aperture_losvd`` gives the aperture's velocity distribution, the table's rows averaged over the aperture with the
surface density as the weight; the second moment of that distribution is compared with
:math:`\overline{\sigma}_{\rm los}^2` in the distribution's accuracy report.

Arguments and units
-------------------

``LosTable(model)`` takes a :class:`~pianistpy.Model` of one component or a superposition
(:func:`~pianistpy.superpose`). For a superposition, the ``LosTable`` holds one table per component in ``parts``,
and reads each with its component's weight.

The table is computed in internal units, at the model's own settings. ``table.to("physical", ...)`` recomputes
nothing. ``table.to`` returns the same tables presented in the units of ``model.to("physical", ...)``, and the
observables read from the returned table take and return quantities in those units.

The rows are computed in parallel processes. In a script, build the table under ``if __name__ == "__main__":``, as
Python's ``multiprocessing`` requires. A call of :func:`~pianistpy.losvd` or :func:`~pianistpy.aperture_losvd` on a
model, and a :class:`~pianistpy.ProjectedSampler` given a model, also compute rows of the table and need the same
``if __name__ == "__main__":`` guard. A notebook or an interactive session needs no ``if __name__ == "__main__":``
guard. If a parallel process ends during the computation, the call raises ``pianistpy.exceptions.WorkerError`` at
once and states the cause. The usual cause is that the machine ran out of memory. Fewer cores
(:func:`~pianistpy.set_cores`) lower the memory that the call uses.

The table holds:

- ``model``, the model the table was built from;
- ``profile`` (the intrinsic dispersion profile), ``projected`` (the surface density and the line-of-sight
  dispersion over projected radius), ``kept`` (the ranges of projected radius of the velocity quadrature) and
  ``table`` (the line-of-sight velocity distributions), each of the first component for a superposition;
- ``validation``, the table's accuracy report;
- ``parts``, one table per component.

Range of the rows
-----------------

The rows stop at the first row beyond which less than ``losvd.outer_mass_share`` of the model's total projected
mass lies. The default is :math:`10^{-6}`. ``Settings(losvd={"outer_mass_share": 0})`` keeps the
rows to the model's edge.

By default the rows start at the innermost radius of the dispersion profile. The setting
``losvd.innermost_read_radius`` sets the smallest projected radius the table will be read at. The rows then start
at the last row inside the projected radius within which :math:`10^{-6}` of the projected mass inside
``innermost_read_radius`` lies. An aperture's integral then starts at the table's first row. Each row kept is
identical to the row at the same projected radius of a table built with ``innermost_read_radius`` and
``outer_mass_share`` set to 0.

A read at a point whose projected radius is smaller than the first row's radius or larger than the last row's
radius raises :class:`~pianistpy.InputError`. The exception is a table of a spatially finite model whose rows reach
the model's edge (``losvd.outer_mass_share`` set to 0): such a table is read up to the edge. The error message
gives the radius of the end row and the setting that moves it (``losvd.outer_mass_share`` or
``losvd.innermost_read_radius``). An aperture that lies wholly outside the rows, and a centered circular aperture
whose radius does not exceed the first row's radius or reaches beyond the last row's radius, raise
:class:`~pianistpy.InputError`. An aperture whose part inside the first row's radius carries more than
:math:`10^{-6}` of the aperture's weight also raises :class:`~pianistpy.InputError`; for a table whose first row
was moved outward by ``losvd.innermost_read_radius``, the message gives the radius of the smallest centered
circular aperture that the table computes to a relative error of :math:`10^{-6}`. An aperture that reaches inside
the first row's radius needs the projected mass inside that radius, which the table estimates from the surface
density's slope between its first two rows; where that slope, :math:`-{\rm d}\ln\Sigma/{\rm d}\ln R_{\rm 2D}`, is
not below 2, that estimate diverges and the call raises :class:`~pianistpy.AccuracyError`.

Accuracy report
---------------

The table adds rows until the interpolation between rows meets the tolerance of the model's settings. Every row is
checked against the surface density and the line-of-sight dispersion, both computed without the row. The report ``table.validation`` of a table built with ``losvd=True`` holds six checks, each with its relative error
and the radius where it is worst:

- ``norm``: each row's integral against the surface density;
- ``second_moment``: each row's second moment against the projected dispersion;
- ``unjudged``: infinite if a row where the surface density is positive could not be checked, and 0 otherwise;
- ``t_converged``: infinite if the integral of a row along the line of sight did not converge, and 0 otherwise;
- ``certificate``: the table's estimate of its error between rows;
- ``layer_floor``: the error floor of the integration toward zero angular momentum. The floor is nonzero only for a
  central anisotropy :math:`\beta_{\rm c}` between 1/2 and 1, and a floor above :math:`10^{-6}` raises
  :class:`~pianistpy.ResultError`.

The report's tier is the band of the worst relative error among the six checks and the model's own report
(:doc:`accuracy`). Building a table whose relative error is above :math:`10^{-4}` issues an
:class:`~pianistpy.AccuracyWarning`. A table whose relative error is above :math:`10^{-2}` (tier ``"refused"``)
raises :class:`~pianistpy.AccuracyError`, unless the model's settings set ``write_anyway=True``. The aperture's
distribution from a table (``aperture_losvd``) warns above :math:`10^{-4}` and raises above :math:`10^{-2}` in the
same way. ``table.table.r_uncertified`` records the
intervals of projected radius where the table could not meet the table's tolerance. A read inside one of the
intervals in ``table.table.r_uncertified`` raises :class:`~pianistpy.ResultError`, whose message gives the
interval.

Example
-------

.. code-block:: python

   import numpy as np
   import pianistpy as pp

   model = pp.solve(
       pp.Component(pp.DoublePowerLaw.hernquist(), pp.Anisotropy(beta_c=0.25)),
       pp.Truncation(k_t=0.05),
       settings=pp.Settings(quick=True),
   )
   table = pp.LosTable(model)                     # built once
   table.validation.tier                          # "silent", "recorded", "warned" or "refused"
   {key: check.error for key, check in table.validation.checks.items()}

   circle = pp.Aperture.circle(1.0)
   pp.sigma_los_aperture(model, circle), pp.sigma_los_aperture(table, circle)   # on the model and on the table
   pp.sigma_los(table, [0.1, 1.0, 10.0])
   pp.losvd(table, 1.0, [0.0, 0.5, 1.0])

   physical = table.to("physical", concentration=10.0, mass_0=1e9, r_0=500.0)
   pp.sigma_los_aperture(physical, pp.Aperture.circle(500.0))                   # km/s, 500 pc circle

The :doc:`Representative computing time <../start/computing-time>` page gives the time of a table's build, with and
without the velocity distributions, and of the calls that read the table, measured on a workstation CPU, with a GPU, and on a laptop.
