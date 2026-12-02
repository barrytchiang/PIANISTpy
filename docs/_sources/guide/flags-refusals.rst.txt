Flags and refusals
==================

A result with an accuracy warning is returned with an :class:`~pianistpy.AccuracyWarning`, and the result's
validation report has the tier ``"warned"``, or ``"refused"`` for a result returned under
``Settings(write_anyway=True)``. A refusal is an error that the package raises instead of returning a
result. The message of each error states the cause, and each section below gives the exception class.

The distribution function is always returned
--------------------------------------------

``compute_df`` returns the distribution function of every component for which the inversion is defined, whatever
the sign of the distribution function. The result records the sign of the distribution function at each node of
its grid (``table.sign``) and ``k_t_min``, the lower bound of the truncation values :math:`\mathcal{K}_{\rm t}` at
which the truncated distribution function is non-negative and monotonic. The error that ``truncate`` raises for the untruncated model of such a distribution
function states the feature that sets ``k_t_min``: the value of the energy-like variable :math:`\mathcal{K}` at which
the distribution function crosses zero, or its global minimum.

A model's distribution function is non-negative and monotonic
-------------------------------------------------------------

``truncate`` and ``solve`` return a :class:`~pianistpy.Model` only where one exists. A request for which no model
with a non-negative, monotonic distribution function exists raises :class:`~pianistpy.UnphysicalModelError`. The exception's ``result`` attribute holds the
distribution function, or the model without an edge where the truncation gives no edge, so the distribution
function need not be recomputed. A refusal whose message begins ``NEGATIVE TRUNCATED DF`` is raised before the
truncated solve and carries no result (``result`` is ``None``). A Method II ``Component`` takes the truncated density of a Method I model. A Method
II ``Component`` whose central anisotropy :math:`\beta_{\rm c}` violates the existence condition at the edge of that
truncated density raises
:class:`~pianistpy.UnphysicalModelError` when the ``Component`` is created. The message states the bound that
:math:`\beta_{\rm c}` must exceed.

A model that is not spatially finite is a model
-----------------------------------------------

An untruncated model, which ``truncate`` and ``solve`` return without a ``Truncation``, has a density that does not
reach zero at a finite radius. Such a model is returned with ``spatially_finite`` false, an infinite ``r_t`` and a
finite total mass ``mass_t``. A truncation whose model has no edge raises :class:`~pianistpy.UnphysicalModelError`,
and so does an untruncated model whose total mass diverges. A model that is not spatially finite raises no error
and issues no :class:`~pianistpy.AccuracyWarning` for that property. The calls that need a spatially finite model
act as follows:

- a ``Truncation`` by target mass or target radius that no spatially finite model reaches raises
  :class:`~pianistpy.UnphysicalModelError`, whose message states the value reached at the limit of the search or,
  where no admissible model was found there, the truncation value tried and the cause;
- sampling requires an explicit sampling radius, and records the mass inside it;
- an observable at a projected radius beyond the outermost projected radius of the model's line-of-sight table
  raises :class:`~pianistpy.InputError`, and the message states the radius that bounds the table.

A distribution function that diverges at the truncation value
-------------------------------------------------------------

A Method II model whose central anisotropy :math:`\beta_{\rm c}` lies more than 1 below the :math:`\beta_{\rm c}` of
the Method I model whose truncated density the Method II model uses has a distribution function that diverges,
integrably, at :math:`\mathcal{K}_{\rm t}`. The package returns the Method II model and writes a warning to the package's log. The warning gives the
exponent and says that the model's density is finite and that the model's stability is not established.

One component
-------------

As of ver. 1.0.2, ``compute_df`` and ``solve`` take one ``Component`` and raise :class:`~pianistpy.InputError` for a
sequence of more than one ``Component``. A model of several components comes only from ``superpose``, which
combines models that share one truncated density and potential. Several components with different density
profiles in one potential, and tracer populations in a fixed potential, are on the
:doc:`Upcoming features <../project/upcoming-features>` page.

The attributes to read first in a result
----------------------------------------

- ``validation``: the report and its tier;
- ``spatially_finite``;
- ``r_t`` and ``mass_t``: the model's outer radius and total mass, in the model's unit system;
- ``identity``: what the result was computed from;
- ``units``: the unit system in which the result is presented;
- ``timing``: the wall-clock time of each step of the computation, in seconds;
- in a file that ``write`` produces, the hardware (CPU or GPU) and the software versions of the session that wrote
  the file.
