.. role:: nogpu

Representative computing time
=============================

The tables below give the computing time of each step of one PIANISTpy workflow, from a density profile to the
observables. The example truncates an isotropic NFW halo by Method I. Method II then builds a model with a constant velocity
anisotropy of 0.2 on the truncated density of that Method I model (:doc:`Truncation in phase space <../guide/truncation>`). Each time in the tables is the time of a repeated
call. The first call of a session takes longer due to JAX compilation, as does the first aperture call on a
table (14.9 s on spock's CPU). The times were measured with the default settings on two machines. The first machine
is the `spock GPU cluster <https://github.com/calab-ntu/gpu-cluster/wiki/System-Overview#spock>`__ of
`NTU CALab <https://calab-ntu.github.io/>`__ (PI: `Hsi-Yu Schive <https://www.phys.ntu.edu.tw/enphysics/hyschive.html>`__),
with an AMD Ryzen Threadripper PRO 5975WX CPU (32 cores, Linux) and an NVIDIA GeForce RTX 3080 Ti GPU. The second
machine is a laptop with an Intel Core Ultra 9 185H CPU (16 cores, Windows 11). The steps that run in parallel
processes used 28 processes on spock and 12 processes on the laptop, set by :func:`~pianistpy.set_cores`. A step whose wall time scales with a sequential count (the steps of a solve, or rows computed one at a time) is latency-bound on a GPU and runs on the CPU on every machine; a step whose wall time scales with a batch (the velocity table, the particle draw) runs on the GPU when one is present. This classification rests on measured scaling.

.. At each release: the release's runs replace every number (docs/tools/install_chain.py --table), and the
   first aperture call below is read again from the legs; entries under 0.1 s are given in ms. The row
   LosTable(model, losvd=False) is not a stage of install_chain.py and comes from its own measurement.

Building a model and computing its observables
----------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 46 18 18 18
   :class: chain-table

   * - Stage
     - spock, CPU
     - spock, CPU + GPU
     - Laptop, CPU
   * - 1\. Untruncated DF: ``compute_df`` (NFW, isotropic)
     - 5.89 s
     - 5.01 s
     - 10.4 s
   * - 2\. Method I truncation :math:`(\mathcal{K}_{\rm t} = 0.05)`
     - 3.91 s
     - :nogpu:`no GPU acceleration`
     - 7.48 s
   * - | 3\. Method II model at constant :math:`\beta_{\rm c} = 0.2`
       | (``compute_df``, ``truncate``)
     - 2.93 s
     - :nogpu:`no GPU acceleration`
     - 6.81 s
   * - 4\. ``Sampler``: the velocity table
     - 6.38 s
     - 0.896 s
     - 6.10 s
   * - 5\. Drawing :math:`10^7` particles
     - 7.23 s
     - 1.79 s
     - 8.12 s
   * - 6\. ``LosTable(model, losvd=False)``: the build without velocity distributions
     - 9.0 s
     - :nogpu:`no GPU acceleration`
     - 25.7 s
   * - 7\. ``sigma_r`` evaluated at 50 3D radii
     - 0.679 ms
     - :nogpu:`no GPU acceleration`
     - 0.696 ms
   * - 8\. ``sigma_t`` evaluated at 50 3D radii
     - 0.641 ms
     - :nogpu:`no GPU acceleration`
     - 0.665 ms
   * - 9\. ``sigma_los`` evaluated at 50 projected radii
     - 5.15 s
     - :nogpu:`no GPU acceleration`
     - 7.45 s
   * - 10\. ``sigma_los_aperture`` over a centered circular aperture of radius :math:`R_{\rm ap} = 1`
     - 5.14 s
     - :nogpu:`no GPU acceleration`
     - 7.65 s
   * - 11\. ``pdf_v`` evaluated at 10 3D radii, at the velocity :math:`V = 0.3`
     - 0.637 s
     - :nogpu:`no GPU acceleration`
     - 1.78 s
   * - 12\. ``jax.grad`` of ``sigma_los`` at :math:`R_{\rm 2D} = 1`
     - 8.69 ms
     - 10.1 ms
     - 6.74 ms
   * - | Peak memory over the whole run
       | (main process, largest parallel process)
     - 3.77 / 0.94 GiB
     - 3.58 / 0.93 GiB
     - 2.72 / 0.60 GiB

``LosTable(model, losvd=False)`` builds the model's dispersions once, without the velocity distributions;
``sigma_r``, ``sigma_t``, ``sigma_los``, ``sigma_los_aperture`` and ``pdf_v`` given such a table return the values
they return given the model, bit for bit. The times above are those of the calls given the model; given a table
built with ``losvd=False``, ``sigma_los`` at 50 projected radii takes 1.1 ms and ``sigma_los_aperture`` over a
centered circular aperture of radius :math:`R_{\rm ap} = 1` takes 2.3 ms (spock's CPU).

The line-of-sight table and the observables read from it
--------------------------------------------------------

A ``LosTable`` holds, at each of its projected radii, the surface density, the projected dispersion and, with the
default ``losvd=True``, the line-of-sight velocity distribution that ``losvd``, ``aperture_losvd``, the
Gauss-Hermite moments and ``ProjectedSampler`` read. A table is built once per model, and every later call
directly reads the table without needing a rebuild. ``losvd`` given a model builds only the rows near the
requested projected radii. Every row is checked against the surface density and the projected dispersion
(:doc:`Line-of-sight table <../guide/lostable>`, the section "Accuracy report"). A GPU-accelerated build is listed
on the :doc:`Upcoming features <../project/upcoming-features>` page.

.. list-table::
   :header-rows: 1
   :widths: 46 18 18 18
   :class: chain-table

   * - Stage
     - spock, CPU
     - spock, CPU + GPU
     - Laptop, CPU
   * - ``LosTable``: the full build
     - 13 min
     - :nogpu:`no GPU acceleration`
     - 46 min
   * - | ``losvd`` at :math:`R_{\rm 2D} = 1`, evaluated at
       | 201 line-of-sight velocities
     - 2.81 ms
     - :nogpu:`no GPU acceleration`
     - 2.67 ms
   * - | ``aperture_losvd`` over a centered circular aperture of radius :math:`R_{\rm ap} = 1`,
       | evaluated at 201 line-of-sight velocities
     - 12.9 s
     - :nogpu:`no GPU acceleration`
     - 27.9 s
   * - ``sigma_los_aperture`` over a centered circular aperture of radius :math:`R_{\rm ap} = 1`
     - 2.27 ms
     - :nogpu:`no GPU acceleration`
     - 2.80 ms
   * - Gauss-Hermite moments evaluated at 10 projected radii
     - 55.9 ms
     - :nogpu:`no GPU acceleration`
     - 66.5 ms
