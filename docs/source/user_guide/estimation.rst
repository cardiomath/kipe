Estimation
==========

Configuration
-------------

The ``parameters`` section of the study file lists the estimated parameters with their priors:
the ``mean``, where the estimation starts, and the standard deviation, a ``relative_stddev`` for
``log`` and ``multiplicative`` reparameterizations, an absolute ``stddev`` for ``additive``. In
the example:

.. literalinclude:: ../../../examples/fitzhugh_nagumo/study.yaml
   :language: yaml
   :start-at: parameters:
   :end-before: measurements:


Parameters without a prior remain fixed at their nominal values. In a twin experiment, the prior
means differ from the truth: the estimation then tests whether the measurements recover it.
See :doc:`../reference/study_file` for the available options.

Run ``kipe estimation study.yaml`` to estimate parameters from the data specified in the study's
``measurements`` section. The ``estimation`` section configures the setup of the estimation process, as exemplified in the following snippet:

.. literalinclude:: ../../../examples/fitzhugh_nagumo/study.yaml
   :language: yaml
   :start-at: estimation:
   :end-before: end-of-study-file

With multiple noise realizations, estimation processes each realization in
turn and writes its results to a separate directory. To run a single realization — for example, as a
task in a cluster job array — use ``kipe estimation study.yaml --realization R``
(:option:`kipe estimation --realization`, :doc:`parallel`).

Acceleration
------------

To accelerate the outer iterations, add ``acceleration`` to ``estimation``:

.. code-block:: yaml

    estimation:
      iterations: 10
      acceleration:
        memory: 5
        regularization: 0.01

``memory`` is the number of previous differences used (default 5). ``regularization``
stabilizes the extrapolation (default 0.01; use 0 to disable it). Omit ``acceleration`` or set
it to ``null`` for ordinary ROUKF iterations.

Acceleration selects the starting parameters for the next ROUKF pass and can reduce the
number of passes needed to converge.

Random start
------------

By default, every estimation starts at the prior means. To start each noise realization
elsewhere, add a ``random_start`` to ``estimation``:

.. code-block:: yaml

    estimation:
      iterations: 4
      random_start:
        type: uniform
        relative_half_width: 0.3  # log: within ±0.3 in ln, a factor of e^0.3 ≈ 1.35
        seed: 0

The first pass then starts at a draw around the prior means, independently for each parameter,
with ``numpy.random.default_rng([seed, r])`` for realization :math:`r`: each realization starts
elsewhere, and the same realization always at the same point, also when resumed. The width is
relative to the means, as the priors' ``relative_stddev``, so one value fits parameters of any
order of magnitude. ``type: uniform`` draws within ``relative_half_width`` of the means,
uniformly in :math:`\theta`; ``type: normal`` draws with a ``relative_stddev``: with that of the
priors, the starts are draws from the prior, as in the Bayesian setting. Random starts support
``log`` and ``multiplicative`` parameters, not yet ``additive`` ones.

The prior means remain the anchors of :math:`\theta` and the priors' standard deviations are
unchanged, so all realizations share one :math:`\theta`. ``kipe list-parameters`` shows the
physical range of the starts, the log and ``run.yaml`` the drawn start of a run.

In a twin experiment with the prior means at the truth, the realizations then start at random
distances and in random directions from it, instead of all from the same point. Whether the
estimates forget their start shows in a second study with another ``seed``: the same data, other
starts.


Results
-------

Each command writes to its own subdirectory of ``output.path``: ``synthesis/`` or
``estimation/``. Generated measurement data are written to their configured ``data.path`` locations.

Estimation writes ``history.csv`` and ``history.npz`` under ``estimation/``; with multiple
realizations, each has its own subdirectory, e.g., ``estimation/r07/``. The CSV has one row per
assimilation step, including each parameter's estimate and 1σ range. The NPZ contains the same
history and the full covariance of :math:`\theta`:

.. code-block:: python

    import numpy as np

    history = np.load("results/estimation/history.npz")
    history["names"]       # parameter names, in study-file order
    history["parameters"]  # estimates, one row per step
    history["P_theta"]     # covariance of theta, one matrix per step

Both run directories also contain ``kipe.log`` and provenance files: ``run.yaml``,
``study.yaml``, ``environment.yaml``, ``packages.txt``, and patches for uncommitted package
changes.

``kipe plot-estimation`` draws one subplot per parameter over time: the outer iterations side by
side, each from the initial state to the last assimilation time, so that steps at irregular
times, e.g., of asynchronous measurements, are where they belong. The title shows the latest
estimate and its 1σ range. The colored line is the estimate after each step; the two gray
lines around it are the ends of its 1σ range (lower and upper), hidden behind the estimate wherever
the range is narrower than one dot of the terminal plot; vertical lines mark the starts of the outer
iterations; and, with ``--truth``, a differently colored horizontal line is the true value. With
``--terminal``, all outer iterations are drawn (with green vertical lines at the starts of the
iterations); with ``--watch``, only the current one, which zooms in on where the estimate
converges. ``--all`` and ``--no-all`` override these defaults. A line below the plot explains the
lines. With many parameters, ``--plots-per-row N`` arranges N plots per row so that all fit on the
screen.

The next run of the same command overwrites its files. To keep previous results, change
``output.path`` before rerunning. Synthesis also overwrites files at the measurements'
``data.path`` values; changing ``output.path`` does not relocate them. Change those paths or
archive the existing measurement files before rerunning synthesis.

.. _resuming-an-estimation:

Resuming an estimation
----------------------

An interrupted estimation, e.g., by the time limit of a cluster job, continues with
:option:`--resume <kipe estimation --resume>`:

.. code-block:: bash

    kipe estimation study.yaml --resume

It continues after the last completed outer iteration, as recorded in ``history.npz``; an
interrupted pass is repeated from its start. The result is the same as without the
interruption. Without completed iterations, the estimation starts from the beginning; if it is
complete, nothing runs. A complete estimation can also be continued with more outer iterations:
with a larger ``estimation.iterations``, ``--resume`` runs the additional ones.

Before it continues, kipe checks that the estimation is the one of the earlier run:

- **The study:** ``forward_solver``, ``parameters``, ``measurements`` and
  ``estimation.sigma_points`` are those in the earlier run's ``study.yaml``. Only
  ``estimation.iterations`` may differ.
- **The data:** each data file has the SHA-256 hash recorded in the earlier run's
  ``run.yaml``, i.e., its content is unchanged.

Otherwise, kipe stops with an error that names what has changed. The log continues in the same
``kipe.log``. With several noise realizations, each one resumes on its own, and those that are
complete are skipped.
