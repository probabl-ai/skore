Managing a project
------------------

.. currentmodule:: skore

Skore project
^^^^^^^^^^^^^

These functions and classes are meant for managing a `Project` and its reports.

.. autosummary::
   :toctree: api/
   :template: class_with_accessors.rst

   Project

.. rubric:: Methods

.. autosummary::
   :toctree: api/
   :template: class_methods_no_index.rst

   Project.put
   Project.get
   Project.summarize
   Project.sync
   Project.experiments
   Project.journal
   Project.set_objective
   Project.set_context
   Project.set_modelling_decisions
   Project.delete

Journal
^^^^^^^

A project stores a journal shared by every user and agent working on it. The
journal holds the project objective, the project context, and the modelling
decisions. Read them together with :meth:`Project.journal`, and update each
record with :meth:`Project.set_objective`, :meth:`Project.set_context`, and
:meth:`Project.set_modelling_decisions`. Every write names the ``version`` it is
based on; a stale version raises :class:`~skore._exceptions.JournalConflictError`.

The status, history, backlog, and ideas of a project come from its experiments
and are not stored as journal records. :meth:`Summary.to_markdown` renders the
whole journal, and :meth:`Project.sync` carries the journal records and
experiment rows between projects.

Skore project's summary
^^^^^^^^^^^^^^^^^^^^^^^

When calling :meth:`Project.summarize`, returns a :class:`Summary` object that
holds the metadata and metrics of the stored reports as a
:class:`pandas.DataFrame` (accessible via its :meth:`~Summary.frame` method) and
renders an interactive table in Jupyter-like environments to filter and retrieve
the reports.

The returned object is not intended to be instantiated directly. Always use
:meth:`Project.summarize`.

.. autosummary::
   :toctree: api/
   :template: class_with_accessors.rst

   Summary

.. rubric:: Methods

.. autosummary::
   :toctree: api/
   :template: class_methods_no_index.rst

   Summary.frame
   Summary.query
   Summary.compare
   Summary.to_markdown

Experiments
^^^^^^^^^^^

An experiment is one unit of work on a project: an idea, a backlog item, or a
finished run.

.. autosummary::
   :toctree: api/
   :template: class_with_accessors.rst

   Experiment
   Experiments

.. rubric:: Methods

.. autosummary::
   :toctree: api/
   :template: class_methods_no_index.rst

   Experiment.decide
   Experiment.promote
   Experiment.update_notes
   Experiment.start
   Experiment.release
   Experiment.abandon
   Experiment.run
   Experiments.frame
   Experiments.get

.. autosummary::
   :toctree: api/
   :template: base.rst

   agent.create_experiment
