.. _project:

==============================
Storing data science artifacts
==============================

.. currentmodule:: skore

`skore` provides a :class:`Project` class to store data science artifacts. The storage
is either local or remote, based on the value passed to the parameter `mode` at
initialization. When `mode` is set to `hub`, the project is configured to communicate
with Skore Hub. Authentication uses an API key, in this order:

- the ``SKORE_HUB_API_KEY`` environment variable, which always wins. The key
  is bound to a workspace; using it against another workspace fails at
  runtime.
- otherwise the local credentials registry for the hub host and workspace:

.. code-block:: bash

    $ skore hub api-key generate --host <host> --workspace <workspace>

See :ref:`cli-hub` to generate, list, and revoke keys from the command line.
Refer to the documentation of :class:`Project` for the detailed API.

Creating a project
------------------

All modes share the same constructor shape: pass ``name``, ``mode``, and any
mode-specific keyword arguments.

.. code-block:: python

   from pathlib import Path
   from skore import Project

   # Local persistence
   project_local = Project(name="my-xp", mode="local", workspace=Path("/tmp/skore"))

   # Skore Hub (requires an API key in the registry or SKORE_HUB_API_KEY)
   project_hub = Project(
       name="my-xp",
       mode="hub",
       workspace="my-workspace",
       host="my-host",
   )

   # MLflow experiment
   project_mlflow = Project(
       name="my-experiment",
       mode="mlflow",
       tracking_uri="http://localhost:5000",
   )

.. note::

   Databricks managed MLflow (``tracking_uri="databricks"``) only accepts experiment
   names that are absolute workspace paths, so ``name`` must be one, for example
   ``"/Users/me@example.com/my-experiment"``. `skore` places the internal experiment in
   which it stores report objects in the home directory of the workspace user.

Working with reports
--------------------

Once a project is created, store an :class:`EstimatorReport` or
:class:`CrossValidationReport` via :meth:`Project.put`.

To retrieve the reports stored in the project, use the project summary by calling the
method :meth:`Project.summarize`. This method returns a ``Summary`` object that holds
the metadata and metrics of the stored reports and renders as an interactive table in
Jupyter-like environments. Reports are listed in ascending order of their ``date``.

The interactive view provides different views to sort, group by, and filter the reports;
the selection produces a query string ready to pass to ``Summary.query(...)``. Once the
reports are filtered, retrieve them by calling the ``compare`` method on the object
returned by :meth:`Project.summarize`. This method returns a list of
:class:`EstimatorReport` or :class:`CrossValidationReport` instances (or a
:class:`ComparisonReport` when called with ``return_as="report"``).

To retrieve a specific report for which you have its ``id`` (as returned by
:meth:`Project.summarize`), use the :meth:`Project.get` method.
:meth:`Project.delete` removes the project itself.

The journal
-----------

A project holds a journal that every user and agent working on it shares. The
journal keeps the project objective, the project context, and the modelling
decisions. Read all three records at once with :meth:`Project.journal`.

.. code-block:: python

   journal = project.journal()
   journal["objective"]
   # {'text': 'Predict house prices.', 'version': 2, 'updated_at': '...'}

Every record carries a ``version``. A write names the version it is based on,
so two concurrent writes cannot silently overwrite each other. A write based on
a stale version raises :class:`~skore._exceptions.JournalConflictError`. Read
the record again and retry with its new version.

.. code-block:: python

   project.set_objective("Predict house prices.", version=journal["objective"]["version"])
   project.set_context("We sell to real-estate agents.", version=0)
   project.set_modelling_decisions({"metric": "rmse", "horizon": None}, version=0)

Modelling decisions are a map of snake-case keys to strings. A ``None`` value
means the field does not apply and is omitted from rendered tables; an empty
string means it applies but has no answer yet and stays visible. The library
does not validate the keys; the skills that frame the problem own those rules.

The rendered journal also includes the status, the history, the backlog, and
the ideas of the project. Those come from the project's experiments rather than
from journal records. :meth:`Summary.to_markdown` renders the full journal, and
the HTML representation of a summary shows it above the report table.

.. _synchronizing-projects:

Synchronizing projects
----------------------

Use :meth:`Project.sync` to transfer reports between projects. The project on which the
method is called is the source. :ref:`cli-sync` runs the same transfer from the shell.

.. code-block:: python

   project_hub = Project(
       name=project_local.name,
       mode="hub",
       workspace="my-workspace",
       host="my-host",
   )
   result = project_local.sync(project_hub)

The caller is the source; reverse the call for the opposite direction. Set
``bidirectional=True`` to transfer missing reports in both directions.

When both projects have the same name, pass the destination mode as a shortcut. The
destination is built with the caller's name and the supplied mode-specific arguments.

.. code-block:: python

   result = project_local.sync("hub", workspace="my-workspace", host="my-host")

Reports are matched using the ``report_id`` column returned by
``Project.summarize().frame()`` and copied with their keys. Existing IDs are skipped;
contents and metadata are not compared. Reports without a ``report_id`` are ignored.
Set ``dry_run=True`` to return the transfer plan without loading or storing reports.

Synchronization also carries the journal. Experiment rows that exist on one side
are inserted on the other. For a row present on both sides, the more advanced
status wins (``history`` and ``abandoned``, then ``running``, then ``backlog``,
then ``aside`` and ``discarded``), and the latest ``updated_at`` breaks the tie.
The objective, the context, and the modelling decisions take the latest write.
The MLflow backend does not store the journal, so synchronization skips it when
either side runs in MLflow mode.

The returned :class:`pandas.DataFrame` is indexed by ``report_id``. Its ``direction``
column is ``"outbound"`` from the caller to the other project, ``"inbound"`` from the
other project to the caller, or missing when a report is skipped. Its ``status`` column
is ``"planned"``, ``"transferred"``, or ``"skipped"``.

.. note::

   Two MLflow projects must use the same tracking URI because MLflow uses process-global
   tracking state. Synchronization does not provide concurrency control.
