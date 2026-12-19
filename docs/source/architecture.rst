Application architecture
========================

Chess AI Studio is a local Python application with two entry points. The
desktop and the CLI share the same trainer, match runner and storage.
The important boundary is which games can become gradient updates.

.. container:: studio-pipeline

   .. container:: pipeline-row

      **Training**

      Starting position → neural search for both sides → completed game
      → replay samples → optimizer → checkpoint

   .. container:: pipeline-row

      **Evaluation**

      Frozen checkpoint + paired openings → Stockfish or another model
      → PGNs and results → rating history

   .. container:: pipeline-row

      **Interactive play**

      Frozen checkpoint + human moves → independent board → optional
      FEN or PGN export

Only the first path calls ``Replay.append`` and ``Trainer.update``. Evaluation
may change a champion flag, but it does not change model parameters. There
is no trained starting policy, opening book or handcrafted positional score.

.. index:: architecture, worker process, bridge, CLI

From a button to a training step
--------------------------------

#. ``desktop.py`` assembles bundled HTML, CSS and JavaScript for pywebview.
   ``Bridge.request`` accepts a validated ``Command`` and returns either
   data or an error. File selection uses native dialogs. The frontend polls
   for job events, progress, history and board changes.
#. ``Studio`` in ``application.py`` routes the command. ``Jobs`` starts a
   worker with the multiprocessing spawn method, a queue for progress and
   events for pause and cancellation. The CLI parses flags in ``__main__.py``
   and calls ``Runner`` directly in the foreground.
#. ``Runner`` builds a ``Trainer``. Each self-play thread owns a board and
   search tree. A frozen network is shared for the group. With several
   games in flight, ``Batcher`` collects up to 16 pending network requests.
   A batch dispatches as soon as every active worker has a pending leaf
   or the one-millisecond collection deadline expires. Workers leave
   the count as their games finish. This batch is independent of the
   optimizer batch.
#. The coordinator waits for the group's games and consumes them in game
   number order. For each completed game it appends the trajectory and runs
   any updates due. It then commits the group and any scheduled benchmark.
#. A scheduled benchmark runs in the same background training worker while
   learning waits. A manual benchmark gets its own desktop job. The engine
   is a separate UCI subprocess. Interactive play uses an independent search
   thread and a copy of the board.

One desktop job can run at a time. File locks also coordinate training and
evaluation writers across processes using the same storage root.

Module map
----------

All paths in this table are relative to ``src/chess_ai_studio/``.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Module
     - Responsibility
   * - ``config.py``
     - Validates training profiles, the evaluation protocol and application settings.
   * - ``domain.py``
     - Owns chess rules, perspective, legal actions, PGN and reward conventions.
   * - ``ml.py`` and ``search.py``
     - Define the residual network, predictor interface, masked losses and PUCT search.
   * - ``training.py``
     - Runs self-play, handles replay retention, applies gradients and publishes checkpoints.
   * - ``evaluation.py`` and ``ratings.py``
     - Discover UCI options, schedule color pairs, score matches and estimate uncertainty.
   * - ``persistence.py``
     - Owns SQLite migrations and transactions, file publication, queries, logging and exports.
   * - ``jobs.py`` and ``application.py``
     - Coordinate services, worker lifecycle, validation and independent play.
   * - ``desktop.py`` and ``web/``
     - Host the desktop, render the board and charts, and present controls.

.. _storage-layout:

.. index:: SQLite, checkpoint, replay shard, recovery

Storage and crash recovery
--------------------------

.. code-block:: text

   data/
     studio.sqlite3    runs, games, checkpoints, jobs, ratings and settings
     models/           PyTorch checkpoint files (.pt)
     replay/           compressed per-game training samples (.npz)
     games/            archived PGN files
     exports/          CSV, PGN and FEN files requested by the user
     logs/             rotating JSON logs by process

SQLite uses write-ahead logging and versioned migrations. The current schema
stores a run ID on related records. The database references model and game
files by ID. Replay shards store bit-packed binary planes, the floating
halfmove clock, legal action indices, visit probabilities and value targets.

A new run starts with a pinned snapshot. Subsequent groups end at the
earliest of the worker limit, session target, save boundary or benchmark
boundary. For example, four workers at game 998 can finish only **two**
games in the next group if evaluation is due at 1,000.

The trainer flushes temporary files and atomically replaces their destinations.
It publishes the checkpoint metadata, replay index, metrics, game rows and
any scheduled request in one SQLite transaction. If a write is interrupted,
unreferenced files can remain. Readers follow the committed records. Old
rolling recovery snapshots are pruned. Pinned checkpoints are retained.

A checkpoint contains weights, optimizer and scheduler state, configuration,
game and update counters, random generator states, and format, representation
and action versions. The replay buffer is external. Copying a single model
file does not preserve training history. See :ref:`backup`.

Evaluation saves games individually. The same candidate, protocol and game
ordinal are used on retry. A job left running after an interruption returns
to pending when the store reopens without an active evaluation lock.
