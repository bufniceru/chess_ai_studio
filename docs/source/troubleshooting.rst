Troubleshooting and recovery
============================

.. contents:: Find a symptom
   :local:
   :depth: 1

Python download or window startup fails
----------------------------------------

If uv cannot find the pinned interpreter, use an updated uv interpreter
catalog. This fallback runs a temporary uv through ``uvx``.

.. code-block:: powershell

   uvx --from uv@0.13.16 uv python install 3.15.3
   uv sync --locked
   uv run chess-ai-studio doctor

If Windows reports a locked executable during a sync, allow the running
job to finish or stop it cleanly and close the app first. If the CLI
works but the window is blank, check the WebView2 Runtime. All frontend
resources are bundled locally.

CUDA is unavailable or out of memory
------------------------------------

**CPU window** means the running interpreter loaded CPU PyTorch. If you
already installed the GPU environment, choose :guilabel:`Training` →
:guilabel:`Open CUDA window` and use the new window. A saved CUDA
checkpoint can also run on CPU through :guilabel:`Improve latest` →
:guilabel:`Device` → ``cpu``. Opening a window starts no training job.

**CUDA device unavailable** means the CUDA build cannot access a GPU.

Run ``nvidia-smi`` and use the exact :ref:`gpu-setup` launch command.
Verify that ``doctor`` reports CUDA in that environment. Selecting the
device in a CPU installation cannot load the CUDA libraries.

Reduce batch size, then workers. To continue a compatible run on CPU,
open a fresh PowerShell session from the project root and run

.. code-block:: powershell

   uv run chess-ai-studio train --resume latest --device cpu --batch 16 --games 1

This adds one game and stores the overridden settings. The command needs
the same data folder as the original run.

.. _resume-errors:

Training stopped or the count looks wrong
------------------------------------------

**A positive move limit was reached.** The app refuses to label an
unfinished game a draw. Resume from the last commit with the cap disabled.

.. code-block:: powershell

   uv run chess-ai-studio train --resume latest --max-plies 0 --games 1

**Progress went back a few games.** A parallel group is committed together.
Stop, shutdown or a crash can lose in-flight work. After restarting, check
the stored count before calculating the remaining games. Pause and Resume
keep the current job alive in memory.

**The latest model is missing.** Confirm the data folder and inspect
``checkpoints``. A periodic snapshot remains, but an unpinned rolling
snapshot can be replaced. If a newer checkpoint exists in a run, branch
from the older one instead of resuming it in place.

**Games increased but training steps did not.** Check
``--update-every``. The optimizer runs only at the selected multiples.
Check the training log for the last completed group and any error.

.. _benchmark-errors:

A benchmark is pending or rejected
-----------------------------------

* **Engine unavailable.** Recheck the executable and its reported strength
  options. A pending benchmark retains its original model and request.
* **Protocol changed.** Check engine binary, settings, opening seed, model
  simulations and machine context. A job that already recorded a protocol
  requires the same fingerprint. A new scheduled anchor needs its own run
  or branch.
* **Engine timeout.** The adapter bounds initialization and adds a
  30-second watchdog beyond the requested move time, or 30 seconds for
  node and depth searches. Check engine responsiveness. Try a smaller
  budget in a separate manual evaluation.
* **More than 100 games.** Inspect the match groups. A duel, adaptive
  matches and a random baseline run outside the Stockfish anchor.

See :doc:`evaluation` for the retry controls and :doc:`cli` for job IDs.

The chart is empty or shows an arrow
-------------------------------------

Check the selected run and protocol. A model duel has no rated reference.
A partial benchmark has no published estimate. An unrated Stockfish build
can provide W/D/L only. A 0% or 100% score can give a one-sided bound,
and a tiny sample can leave both ends open. See :doc:`ratings` before
interpreting the result as progress or regression.

.. _backup:

Back up a run and inspect logs
-------------------------------

Stop the workers and close the application before copying the **entire**
data directory. Keep the SQLite database, any WAL files, replay shards,
models, game records and settings together. Use a new destination folder.
This example creates a timestamped backup of the default workspace and
lists its checkpoints.

.. code-block:: powershell

   $backup = "studio-backup-$(Get-Date -Format yyyyMMdd-HHmmss)"
   Copy-Item -LiteralPath 'data' -Destination $backup -Recurse
   uv run chess-ai-studio --data-dir $backup checkpoints

A backup contains paths to external programs. Re-select Stockfish if
its location has changed. Only open workspaces and models from trusted
sources. To inspect recent structured logs in the default folder, run

.. code-block:: powershell

   Get-ChildItem data/logs | Sort-Object LastWriteTime -Descending | Select-Object -First 5

The logs record job events and errors by process. If storage is low, inspect
the sizes of the retained model and game directories. The replay capacity
bounds the sampled window only. Keep an intact backup before changing files.
