Command-line workflows
======================

Run these PowerShell examples from the project root. They use the default
CPU environment. See :ref:`gpu-setup` for the CUDA flags. The CLI and
desktop share the data folder. Check the folder with ``doctor`` and
avoid starting a second trainer against an active run.

.. code-block:: powershell

   uv run chess-ai-studio --help
   uv run chess-ai-studio train --help
   uv run chess-ai-studio evaluate --help
   uv run chess-ai-studio doctor
   uv run chess-ai-studio desktop

The data root option belongs **before** the subcommand. Most commands
print JSON on standard output and progress on standard error.

.. index:: --resume, --restore, latest, best

Start, continue or branch
-------------------------

.. code-block:: powershell

   uv run chess-ai-studio --data-dir data/tutorial train --profile smoke --seed 42
   uv run chess-ai-studio --data-dir data/tutorial checkpoints
   uv run chess-ai-studio --data-dir data/tutorial train --resume latest --games 2

A fresh run uses the selected profile plus explicit flags. With ``--resume``
or ``--restore`` the saved configuration takes the profile's place. Flags
such as ``--games`` and ``--batch`` can override it. Architecture, optimizer
type and seed must match. See :doc:`parameters` for the remaining flags.

To try :ref:`improve-latest` with a higher-search partner, use the first
command for CPU or the second for an already installed CUDA environment.
These commands immediately train the latest checkpoint in the terminal.
For a desktop preview use the third command on its own.

.. code-block:: powershell

   .\.venv\Scripts\chess-ai-studio.exe train --resume latest --improve --device cpu --games 10 --partner-factor 2
   .\.local\cuda-venv\Scripts\chess-ai-studio.exe train --resume latest --improve --device cuda --games 10 --partner-factor 2
   .\.local\cuda-venv\Scripts\chess-ai-studio.exe desktop

Flags override the improved settings. Use ``--no-auto-tune`` to keep
the schedule fixed. For a fresh model use ``train --profile improved``.
Check the ID before using ``latest``. A successful continuation saves
the new settings, including the additional game count.

.. code-block:: powershell

   uv run chess-ai-studio train --profile starter --games 1000 --workers 2
   uv run chess-ai-studio train --resume latest --games 1000

Use ``--restore`` to make a branch. This example starts a short branch
from a champion and leaves the original run intact.

.. code-block:: powershell

   uv run chess-ai-studio train --restore best --games 10

.. caution::

   ``latest`` selects the most recently created retained snapshot across
   the workspace. ``best`` selects the newest checkpoint marked champion
   across runs. For a specific run use the full ID from ``checkpoints``.
   The short labels shown in the desktop help identify the correct row.

.. index:: --save-protocol, --retry, --stockfish

Evaluate and retry
------------------

Replace the executable path with the actual installation. The first
command saves the path and checks UCI options. The short evaluation has
its own settings and does not change the scheduled protocol.

.. code-block:: powershell

   $sf = 'C:\Stockfish\stockfish.exe'
   uv run chess-ai-studio doctor --stockfish $sf
   uv run chess-ai-studio evaluate --checkpoint latest --games 2 --limit nodes --budget 50 --simulations 1 --no-champion --no-adaptive --no-random-baseline

Run the saved protocol, compare two checkpoints, or inspect past jobs.

.. code-block:: powershell

   uv run chess-ai-studio evaluate --checkpoint latest
   uv run chess-ai-studio evaluate --checkpoint latest --against best --games 20
   uv run chess-ai-studio jobs
   uv run chess-ai-studio ratings

``--save-protocol`` saves the merged settings **and runs** an evaluation.
To save without running, use the desktop. To retry, replace ``JOB_ID``
with the full ID returned by ``jobs``. The stored request determines the
candidate and budgets.

.. code-block:: powershell

   uv run chess-ai-studio evaluate --retry JOB_ID

.. _cli-export:

Export local records
--------------------

.. code-block:: powershell

   uv run chess-ai-studio export ratings --output data/exports/ratings.csv
   uv run chess-ai-studio export metrics --output data/exports/metrics.csv
   uv run chess-ai-studio export games --output data/exports/games.csv
   uv run chess-ai-studio export pgn --output data/exports/archive.pgn

Output paths are relative to the working directory unless absolute. The
CLI creates the parent directory and replaces an existing output file.
CSV exports contain all records in the selected workspace. Filter by
run and protocol before comparing estimates. For a single game or FEN,
see :doc:`play`.
