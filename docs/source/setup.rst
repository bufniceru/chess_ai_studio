Install and run
===============

Use these commands in PowerShell from the folder containing the application's
``pyproject.toml``. The Windows desktop needs a 64-bit machine, `uv <https://docs.astral.sh/uv/>`_
and the `WebView2 Runtime <https://developer.microsoft.com/en-us/microsoft-edge/webview2/>`_.
The project pins CPython 3.15.3. The first sync downloads the CPU build of
PyTorch and the other dependencies.

.. code-block:: powershell

   uv python install 3.15.3
   uv sync --locked
   uv run chess-ai-studio doctor
   uv run chess-ai-studio

The diagnostic prints the storage folder, Python and PyTorch versions, CUDA
availability and any configured engine. A blank Stockfish entry is fine
for self-play. See :ref:`engine-setup` before a scheduled benchmark.

First five minutes
------------------

#. In :guilabel:`Training`, choose ``smoke`` and :guilabel:`Start new run`.
   This creates a random starting model and plays one complete game.
#. Check :guilabel:`Dashboard` for one additional completed game and one
   training update in the new run. The two loss values should be finite.
#. In :guilabel:`Checkpoints`, find the snapshot with one game.
   The zero-game champion is the initial random model.
#. Choose :guilabel:`Play` on the one-game row and start a :doc:`game <play>`.

.. tip::

   If you already have a run in progress, leave its workspace alone. To
   practise the workflow from a separate terminal, use a different data root.

   .. code-block:: powershell

      uv run chess-ai-studio --data-dir data/tutorial train --profile smoke
      uv run chess-ai-studio --data-dir data/tutorial checkpoints

.. _gpu-setup:

Use an NVIDIA GPU
-----------------

If the separate GPU environment already exists, open :guilabel:`Training`
→ :guilabel:`Open CUDA window` in the CPU desktop. The new window opens
the same workspace on the Training page. Look for **CUDA ready** and
your GPU name. Unsaved edits stay in the original window. You can also
open this page directly from the project directory.

.. code-block:: powershell

   .\.local\cuda-venv\Scripts\chess-ai-studio.exe desktop --training

Choose :guilabel:`Improve latest` to review settings for your existing
checkpoint. Confirm that :guilabel:`Device` shows ``cuda`` and set
the number of additional games before choosing :guilabel:`Continue with edits`.

First-time CUDA setup
^^^^^^^^^^^^^^^^^^^^^

The default environment contains CPU PyTorch. The CUDA group uses CUDA
13.2 wheels and requires a compatible NVIDIA driver. Keep a second
environment so CPU and GPU sessions can coexist on disk.

.. code-block:: powershell

   $env:UV_PROJECT_ENVIRONMENT = '.local\cuda-venv'
   uv sync --locked --no-group cpu --group cuda
   uv run --no-group cpu --group cuda chess-ai-studio doctor
   uv run --no-group cpu --group cuda chess-ai-studio

Confirm that ``cuda`` is true. In :guilabel:`Training` choose the desired
profile **before** selecting ``cuda`` in :guilabel:`Device`. Changing the
profile fills the form again. For a CLI job add ``--device cuda`` after
``train``. Use the same group flags on subsequent launches. To return to
the default environment after closing the application, run

.. code-block:: powershell

   Remove-Item Env:UV_PROJECT_ENVIRONMENT -ErrorAction SilentlyContinue

On a 4 GB GPU try a single worker and a small batch first. With tiny networks
and individual search requests, the CPU can be faster. Compare positions per
second under the same settings. Interactive play and evaluation load CPU
snapshots regardless of the training device.

Storage and offline use
-----------------------

The default folder is ``data`` relative to the launch directory. An explicit
``--data-dir`` takes precedence over ``CHESS_STUDIO_DATA``. Switching folders
from :guilabel:`Settings` changes the current desktop session. Reopen that
folder explicitly next time to see the same models.

Once installed, launch the matching environment offline. Here is the CPU command.

.. code-block:: powershell

   uv run --offline --no-sync chess-ai-studio

If installation fails, see :doc:`troubleshooting`. To choose a longer run,
see :doc:`training`.
