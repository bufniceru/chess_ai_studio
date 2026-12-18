Train and continue a model
==========================

Start with a short trial to estimate runtime. For example, select
``starter``, set :guilabel:`Games` to 10 and click :guilabel:`Start new run`.
This tests the same architecture and search budget as a longer starter run.

.. _profiles:

Built-in profiles
-----------------

.. list-table::
   :header-rows: 1
   :widths: 17 10 13 14 10 18 12

   * - Profile
     - Blocks
     - Channels
     - Simulations
     - Batch
     - Replay
     - Games
   * - smoke
     - |smoke-blocks|
     - |smoke-channels|
     - |smoke-simulations|
     - |smoke-batch|
     - |smoke-capacity|
     - |smoke-games|
   * - starter
     - |starter-blocks|
     - |starter-channels|
     - |starter-simulations|
     - |starter-batch|
     - |starter-capacity|
     - |starter-games|
   * - extended
     - |extended-blocks|
     - |extended-channels|
     - |extended-simulations|
     - |extended-batch|
     - |extended-capacity|
     - |extended-games|

Simulations are counted per move. Replay capacity is measured in positions.

**Smoke** checks the pipeline. **Starter** is a useful first experiment.
**Extended** increases the network, search effort and storage together.
Choose the profile first, then edit its fields. A profile describes the
cost of training, with no guaranteed playing strength.

.. _continue-run:

.. index:: Continue latest, restore, resume, replay buffer

Which button should I use?
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 25 36 39

   * - Action
     - Starting point
     - What happens
   * - **Start new run**
     - Random weights, game zero
     - Uses the form. Older runs remain in the archive.
   * - **Pause → Resume**
     - Current job in memory
     - Continues the same session and keeps its original target.
   * - **Stop → Continue latest**
     - Most recently saved checkpoint
     - Reloads its configuration, weights, optimizer, random states and
       replay index. Adds its saved number of games.
   * - **Restore & train**
     - A selected checkpoint
     - Starts a new branch immediately. Keeps the saved counters and
       model state, with an empty replay buffer.

.. important::

   **Continue latest** uses the configuration stored in the checkpoint.
   Editing the Training form affects a new run. To change the number of
   additional games on a continuation, use ``train --resume`` from the CLI.

For a starter run at 1,000 games, **Continue latest** normally adds another
1,000. If you stopped at 640 and want to reach exactly 1,000, add 360.
For the 10-game trial above, add 990. Before using ``latest``, check the most
recent ID and run in the correct data folder. Close or stop the active
training job before starting another writer.

.. code-block:: powershell

   uv run chess-ai-studio checkpoints
   uv run chess-ai-studio train --resume latest --games 360

The most recent model can differ from the champion. Evaluation measures
the saved model. It does not update the weights. See :ref:`champion` for
the promotion test.

.. _game-end:

.. index:: ply, threefold repetition, draw, checkmate

Does every game end in a win?
-----------------------------

A **ply** is one side's move. The default has no ply cap or resignation.
Checkmate wins. Stalemate, insufficient material, automatic fivefold
repetition and the 75-move rule produce draws. Both sides claim a draw as
soon as the threefold or 50-move rule permits it, including a valid claim
based on an intended move. Checkmate takes priority.

A legal draw counts as a completed game and gives every position a zero
value target. If a positive ``max_plies`` limit interrupts a nonterminal
game, the job reports an error. The unfinished group contributes no
training records. See :ref:`resume-errors` for recovery.

Monitor progress
----------------

* **Dashboard** shows the newest run, its current and champion checkpoints,
  the self-play record from White's perspective, and games remaining until
  the next benchmark. After a boundary the countdown resets.
* **Training** shows committed games, optimizer steps, batch time, positions
  per second and recent job events. The live board gets a sample every ten
  plies. With multiple workers, samples can come from different games.
* **Policy loss** measures agreement with the search distribution. **Value
  loss** measures prediction error against eventual outcomes. A missing
  value means that group performed no update. With several updates the
  displayed values are from the last one.
* **Checkpoints** lists retained snapshots. A recovery snapshot may be
  replaced on the next commit. Use :guilabel:`Play` or schedule a match
  to retain an individual snapshot.

Estimate time from a representative trial. At 80 plies per game and
20 positions per second, 1,000 games take roughly 4,000 seconds of
self-play and updates. This hypothetical estimate excludes checkpoint
writes and evaluation. Actual lengths and throughput vary.

Next, :doc:`set up the fixed benchmark <evaluation>` or
:doc:`look up a training control <parameters>`.
