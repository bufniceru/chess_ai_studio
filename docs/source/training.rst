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
   * - improved
     - |improved-blocks|
     - |improved-channels|
     - |improved-simulations|
     - |improved-batch|
     - |improved-capacity|
     - |improved-games|
   * - extended
     - |extended-blocks|
     - |extended-channels|
     - |extended-simulations|
     - |extended-batch|
     - |extended-capacity|
     - |extended-games|

Simulations are counted per move. Replay capacity is measured in positions.

**Smoke** checks the pipeline. **Starter** is a useful first experiment.
**Improved** enables extra replay updates, targeted tactics and automatic
adjustments. It also doubles the starter search effort.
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
   * - **Improve latest**
     - Most recently saved checkpoint
     - Opens an editable continuation. Select **Saved** to start with the
       previous values. **Continue with edits** starts the work.
   * - **Restore & train**
     - A selected checkpoint
     - Starts a new branch immediately. Keeps the saved counters and
       model state, with an empty replay buffer.

.. important::

   **Continue latest** uses the configuration stored in the checkpoint.
   A checkpoint saved before the mate guard was introduced keeps it off
   for an unedited continuation. **Improved** enables it for training.
   For a different number of games, choose **Improve latest**, select
   **Saved**, edit **Games**, then choose **Continue with edits**.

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

.. _improve-latest:

.. index:: Improve latest, partner factor, auto tune

Improve an existing model
-------------------------

#. When idle, open :guilabel:`Training` → :guilabel:`Improve latest`.
   Check the model ID and game count. The preview leaves the run untouched.
#. Choose :guilabel:`Improved` to apply the new settings. This preserves
   the network shape, optimizer type, seed, replay history and counters.
   Start with 10 additional games to measure speed, then continue with
   the number of games left to your target.
#. Check :guilabel:`Device`. For CUDA, launch the :ref:`GPU environment <gpu-setup>`.
   The preset selects at least four workers for CUDA. If memory is tight,
   reduce workers or batch size. A single worker bypasses inference batching.
#. For an optional training partner with more search, set :guilabel:`Partner
   factor` to 2. A factor of 1 keeps equal search budgets. Both sides use
   the same frozen weights. The deeper search plays White on odd-numbered
   games and Black on even ones. Both sides supply visit targets.
   Additional simulations do not guarantee a stronger opponent.
#. Select :guilabel:`Continue with edits`. The session panel shows actual
   settings, the mean inference batch size for parallel games, and tactical
   positions discovered in the latest group.

The improved preset sets 64 simulations, a 100,000-position replay window,
batch size 64, four updates per game, learning rate 0.0005, 40 warm plies,
mate guard on, repetition penalty 0.8 and tactical fraction 0.25.
An ordinary game therefore triggers 256 sampled positions, including up
to 64 reserved :ref:`tactical examples <tactics>`. Positions may recur
across updates.

**Auto tune** recalculates settings at each multiple of 100 games. It uses
the preceding complete block of 100 self-play games in this run. Branches
without a complete block keep the configured settings. For mean length
:math:`L` in plies, update interval :math:`I`, batch size :math:`B`,
tactical fraction :math:`f` and configured update count :math:`U`, it uses

.. math::

   U_{\mathrm{effective}} =
     \max\left(U,\min\left(8,\left\lceil\frac{L I}{B (1-f)}\right\rceil\right)\right).

This aims for one ordinary draw from replay per new position, with a cap
of eight on automatic increases. The configured update count is a floor.
If at least half the block ended by threefold repetition, the trainer adds
0.15 to the repetition penalty and 10 warm plies, capped at 0.95 and 1,000.
Each block starts from the configured values so the changes do not compound.
The evaluation protocol stays fixed. Use :guilabel:`Saved` and disable
automatic tuning to isolate changes in a controlled trial.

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
