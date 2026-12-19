Play, replay and export
=======================

.. index:: Play AI, human game, promotion choice

Play a saved model
------------------

You can play as soon as a checkpoint exists. For a trained opponent,
choose a snapshot with at least one optimizer step. With a sparse update
schedule even a checkpoint with completed games can still have zero steps.

#. Open :guilabel:`Play AI`. Pick the opponent by its short ID and game
   count. A star marks a champion. Alternatively, click :guilabel:`Play` on
   the desired row in :guilabel:`Checkpoints`.
#. Choose your color and set :guilabel:`Simulations`. The default is **128**.
   A larger value gives search more visits and usually takes longer.
   :guilabel:`Mate guard` enables the :ref:`one-reply check <tactics>`
   for this game, even when playing a model trained without it.
#. Click :guilabel:`New game`. If you play Black, the board flips and
   the model moves first. Select a piece and a highlighted square.
   For promotion choose queen, rook, bishop or knight.
#. Use :guilabel:`Undo turn` to return to your turn. If the opponent is
   thinking, undo cancels that search. You can play a different move.

The play service pins the selected checkpoint. Even if training saves a
newer version, the opponent in the current game stays fixed. You can play
while training runs, although both may compete for CPU resources. Human
games neither update the network nor enter the benchmark history.

.. tip::

   For a fair comparison, play both colors against each model with the
   same number of simulations. To obtain a reproducible paired matchup
   between two models, use :doc:`evaluation` instead.

.. index:: PGN, FEN, CSV, replay

Review and save a game
----------------------

On :guilabel:`Play AI`, **Export FEN** writes the current position. **Export
PGN** saves the move sequence, including an unfinished result where applicable.
Export the game before starting a new one or closing the window. Human games
are kept in memory and do not enter the automatic archive.

The :guilabel:`Checkpoints` → :guilabel:`Game archive` table lists self-play
and evaluation games, newest first. Use **Previous** and **Next** to page
through groups of 50. Select **Replay**, then use the arrows or slider to
inspect individual plies. **Export PGN** saves that specific game.

.. list-table::
   :header-rows: 1
   :widths: 20 30 50

   * - Format
     - Contents
     - Use it for
   * - FEN
     - Board and current rule state
     - Sharing a position. A FEN alone cannot recover prior repetitions.
   * - PGN
     - Game headers, moves and result
     - Replaying a game in a chess viewer. Export before replacing your live game.
   * - Games CSV
     - Game metadata, scores and source
     - Filtering by match group or termination. A self-play score is from
       White's perspective. A benchmark score is from the candidate's.
   * - Metrics CSV
     - Training counts, losses, positions and time
     - Comparing throughput and optimization within a run.
   * - Ratings CSV
     - Protocol, sample counts, score, bounds, delta and details
     - Comparing measured strength. Blank numeric values mean unavailable.

Desktop exports go under ``exports/`` in the current data folder. Repeating
an export can replace the same filename. The CSV buttons export the full
table, even if a chart is filtered. Use :ref:`cli-export` to pick a different
filename or export all archived PGNs together.
