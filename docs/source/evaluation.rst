Evaluate a checkpoint
=====================

A benchmark measures how often a saved model scores against a fixed set
of opponents under the same conditions. This reference match is the
**anchor**. It uses a frozen copy of the candidate. A loss to Stockfish
supplies **no training example**.

.. _engine-setup:

.. index:: Stockfish, UCI, benchmark, anchor

Configure Stockfish once
------------------------

#. Install a trusted `Stockfish executable <https://stockfishchess.org/download/>`_
   separately. Extract the archive first. The desktop file picker expects a
   filename beginning with ``stockfish``.
#. When the desktop worker is idle, open :guilabel:`Evaluation` →
   :guilabel:`Choose executable`. Check the detected engine name and expand
   :guilabel:`UCI options`. Use :guilabel:`Check options` to repeat the probe.
#. Leave :guilabel:`Elo settings` empty for automatic selection, or type
   distinct integers separated by commas within the **reported** range.
   The app needs both ``UCI_LimitStrength`` and ``UCI_Elo`` with bounds.
   Without them the automatic pool uses one unrated opponent.
#. Review :ref:`evaluation-parameters`. Choose :guilabel:`Save protocol`
   to use these settings in future scheduled benchmarks. An ordinary
   :guilabel:`Run now` uses the form for that match only.

The engine's Universal Chess Interface (UCI) controls are specific to its build.
Its `strength setting <https://official-stockfish.github.io/docs/stockfish-wiki/Stockfish-FAQ.html>`_
is a reference label. It cannot certify a human tournament rating.

.. important::

   New workspaces enable the :ref:`mate guard <tactics>` in the version 2
   protocol. Older saved benchmarks and queued jobs keep version 1 with
   the guard off. To measure guarded play on an existing model, run a
   separate manual evaluation with **Mate guard** checked. Keep the saved
   protocol unchanged for comparable scheduled results. The fingerprint
   also includes the PyTorch build. If training moves from CPU to CUDA and
   the next evaluation is pending, retry it in the original CPU environment.

What happens at game 1,000?
---------------------------

The default training interval is 1,000 **completed** games, including legal
draws. The interval follows the cumulative count in a run. Reaching it on
the last game of a session still creates a job.

#. The trainer applies any due weight updates, saves the candidate and
   queues a scheduled job in the same metadata transaction.
#. Training waits. The default anchor plays 100 games in 50 pairs. Each
   pair uses one starting line with colors reversed. With five strengths
   that means 10 pairs, or 20 games, per strength.
#. If enabled, additional opponents play separately. Only the Stockfish
   anchor contributes to the performance rating.
#. When the job succeeds, results appear in :guilabel:`Ratings & analytics`.
   Training continues if it still has games to play. Otherwise it finishes.

.. note::

   **100 reference games can mean more than 100 games in total.** With
   Compare champion enabled and a distinct incumbent, the scheduled duel
   adds another 100 games and sometimes 100 more. Optional adaptive and
   random matches can each add 20.

If the engine is missing or fails, the candidate and pending request remain
available. Training can continue. Once idle, fix the path, expand the job
under :guilabel:`Matches & pending jobs` and choose
:guilabel:`Retry outstanding games`. Completed games are reused. An
interrupted pair counts toward a rating only once the job completes.

Run a manual match
------------------

Select a :guilabel:`Candidate` and choose :guilabel:`Stockfish` under
:guilabel:`Opponent`. For a connectivity check use two games, nodes,
a small budget and one model simulation. Uncheck :guilabel:`Compare champion`
to keep this short. Choose :guilabel:`Run now`. This is too little evidence
for a strength claim.

To compare two saved models directly, choose a second checkpoint as the
opponent. Each side uses the same model search budget. Manual duels produce
game records without a Stockfish rating or champion promotion.

.. _champion:

.. index:: champion, candidate, best, protocol fingerprint

Current, candidate and champion
-------------------------------

**Current** is the newest saved training state. **Candidate** is the model
being tested. **Champion** starts as the founding checkpoint of a run.
Only an eligible scheduled head-to-head match can replace it.
A checkpoint can achieve a higher Stockfish estimate and still remain a
candidate. The :ref:`promotion test <promotion-test>` uses direct results
against the incumbent. Continuing training follows the latest weights
regardless of that decision.

Read the results
----------------

* Under :guilabel:`Evaluation`, expand a job for its settings, protocol,
  candidate, match groups and per-opponent wins, draws and losses.
* In :guilabel:`Ratings & analytics`, select one run and protocol. Use
  **Self-play games** for training progress or **Time** for wall-clock
  history. The opponent selector filters the W/D/L trend. The Elo chart
  and pool table remain aggregate results.
* The table shows sample size, score, estimate, interval and change from
  the last lower game count in that run and protocol. A missing delta can
  mean one estimate was unbounded. See :doc:`ratings` for a worked example.
* In :guilabel:`Checkpoints`, replay individual games to see how they ended.

The protocol fingerprint captures the engine and its capabilities, search
limits, opening suite, hardware context and other comparison settings.
A manual match with a different fingerprint creates a separate series.
The scheduled anchor stays fixed. To change it deliberately, save the new
protocol and start a new branch. Retry an existing job with the original
setup. For details see :ref:`benchmark-errors`.
