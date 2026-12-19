Parameter reference
===================

Find a control by its label or CLI flag. The **bold** entry is the
default, followed by its accepted range or choices. Sphinx reads these
values from the application's validation models at build time. Training
defaults refer to **smoke**. The :ref:`profiles` table shows which values
the other profiles replace.

.. contents:: Jump to a control group
   :local:
   :depth: 1

.. tip::

   Change one setting at a time and keep the evaluation protocol fixed.
   If training is slow, measure positions per second before reducing
   search effort. If play feels slow, change the Play AI budget alone.

Run size and hardware
---------------------

.. list-table::
   :header-rows: 1
   :widths: 26 24 50

   * - Control and flag
     - Default · limits
     - What changes
   * - Games ``--games``
     - |train.games|
     - Additional completed games in this session. A larger value increases
       total work. A continuation adds this many to the saved count.
   * - Blocks ``--blocks``
     - |train.blocks|
     - Number of residual blocks. More blocks add depth, compute and
       intermediate activations. Choose at the start of a new run.
   * - Channels ``--channels``
     - |train.channels|
     - Width of the shared network. Doubling it roughly quadruples the
       weights in the internal convolutions. Keep it fixed on resume.
   * - Workers ``--workers``
     - |train.workers|
     - Self-play games in parallel. More requests may improve inference
       batching. More workers also share the same frozen weights until
       the group finishes. Try one, then two.
   * - Threads ``--threads``
     - |train.threads|
     - CPU tensor-operation threads in the training worker. Higher values
       can help large networks but add overhead to small 8 × 8 operations.
   * - Device ``--device``
     - |train.device|
     - Where training and self-play run. CUDA requires the
       :ref:`GPU environment <gpu-setup>`. An unavailable device raises an error.
   * - Seed ``--seed``
     - |train.seed|
     - Determines initial weights, per-game randomness and replay sampling.
       Keep the seed on resume. For reproducibility use one CPU worker
       and the same software versions.

.. index:: simulations, exploration, noise, temperature

Self-play search
----------------

These options affect which positions become training data. The
:doc:`search example <learning>` shows how the prior, exploration bonus
and visit distribution interact.

.. list-table::
   :header-rows: 1
   :widths: 26 24 50

   * - Control and flag
     - Default · limits
     - What changes
   * - Simulations / move ``--simulations``
     - |train.simulations|
     - Tree traversals per ply. More visits improve the resolution of
       policy targets at additional cost. With two visits there can be
       at most two moves with nonzero target probability.
   * - PUCT constant ``--cpuct``
     - |train.cpuct|
     - Scales exploration relative to the value estimate. Raise it to
       investigate less-visited moves with promising priors. Lower it
       to rely more on accumulated values. Play AI and evaluation use 1.5
       regardless of this self-play setting.
   * - Root noise ``--noise``
     - |train.noise|
     - Fraction of the root prior supplied by a fresh random draw. Zero
       disables noise. One replaces the entire root prior.
   * - Dirichlet α ``--alpha``
     - |train.alpha|
     - Shape of that random draw. Small values produce larger spikes on
       fewer moves. Larger values spread the random mass more evenly.
   * - Warm plies ``--warm-plies``
     - |train.warm_plies|
     - Number of opening half-moves sampled with temperature. At 30
       plies, both sides sample their first 15 moves. Zero selects the
       most visited move from the start.
   * - Temperature ``--temperature``
     - |train.temperature|
     - Below one sharpens the visit distribution. Above one flattens it
       over visited moves. Only warm plies use it. Noise still affects
       search after the warm period.
   * - Max plies ``--max-plies``
     - |train.max_plies|
     - Zero allows normal termination. A positive safety limit stops
       the job at an unfinished game and discards the group. Leave it
       at zero to avoid interruptions in long games.
   * - Mate guard ``--mate-guard``
     - |train.mate_guard|
     - Takes a mate in one when available. Excludes moves allowing mate
       on the next reply if a safe alternative exists. Adds rule checks
       per move. Set tactical fraction to zero before disabling it.
   * - Repetition penalty ``--repetition-penalty``
     - |train.repetition_penalty|
     - Reduces the prior for returning to a previous position. With 0.8
       a returning move keeps 20% of its prior before normalization.
       Useful for repeated shuffles. A draw can still be the best result.
   * - Partner factor ``--partner-factor``
     - |train.partner_factor|
     - Multiples of the usual simulations for one side, alternating colors
       each game. Try 2 with 64 simulations for a 128-visit partner.
       The product cannot exceed 100,000. Extra search costs time.

.. _optimizer-settings:

.. index:: replay capacity, batch size, update schedule, weight decay

Replay and optimization
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 26 24 50

   * - Control and flag
     - Default · limits
     - What changes
   * - Replay positions ``--capacity``
     - |train.capacity|
     - Number of newest positions eligible for sampling. A longer window
       retains more variety and older policies. Disk retention operates
       on whole games. A larger window cannot recover already pruned games.
   * - Batch size ``--batch``
     - |train.batch|
     - Positions sampled per optimizer step. Larger batches average more
       examples and need more memory. Repeated samples are possible,
       especially just after starting or branching.
   * - Optimizer ``--optimizer``
     - |train.optimizer|
     - AdamW adapts step sizes using gradient history. SGD uses a common
       learning rate. Their saved optimizer states are incompatible.
   * - Learning rate ``--lr``
     - |train.lr|
     - Scales parameter changes. Large values can destabilize losses.
       Small values may take many steps. The scheduler reduces the rate
       by 10% every 10,000 updates. Resuming with a different configured
       rate resets the current rate and keeps the schedule's step count.
   * - Weight decay ``--decay``
     - |train.decay|
     - Regularization strength. Larger values shrink weights more
       aggressively. Zero disables it. AdamW applies decay separately
       from the gradient.
   * - Gradient clip ``--clip``
     - |train.clip|
     - Upper bound on the gradient norm before the optimizer step.
       Lowering it limits spikes, but a very low cap can suppress most
       updates.
   * - Update every ``--update-every``
     - |train.update_every|
     - Trigger optimization at multiples of this many completed games.
       Raising the value collects more games between gradient updates.
   * - Updates ``--updates``
     - |train.updates|
     - Number of optimizer steps per trigger. Raising it reuses available
       examples more often and increases compute per game.
   * - Reserved ``supervised_pretraining``
     - |train.supervised_pretraining|
     - Disabled in the schema. There is no flag or form control for
       training on external examples.
   * - Tactical fraction ``--tactical-fraction``
     - |train.tactical_fraction|
     - Reserves a fraction of each batch for :ref:`tactical exercises <tactics>`.
       Requires the mate guard. The rest of the batch uses ordinary replay.
       High fractions reduce the number of ordinary samples.
   * - Auto tune ``--auto-tune``
     - |train.auto_tune|
     - Uses the previous 100 self-play games to adjust update count and
       exploration. See :ref:`improve-latest`. Disable it for trials
       that require fixed hyperparameters.

**Example.** With update every 4, updates 3 and batch size 64, a run from
zero through 100 games has 25 triggers, 75 optimizer steps and 4,800
sampled positions including repeats. The chart reports the last step
in each group that updated.

Saving and scheduling
---------------------

.. list-table::
   :header-rows: 1
   :widths: 26 24 50

   * - Control and flag
     - Default · limits
     - What changes
   * - Save every (games) ``--save-every``
     - |train.save_every|
     - Retain periodic models for play and comparison. A smaller interval
       consumes more disk space. Rolling recovery saves still occur after
       each committed group.
   * - Benchmark every ``--benchmark-every``
     - |train.benchmark_every|
     - Completed games between scheduled benchmarks. Smaller intervals
       increase evaluation time and the number of retained candidates.
       This is independent of the number of games in a benchmark.

.. _evaluation-parameters:

Evaluation controls
-------------------

These are separate from the training form even where the flags have the
same spelling. The saved protocol is the base for new jobs. The
:doc:`evaluation guide <evaluation>` explains which results enter the
anchor and when additional games run.

.. list-table::
   :header-rows: 1
   :widths: 26 24 50

   * - Control and flag
     - Default · limits
     - What changes
   * - Games ``--games``
     - |eval.games|
     - Total anchor games or manual duel length. Must be even. More
       independent pairs reduce uncertainty. Extra comparison matches
       are separate.
   * - Elo settings ``--levels``
     - |eval.levels|
     - Up to five evenly spaced supported settings automatically.
       For an explicit pool, use distinct integers in the discovered
       range with at least one pair per setting. The GUI uses commas
       and the CLI uses spaces.
   * - Limit type ``--limit``
     - |eval.limit|
     - How Stockfish stops searching each move. Nodes limit search work,
       depth requests a search depth and time sets a duration in seconds.
       Time-based results are particularly sensitive to hardware load.
   * - Budget ``--budget``
     - |eval.budget|
     - Nodes and depth require positive integers. Time permits fractional
       seconds up to 600. Set a new budget when changing units.
       An independent watchdog guards against stalled searches.
   * - Simulations / move ``--simulations``
     - |eval.simulations|
     - Model search effort for evaluation, including both models in a
       duel. Keep it fixed to isolate differences in weights.
   * - Seed ``--seed``
     - |eval.seed|
     - Selects the repeatable six-ply opening suite. The same seed
       preserves pair assignments. Stockfish's own weakened play can
       still vary.
   * - Compare champion ``--champion``
     - |eval.champion|
     - Adds a duel when the incumbent differs. A manual comparison
       uses the selected game count. Only scheduled duels can promote.
   * - Mate guard ``--mate-guard``
     - |eval.mate_guard|
     - Controls rule checks for both neural players. A new workspace
       uses the guard. Saved legacy protocols keep it off. Changing
       this option creates a different reference series.
   * - Random baseline ``--random-baseline``
     - |eval.random_baseline|
     - Adds 20 games against uniformly sampled legal moves. Useful when
       the entire Stockfish pool is too strong.
   * - Adaptive extra ``--adaptive``
     - |eval.adaptive|
     - Adds 20 games at the supported minimum for scores below 10%, or
       maximum above 90%, if supported. The original anchor stays intact.
   * - Elo K ``--k``
     - |eval.k|
     - Responsiveness of the sequential diagnostic. Higher values react
       more to the last few games. The fitted chart and its interval
       are unchanged.
   * - Glicko-2 ``--glicko``
     - |eval.glicko|
     - Adds a one-period rating, deviation and volatility to match
       details when reference settings are available.

For a Boolean option, prefix its flag with ``no-`` after the two hyphens
to turn it off, for example ``--no-champion``. To run only the anchor when
other comparisons were enabled previously, also pass
``--no-adaptive --no-random-baseline``.

Desktop and interactive play
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 26 24 50

   * - Control
     - Default · limits
     - What changes
   * - Choose executable
     - |app.engine|
     - Stores the path to trusted Stockfish in this workspace. The
       CLI equivalent is ``--stockfish`` on doctor or evaluate.
   * - Theme
     - |app.theme|
     - Appearance of the desktop window.
   * - CPU threads for play and evaluation
     - |app.threads|
     - CPU tensor threads for play and manual evaluation. Stockfish
       uses one thread where supported. Scheduled jobs execute inside
       the training worker.
   * - Log level
     - |app.log_level|
     - DEBUG is more verbose. WARNING reduces routine output.
       INFO records ordinary job events.
   * - Switch data folder
     - ``data/`` by default
     - Changes the active models, settings and history. No files are
       migrated. Use ``--data-dir`` on later launches.
   * - Play AI opponent
     - Saved ID
     - Pins the selected snapshot for the game. A star marks a champion.
   * - Your color
     - **white** · white / black
     - Sets board orientation and who moves first.
   * - Play AI simulations
     - **128** · 1 to 5,000
     - Sets the search effort for the opponent in the new game. This
       setting has no effect on future training or benchmarks.
   * - Play AI mate guard
     - **on**
     - Uses the same tactical checks as self-play. Uncheck for an
       unassisted game against a checkpoint.

.. _tuning:

Which setting should I change first?
--------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 28 38 34

   * - Goal
     - First experiment
     - What to check
   * - Finish more games per hour
     - Compare one and two workers on short runs with the same profile.
       Keep the number of simulations fixed.
     - Compare positions per second and memory use. Game lengths vary,
       so one unusually short game can make a trial look faster.
   * - Give search a better chance to find alternatives
     - Increase self-play simulations from 32 to 64 on a trial branch.
     - Inspect opening variety and time per position. Keep evaluation
       simulations fixed when comparing the resulting weights.
   * - Reduce repeated openings
     - Check that noise and warm plies are positive. Try a higher
       temperature if only the most visited moves are sampled.
     - Replay the first few moves of several games. Temperature cannot
       give an unvisited move a positive sampling probability.
   * - Learn from more positions per game
     - Increase updates from one to two while keeping the batch fixed.
     - Watch both losses and evaluation results. A small replay window
       can lead to frequent reuse of the same positions.
   * - Measure a model that loses every reference game
     - Enable the random baseline in a manual benchmark, or compare the
       model directly with an earlier checkpoint.
     - Review wins, draws and losses for that match group. These games
       cannot supply a finite Stockfish rating.
   * - Narrow an uncertain rating
     - Use a larger number of pairs for a separate manual comparison.
     - Four times as many pairs halve the score margin. Keep the
       scheduled protocol unchanged for the existing run.

Treat these as trials. Record the starting checkpoint and change one
variable at a time. For a controlled comparison of training settings,
start both branches from the same checkpoint so both start with an
empty replay buffer. See :ref:`continue-run`.
