# Training and benchmark protocols

The [Sphinx guide](README.md) includes worked examples of [tree search and optimization](source/learning.rst) and [rating intervals and promotion](source/ratings.rst).

## Game rules and tensors

The authoritative state is a python-chess Board with its full move stack. Games end on checkmate, stalemate, insufficient material, automatic fivefold repetition, the 75-move rule, or a valid draw claim. Both sides claim threefold repetition and the 50-move rule whenever allowed, including a claim based on an intended legal move. Mate takes precedence. There is no resignation. Move limits and cancellation discard the unfinished training group. FEN alone cannot recover historic repetition claims.

An input has shape `119 × 8 × 8`. File a is column zero. For White, rank one is row zero. For Black, mirror ranks using `square XOR 56`. Use the current player's orientation for every frame.

- Planes 0–111 encode the current position and seven preceding plies in reverse chronological order. Each group contains the current player's pawn, knight, bishop, rook, queen and king, then the opposing six piece types. Two constant planes mark at least two and at least three occurrences of the frame. Missing history is zero.
- Plane 112 marks White to move. Planes 113–116 give own kingside, own queenside, opposing kingside and opposing queenside rights. Plane 117 marks the en-passant target. Plane 118 holds the halfmove clock divided by 150 and clipped to one.

The action index is `73 × oriented_origin + kind`. Legal moves are enumerated by the rules engine. Its inverse table rejects missing indices.

| Kind | Mapping |
| --- | --- |
| 0–55 | Seven distances from one to seven for each ray in order N, NE, E, SE, S, SW, W, NW |
| 56–63 | Knight file/rank offsets (1,2), (2,1), (2,-1), (1,-2), (-1,-2), (-2,-1), (-2,1), (-1,2) |
| 64–72 | Knight, bishop and rook underpromotions, each ordered by file displacement -1, 0, +1 |

Castling uses the king's ray. Queen promotions and en passant use ordinary rays. The policy head rearranges output channels into row, file and kind order.

## Search and optimization

The residual trunk uses 3×3 convolutions, group normalization and ReLU. A pointwise convolution produces policy logits. A separate head projects to a tanh scalar for the side to move.

Each simulation descends by maximizing `-Q_child + c × prior × sqrt(N_parent + 1) / (1 + N_child)`. Unvisited values start at zero. Expansion applies stable softmax over legal actions only. Terminal rewards are +1, 0 or -1. Every edge reverses perspective during backup. Self-play mixes Dirichlet noise into root priors and samples visit proportions raised to the reciprocal temperature for the first 30 plies by default. Thereafter it chooses the largest visit count. Benchmarks and human play use greedy search without noise.

The optional root guard keeps mating moves when available. Otherwise, when at least one move avoids an immediate mating reply, it removes moves that concede one. Terminal draws are safe. The self-play repetition penalty multiplies the priors of moves returning to a previous position by `1 − penalty` before renormalizing. The optional higher-search partner plays White on odd games and Black on even ones, multiplying the simulation count on its own turns. Both colors use the same frozen network.

Completed games contribute state, sparse normalized visit targets, complete legal support and final outcome from each position's perspective. Replay stores bit-packed binary planes, the exact floating halfmove plane and sparse actions in compressed NumPy files. Uniform sampling with replacement uses the newest configured number of positions. Whole-game retention may keep a prefix of one older shard on disk outside the sampling window.

Self-play games tag mate-in-one and avoidable immediate loss positions by ply. The tactical quota replaces up to `floor(batch × fraction)` draws with distinct tagged positions inside the same window. Legacy shards stay usable for ordinary replay. Automatic tuning uses complete 100-game blocks of training results. It derives effective updates and exploration from mean game length and repetition rate as described in the [training guide](source/training.rst).

Training minimizes legal cross-entropy plus mean squared value error with gradient norm clipping. AdamW is the default and SGD is selectable. The learning rate decays by 10% every 10,000 updates. No external positions, evaluations or opponent moves are admitted into the replay API. The reserved supervised pretraining flag accepts only false.

Workers share frozen inference during a group. The coordinator consumes finished games in game number order. A group never crosses a scheduled evaluation or save boundary. Single-worker CPU is the reproducibility baseline. Different hardware, libraries, parallel batch shapes and Stockfish strength randomization can change results even with the same seeds.

## Durable progress

A training run has a single writer. A checkpoint records the configuration, encoding and action versions, weights, optimizer, scheduler, games, updates and Python, NumPy, CPU and active CUDA RNG states. The app flushes artifacts to sibling temporary files and publishes them with atomic replacement before committing metadata. SQLite publishes the new replay index, metrics, checkpoint and any scheduled job in one transaction. An interruption can leave unreferenced files, which the reader ignores. Rolling recovery snapshots are pruned. Initial, final, scheduled, selected and periodic snapshots remain available.

Pause keeps in-flight work in memory. Stop and close cancel work at search or update boundaries. Resume restores committed progress. Older checkpoints branch into a new run with fresh replay so later samples cannot leak backwards.

## Evaluation and uncertainty

The original v1 protocol has no mate guard. The v2 protocol enables the guard for all neural players in a match, including both sides of a duel. Legacy settings and pending jobs missing this flag use v1. Changing the guard deliberately creates a separate series.

An independent candidate is loaded from disk for evaluation. Desktop training and matches run outside the window process. Scheduled evaluation suspends training until the benchmark completes or reports a recoverable failure. Each completed evaluation game commits individually. Retry restores the same ordinal, seed schedule and model. Match data never enters the training table.

The default anchor is 50 opening pairs. Each pair starts after six seeded legal half-moves generated from sorted UCI moves for this suite alone. White and Black swap. Round-robin allocation distributes pairs across at most five linearly spaced supported UCI strength settings. An explicit pool can override this. One Stockfish thread, 16 MiB hash where supported, a cleared hash per game, 10,000 nodes per move and 32 model simulations per move are the defaults. Time limits use seconds. UCI startup is bounded, and search has an independent 30-second allowance above any requested move time.

The benchmark fingerprint covers protocol version, suite, seed, pool, search settings, engine identity, executable hash, reported options and hardware context. The same fingerprint and run are required for checkpoint deltas. Stockfish's [strength settings](https://official-stockfish.github.io/docs/stockfish-wiki/Stockfish-FAQ.html) provide an internal reference scale only. Engines without usable Elo options yield scores without rating estimates. Optional adaptive and random tests use independent seeds and separate records.

The score is `p = (wins + 0.5 × draws) / games`. Expected score is `E(R,B) = 1 / (1 + 10^((B-R)/400))`. Sequential updates use `R ← R + K × (score - E)` with default K of 20 and the reference mean as the initial value. This order-dependent diagnostic is separate from the performance estimate.

For a single reference use `B + 400 × log10(p / (1-p))`. For a mixture, bisect the monotone game-weighted mean of E across all settings until it matches p. For p equal to zero or one there is no finite unconstrained estimate. The chart and exports leave that estimate empty and use the finite interval endpoint where one exists.

Treat each opening pair's average as one bounded observation. With n independent pairs, the conservative 95% score interval uses `p ± sqrt(log(40)/(2n))` clipped to [0,1] via [Hoeffding's inequality](https://www.cs.rpi.edu/academics/courses/spring06/random/hoefding.pdf). Transform finite endpoints using the same fitted model. The interval quantifies sampling under this suite. It cannot quantify calibration error, hardware bias or dependence between distinct pairs.

The founding checkpoint is champion by construction. Only scheduled head-to-head contests can promote a candidate. At 50 pairs, promote if the lower score bound exceeds 0.5. If the score is at least 0.5 but inconclusive, extend to 100 pairs and apply the same bound. Two planned one-sided tests at 2.5% each control the per-contest error under the stated assumptions. Manual comparisons cannot promote models. Optional [Glicko-2](https://glicko.net/glicko/glicko2.pdf) is a separate one-period diagnostic initialized with rating 1500, deviation 350, volatility 0.06 and tau 0.5. Opponent settings are treated as fixed within the protocol.
