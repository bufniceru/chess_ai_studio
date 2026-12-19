# Chess AI Studio

Train a policy/value network from random weights through standard chess self-play, play a frozen checkpoint, and measure its results against a separate Stockfish installation. The app runs locally. No account, external game database, pretrained weights or network connection is needed after setup.

## Documentation

The [Sphinx manual](docs/source/index.rst) covers [training and continuation](docs/source/training.rst), [evaluation](docs/source/evaluation.rst), [playing your model](docs/source/play.rst), [architecture](docs/source/architecture.rst) and [parameter choices](docs/source/parameters.rst). [Build the searchable HTML guide](docs/README.md) to use the interactive search and Elo examples offline.

## Quick start on Windows x64

Use PowerShell from the project directory. Install [uv](https://docs.astral.sh/uv/) and the [Microsoft Edge WebView2 Runtime](https://developer.microsoft.com/en-us/microsoft-edge/webview2/) if absent. Use a current uv release for managed Python downloads. [uv 0.13.15](https://github.com/astral-sh/uv/releases/tag/0.13.15) added CPython 3.15.3. On older uv installations without self-update support, the second block installs the interpreter via a temporary uv.

```powershell
uv python install 3.15.3
uv sync
uv run chess-ai-studio doctor
uv run chess-ai-studio
```

```powershell
uvx --from uv@0.13.16 uv python install 3.15.3
uv sync --locked
```

The interpreter is pinned to [CPython 3.15.3](https://www.python.org/downloads/windows/), the latest stable release checked on December 18, 2026. CPU PyTorch 2.16.0, python-chess, pythonnet, pywebview and the development tools were exercised on this interpreter. The lock targets Windows AMD64 and Linux x86-64. Windows is the verified desktop platform. Linux needs a working pywebview GUI backend. Use the headless CLI for training without desktop dependencies at runtime.

In **Training**, select **smoke** and **Start new run**. When training finishes, choose **Play AI**, a checkpoint and **New game**. Select a piece and then a highlighted destination. The model searches on a background thread. **Checkpoints** contains model history, branch creation and PGN replay. **Evaluation** lets you select a trusted executable and inspect its capabilities. **Ratings & analytics** filters measured results by run and protocol.

## Train, resume and restore

```powershell
uv run chess-ai-studio train --profile smoke --seed 42
uv run chess-ai-studio checkpoints
uv run chess-ai-studio train --resume latest --games 2
uv run chess-ai-studio train --restore best --games 1
uv run chess-ai-studio train --profile starter --games 1000 --workers 2
uv run chess-ai-studio train --help
```

| Profile | Blocks | Channels | Simulations per move | Batch | Replay positions | Default games |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| smoke | 1 | 16 | 2 | 16 | 2,000 | 1 |
| starter | 3 | 64 | 32 | 64 | 100,000 | 1,000 |
| improved | 3 | 64 | 64 | 64 | 100,000 | 1,000 |
| extended | 6 | 96 | 128 | 128 | 500,000 | 10,000 |

A new run always starts from scratch. Resume adds the requested number of games to the most recent checkpoint of its run. Restore starts a new branch at a saved game count with the saved model, optimizer and random state, and an empty replay buffer. Use full checkpoint IDs for a specific model. The first snapshot of each run is the founding champion.

Use Pause and Resume to suspend work in memory. Stop or Ctrl+C keeps the last committed group. With several workers, up to one group of in-flight games must be replayed after interruption. Training can take many hours or days on a laptop. Throughput depends on game length, search budget, hardware and disk speed. A successful smoke run verifies the pipeline. Losses and playing strength can deteriorate.

### Improve a saved model

Open **Training → Improve latest** and confirm the checkpoint ID. Choose **Improved** for the suggested settings or **Saved** to edit the current ones. Check the additional game count and device, then select **Continue with edits**. Ordinary **Continue latest** uses the stored settings. **Play AI** defaults to 128 simulations and a mate guard. The star marks the champion, which can still be the initial random model.

The improved profile uses four updates per game, a 0.0005 learning rate, 40 warm plies, a 0.8 repetition penalty, a 25% tactical replay quota and automatic adjustments every 100 games. On CUDA the preset starts with at least four workers. **Partner factor** defaults to 1. Set it to 2 to alternate a 128-simulation partner against a 64-simulation player using the same weights. More search and optimization increase cost and do not guarantee a rating gain.

For a short continuation from the terminal, use one of the following commands. The second requires the separate CUDA environment described below.

```powershell
.\.venv\Scripts\chess-ai-studio.exe train --resume latest --improve --device cpu --games 10
.\.local\cuda-venv\Scripts\chess-ai-studio.exe train --resume latest --improve --device cuda --games 10 --partner-factor 2
```

## Stockfish and benchmarks

New benchmarks use the mate guard. Existing saved protocols and outstanding jobs keep the previous search behavior. A change to the evaluation guard creates a separate rating series. To compare with an earlier measurement, keep the same guard, budget and PyTorch build. A scheduled job blocked by a CPU/CUDA build change can be retried from the original environment.

Install [Stockfish](https://stockfishchess.org/download/) separately. Select its executable in Evaluation or set it once with `doctor --stockfish`. The engine is a program that runs on your machine, so use a trusted installation. The commands below use the local Windows package path used during verification. Replace it for another installation.

```powershell
$sf = (Resolve-Path '.local\sf19\stockfish\stockfish-windows-x86-64-universal.exe').Path
uv run chess-ai-studio doctor --stockfish $sf
uv run chess-ai-studio evaluate --checkpoint latest --games 2 --limit nodes --budget 50 --simulations 1 --no-champion
uv run chess-ai-studio evaluate --checkpoint latest --games 100
uv run chess-ai-studio evaluate --checkpoint latest --against best --games 10
uv run chess-ai-studio jobs
uv run chess-ai-studio ratings
uv run chess-ai-studio export ratings --output data/exports/ratings.csv
uv run chess-ai-studio export metrics --output data/exports/metrics.csv
uv run chess-ai-studio export games --output data/exports/games.csv
uv run chess-ai-studio export pgn --output data/exports/games.pgn
```

Every 1,000 completed training games triggers a candidate snapshot and a 100-game Stockfish benchmark by default. Change the interval with `--benchmark-every`. Use **Save protocol** or add `--save-protocol` to an evaluation to set future scheduled options. A manual run otherwise leaves the saved protocol alone. The fixed anchor includes paired openings, balanced colors, settings, engine build and search budgets. A different protocol has its own series. Start a branch to change a scheduled anchor.

An enabled champion match and optional random or adaptive opponents add games outside the Stockfish total. Use `--no-champion --no-random-baseline --no-adaptive` for an anchor-only comparison. With missing Stockfish, training continues and the pending job keeps its candidate. Retry from Evaluation or replace JOB_ID in `uv run chess-ai-studio evaluate --retry JOB_ID`. Completed games are reused. The app never converts an unfinished benchmark into a draw.

The internal reference scale reflects configured engine strengths under this protocol. It has no official FIDE calibration. Zero or perfect scores yield a one-sided bound where available. Extremely small samples can leave both ends unbounded. Self-play alone cannot establish absolute strength. See [training and rating protocol](docs/protocol.md).

## NVIDIA CUDA

If the CUDA environment is installed, open **Training → Open CUDA window** from the CPU desktop. The new window opens the same data folder. Check for **CUDA ready** and the GPU name. Choose **Improve latest** and review **Device** before continuing. Edits you have not saved stay in the original window. To go straight to the GPU training page from PowerShell, run

```powershell
.\.local\cuda-venv\Scripts\chess-ai-studio.exe desktop --training
```

CPU is the default. For a compatible NVIDIA driver, use the CUDA 13.2 dependency group. Use a separate environment for GPU commands to keep both installations available.

```powershell
$env:UV_PROJECT_ENVIRONMENT = '.local\cuda-venv'
uv sync --locked --no-group cpu --group cuda
uv run --no-group cpu --group cuda chess-ai-studio doctor
uv run --no-group cpu --group cuda chess-ai-studio train --profile smoke --device cuda
uv run --no-group cpu --group cuda chess-ai-studio
Remove-Item Env:UV_PROJECT_ENVIRONMENT
```

Select CUDA in the training form as well when using the desktop. On 4 GB GPUs start with a small network, few workers and a small batch. Evaluation and interactive play use CPU snapshots. Small searches often run faster on CPU. For parallel play, the inference batcher combines simultaneous requests from separate games.

## Storage, offline use and recovery

The default root is `data` under the current directory. Configure `CHESS_STUDIO_DATA` or put `--data-dir PATH` before the subcommand. In Settings, switching the data folder changes the active session. Use a dedicated local folder, keep it writable and back it up while all workers are stopped. Keep the database and artifact folders together. The app uses SQLite WAL, atomic checkpoint files, compressed replay shards, PGNs, CSV exports and rotating JSON logs. Historical PGNs and pinned snapshots accumulate over time.

```powershell
uv run --offline --no-sync chess-ai-studio
uv run chess-ai-studio --data-dir data/experiment train --profile smoke
uv run chess-ai-studio --data-dir data/experiment train --resume latest --games 1
Get-ChildItem data/logs | Sort-Object LastWriteTime -Descending | Select-Object -First 5
```

## Quality checks and packaging

```powershell
uv sync
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run pytest
$env:STOCKFISH_PATH = $sf
uv run pytest -m stockfish
uv build
```

The real engine test skips when `STOCKFISH_PATH` is absent. Tests use a dedicated disposable `.pytest-studio-tmp` under the repository. Do not place personal files there. Run one suite per checkout at a time.

The source archive includes the lock, tests, documentation and frontend. Extract it and run `uv sync --locked` to reproduce the project setup. The wheel contains the Python package and bundled HTML, CSS and JavaScript. For a standalone wheel environment, explicitly install the CPU version of torch, since the acceleration choice lives in uv dependency groups.

```powershell
uv venv --python 3.15.3 .local/wheel-env
uv pip install --python .local/wheel-env/Scripts/python.exe --torch-backend cpu torch==2.16.0 dist/chess_ai_studio-0.1.0-py3-none-any.whl
uv run --no-project --python .local/wheel-env/Scripts/python.exe -m chess_ai_studio doctor
```

## Troubleshooting

- If uv reports a missing Python download, use the temporary uv command above. If Windows reports a locked executable, close the running desktop or CLI job before syncing.
- If the window fails to render, verify WebView2 and try `uv run chess-ai-studio doctor`. No CDN or development server is required.
- If Stockfish fails to start, check the selected binary, architecture and UCI handshake. Reduce the node or depth budget after timeouts. An interrupted fixed protocol must resume with the original settings.
- If a run hits a move limit, raise `--max-plies` or resume with `--max-plies 0`. Incomplete games provide no reward.
- If the GPU is unavailable or out of memory, check `nvidia-smi` and the CUDA group, reduce `--batch` or resume with `--device cpu`.
- If a checkpoint is incompatible, use a matching model version. Only load trusted local workspaces. Checkpoints use PyTorch's restricted weights-only loader.
