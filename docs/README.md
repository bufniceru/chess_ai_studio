# Chess AI Studio manual

Open `build/docs/html/index.html` in a browser after building, or extract the entire `Chess-AI-Studio-Manual.zip` archive and open its `index.html`. Keep the `_static` directory and `searchindex.js` beside the pages. The search index, fonts, equations and interactive examples work offline. Search returns links without snippets so it can run directly from disk.

## Build the HTML

Use [uv](https://docs.astral.sh/uv/) in a fresh PowerShell window at the repository root. Leave `UV_PROJECT_ENVIRONMENT` unset so the documentation tools stay in `docs/.venv`. The first build downloads the dependencies in [docs/uv.lock](uv.lock). This environment needs neither PyTorch nor Stockfish.

```powershell
uv run --project docs --locked sphinx-build -d build/docs/doctrees -b html -W --keep-going -n -E -a docs/source build/docs/html
Start-Process -FilePath (Resolve-Path 'build/docs/html/index.html').Path
```

For an offline rebuild, add `--offline` before `sphinx-build`. For a faster incremental build, omit `-E -a`. Use the full command after changing the application configuration, profile defaults or project version.

## Make a portable copy

After a successful build, run these commands from the same directory. Repeating them replaces the existing manual archive.

```powershell
New-Item -ItemType Directory -Force -Path dist | Out-Null
Get-ChildItem -LiteralPath 'build/docs/html' |
    Where-Object { $_.Name -notlike '.*' } |
    Compress-Archive -DestinationPath 'dist/Chess-AI-Studio-Manual.zip' -Force
```

## Maintain the guide

- Add reStructuredText pages under [source](source/) and include them in [the main table of contents](source/index.rst). Warnings and unresolved references fail the strict build.
- [conf.py](source/conf.py) reads the application version and imports [the settings models](../src/chess_ai_studio/config.py). A missing or duplicate parameter substitution in [parameters.rst](source/parameters.rst) fails the build. Explain each field's purpose and any constraints involving multiple fields in the same row. The profile table uses values from `PROFILES`.
- If the formulas change, update [the search example](source/learning.rst), [the rating example](source/ratings.rst) and [the interactive calculations](source/_static/examples.js) together. The examples use fictional positions and results. Opening the guide does not access the training workspace.
- The [protocol notes](protocol.md) give the compact format and benchmark specification. The [Read the Docs build configuration](../.readthedocs.yaml) points to this Sphinx project. See the [configuration reference](https://docs.readthedocs.com/platform/stable/config-file/v2.html) and [theme options](https://sphinx-rtd-theme.readthedocs.io/en/stable/configuring.html) when changing the hosted build.
