# pro-ledin-healthos

[![skills.sh](https://skills.sh/b/ledin-pro/healthos)](https://skills.sh/ledin-pro/healthos)

Recognize an external family medical archive (PDFs, scans, photos) into tracked
Obsidian Markdown that mirrors the source folder structure one-to-one. OCR is
delegated to the [`pro-ledin-ocr`](https://github.com/ledin-pro/ocr) package,
imported as a library. HealthOS never interprets medical content — it only
transcribes and mirrors.

- Import name: `pro.ledin.healthos`
- Console script: `healthos`
- PyPI: `pro-ledin-healthos`

## Install

```bash
pip install pro-ledin-healthos            # pulls in pro-ledin-ocr
pip install "pro-ledin-healthos[vision]"  # + OpenAI-compatible vision engine
pip install "pro-ledin-healthos[easyocr]" # + EasyOCR
pip install "pro-ledin-healthos[paddle]"  # + PaddleOCR
```

System binaries `poppler` and `tesseract` are required for the local OCR path.

## Configure

Set the `AGENT_HEALTH_*` environment variables (see `skills/healthos/SKILL.md` for the full
list):

```bash
export AGENT_HEALTH_SOURCE_DIR=/absolute/path/to/source   # ':'-separated for many
export AGENT_HEALTH_TARGET_DIR=/path/to/vault/03-areas/health
export AGENT_HEALTH_CACHE_DIR=~/Library/Caches/healthos
export AGENT_HEALTH_OCR_ENGINE=vision
export AGENT_HEALTH_CACHE_IGNORE_PROFILE=healthos_version  # optional; default
# vision engine also needs:
export AGENT_HEALTH_VISION_API_URL=http://127.0.0.1:1234/v1
export AGENT_HEALTH_VISION_API_KEY=token
export AGENT_HEALTH_VISION_MODEL=model-name
```

Never store real credentials in tracked files.

`vision` sends medical document images to the configured external endpoint.
Use it only with explicit user consent and an endpoint whose access, retention,
training, and deletion policies are acceptable for protected health information.
Leave `AGENT_HEALTH_VISION_API_URL` unset only when intentionally using OpenAI's
default endpoint.

### Upgrade from 0.6

- Replace `healthos index --check` with `healthos check`.
- Normal cache hits no longer overwrite existing output files.
- Use `--force-ocr` to refresh OCR and `--force-overwrite` to permit replacing
  an existing output. Both are required to re-OCR a manually changed output.
- HealthOS writes `<cache>/manifest.json` to track generated outputs safely.

## Run

```bash
healthos index                         # recognize misses; preserve existing files
healthos index --dry-run               # preview index actions
healthos index --force-ocr             # refresh OCR where overwrite is safe
healthos index --force-overwrite       # restore existing output from cache
healthos index --force-ocr --force-overwrite
healthos index --single-file scans/report.pdf
healthos check                         # verify source/cache/output/manifest state
healthos prune --dry-run               # preview orphan cleanup
healthos prune                         # remove orphan cache and generated output
```

Cache hits with existing matching output are skipped. Changed output is treated
as a user edit and preserved. `--force-ocr` alone does not overwrite it;
`--force-overwrite` is explicit permission to replace existing output.

The cache profile hashes OCR-affecting settings. `healthos_version` remains in
profile metadata but is ignored by default. Override the ignored fields with
`AGENT_HEALTH_CACHE_IGNORE_PROFILE` or `--ignore-profile`.

By default HealthOS imports the installed `pro-ledin-ocr` package. Set
`AGENT_HEALTH_OCR_SCRIPT=/path/to/ocr.py` to load an alternative
`ocr.py`-shaped module from a file instead (importlib escape hatch).

## Development

Local dev resolves `pro-ledin-ocr` from a sibling `../ocr` checkout via
`[tool.uv.sources]` in `pyproject.toml`:

```bash
uv run --extra dev pytest
uv build
```

To test against the published `pro-ledin-ocr` from PyPI instead (as CI does),
add `--no-sources`:

```bash
uv run --no-sources --extra dev pytest
uv build --no-sources
```

## License

MIT
