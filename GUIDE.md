# Guide

Everything the [README](README.md) leaves out: setup in detail, every command,
configuration, the data model, limitations, development and troubleshooting. For
other domains and languages, see [ADAPTING.md](ADAPTING.md); for the results and how
to reproduce them, see [EVALUATION.md](EVALUATION.md).

**Contents:**
[Requirements](#requirements) ·
[Setup in detail](#setup-in-detail) ·
[Commands](#commands) ·
[Configuration](#configuration) ·
[The shipped schema](#the-shipped-schema) ·
[Data model](#data-model) ·
[Limitations](#limitations) ·
[Privacy](#privacy) ·
[Development](#development) ·
[Troubleshooting](#troubleshooting)

## Requirements

| | Needed | Notes |
| --- | --- | --- |
| OS | Linux or WSL2 | Tested on Ubuntu 22.04 under WSL2. macOS and native Windows are untested |
| Python | 3.12 | [`uv`](https://docs.astral.sh/uv/) installs it for you |
| Ollama | yes | Evaluated with 0.30.9 |
| Disk | about 8 GB for the models | `qwen3.5:9b` 6.6 GB, Whisper `large-v3-turbo` about 1.5 GB |
| GPU | NVIDIA with 12 GB | Evaluated on an RTX 3500 Ada Laptop GPU |
| CUDA library | `libcublas.so.12` | Needed by faster-whisper on the GPU |
| Microphone and browser | for the web interface | The command line works from text alone |

**Without an NVIDIA GPU**, transcription runs on the CPU, with two settings changed
(see [step 5](#5-check-the-installation)). A 3.8 s clip took 5.8 s to transcribe on a
32-thread laptop CPU. Running the language model on a CPU was not tested; expect it
to be slow.

## Setup in detail

### 1. Get the code

```bash
git clone https://github.com/azamzubairi/speech2records.git
cd speech2records
```

### 2. Install `uv` and the project

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh    # skip if uv is installed
uv sync --extra ui                                 # Python, packages, dev tools, web interface
```

`uv` creates `.venv/` in the project and installs the versions pinned in `uv.lock`.
Every command below starts with `uv run`, so nothing needs activating.

### 3. Install Ollama and the language model

Install Ollama from [ollama.com/download](https://ollama.com/download), then:

```bash
OLLAMA_KEEP_ALIVE=30m ollama serve     # in its own terminal; skip if it runs as a service
ollama pull qwen3.5:9b
```

### 4. Install the CUDA library (NVIDIA GPU only)

The driver must already work (`nvidia-smi`). On WSL2 it comes from Windows; do not
install a Linux driver inside WSL2. Check whether the library is there:

```bash
ldconfig -p | grep libcublas.so.12
```

If nothing is printed, add NVIDIA's CUDA repository for your distribution and install
`libcublas-12-6`. Step 1 of [`scripts/install.sh`](scripts/install.sh) shows the exact
commands for Ubuntu 22.04, 24.04 and WSL2.

### 5. Check the installation

```bash
uv run s2r doctor
```

Every line should start with `[OK  ]`. It is normal for `model resident` to say the
model is not loaded yet, and for `whisper model` to say it is not downloaded yet:
Whisper is fetched the first time something is transcribed.

Without an NVIDIA GPU, set these two first (or change them in
`config/settings.yaml`):

```bash
export S2R_WHISPER_DEVICE=cpu
export S2R_WHISPER_COMPUTE_TYPE=int8
```

### 6. Load the sample lists

A new database starts with empty lists, and **with empty lists no record can be
completed**, because every place and product has to match an entry. This creates
`data/records.db` with the entries of
[`data/seed/master-data.yaml`](data/seed/master-data.yaml), and changes nothing if
that file already exists:

```bash
uv run python scripts/load_sample_lists.py
```

Run this **before** the first `s2r try` or `s2r ui`, because both create an empty
database. The fields, carts and crops in the sample are invented; the products and
fertilisers are real. Details: [`data/seed/master-data.md`](data/seed/master-data.md).

### 7. Try it

```bash
uv run s2r try "Heute Schiff neun mit Cuprozin null Komma drei Prozent gegen Mehltau gespritzt."
```

It should end with `READY TO WRITE (awaiting confirmation)`. The first request loads
the model and takes about half a minute; later ones take seconds.

## Commands

### Web interface

```bash
uv run s2r ui
```

Open <http://localhost:7860>, record an utterance, answer the questions, correct
anything by hand, and confirm.

### Command line

| Command | What it does |
| --- | --- |
| `uv run s2r doctor` | checks Ollama, the model, Whisper, the schema and the prompts, and prints every setting |
| `uv run s2r try "…"` | runs one utterance from text and shows the record or the questions. Stores nothing |
| `uv run s2r try "…" --followup "…"` | the same, with an answer to the questions; repeatable |
| `uv run s2r try "…" --write` | the same, and stores the record if it is complete |
| `uv run s2r try -i` | a typed conversation, like the web interface. A blank line discards or ends |
| `uv run s2r ui` | the web interface |
| `uv run s2r records` | shows stored records |
| `uv run s2r captures` | lists recordings and transcripts |
| `uv run s2r validate` | checks the schema; `--strict` fails on unconfirmed declarations |
| `uv run s2r selftest` | routes the schema's own examples. A sanity check, not an accuracy figure: the router's prompt contains these examples |
| `uv run s2r gold` | validates hand annotations, if you have any in `data/gold/` |

### Where things are stored

| Path | Contents |
| --- | --- |
| `data/audio/`, `data/captures.jsonl` | recordings and transcripts |
| `data/records.db` | stored records and the lists |

None of these are tracked by git. Each record carries the schema version that
produced it.

## Configuration

| File | What it holds |
| --- | --- |
| [`config/settings.yaml`](config/settings.yaml) | model, decoding, Whisper, thresholds, ports, paths; commented line by line |
| [`config/schema.yaml`](config/schema.yaml) | record types, fields, questions, units, ranges, lists, vocabulary, language |
| [`config/eval.yaml`](config/eval.yaml) | what counts as a correct answer in the evaluation |
| [`prompts/*.md`](prompts) | the instructions each agent receives |
| [`prompts/messages/`](prompts/messages) | every text a user sees, one file per language (`de`, `en`) |

Any setting can be overridden from the environment as `S2R_<SECTION>_<KEY>`, for
example `S2R_UI_PORT=8000`, or by pointing `S2R_SETTINGS` or `s2r --settings` at
another file.

**For reproducible runs:** keep a sized model tag (`qwen3.5:9b`, not `:latest`),
`temperature: 0` and `reasoning_effort: none` (with thinking on, this model returns
empty structured output), and never mix Whisper compute types within one evaluation.

**For speed:** Ollama unloads an idle model after five minutes by default, and
reloading takes about half a minute. `s2r ui` preloads it and keeps it for
`llm.keep_alive` (30 minutes).

## The shipped schema

The shipped schema (`horticulture` 3.2.3) declares six record types:

| Record type | Documents |
| --- | --- |
| `pflanzenschutz` | plant protection: product, dose, target, place |
| `duengung` | fertilising: product, EC value or concentration, place |
| `bewaesserung` | watering: place, speed or amount |
| `bonitur` | crop inspection: finding, severity, place |
| `pflanzung` | sowing, sticking, pricking out, potting |
| `ernte_verkauf` | harvest and sale |

It also declares six hand-maintained lists (master data), such as fields, watering
carts, plant protection products and fertilisers.

## Data model

The database tables are derived from the schema; none is written by hand. Each record
type becomes a table, and each list becomes a table that the records refer to.

<p align="center">
  <img src="assets/database-erd.svg" alt="Entity-relationship diagram: six record tables and six list tables" width="820">
</p>

Dark headers are record tables, light headers the lists. An asterisk marks a value the
application requires before writing, and a dagger a pair of which it requires at least
one. These requirements are enforced by the application, not by SQLite. A plant
protection record with several products is stored as one row per product.

## Limitations

- **Always read the record before confirming it.** The system can store wrong values,
  including plausible-looking wrong amounts. Range checks catch gross errors only.
- **Domain words are the main hearing problem** ("Thripse" heard as "Tripse").
  Findings and varieties are free text and are not checked against a list.
- **One answer to several questions** often loses a quantity; the system then asks for
  it again.
- **A quantity with a unit but no number** ("siebzehn zwölf Kisten" without its comma)
  can end the session with an error instead of a question.
- **Numbers can change on the way:** "fünfunddreißig Kilo" has been stored as 53 kg.
  Harvest amounts have no plausible range.
- **Repeated runs can differ slightly** on another day, despite temperature 0 and a
  fixed seed.
- **It does not implement the full electronic record format** of Implementing
  Regulation (EU) 2023/564, such as EPPO crop codes and BBCH growth stages. Do not
  rely on it for legal compliance.

## Privacy

- Speech recognition and the language model both run locally. The web interface
  creates no public share link, and Gradio analytics are switched off.
- The network is needed to install packages and download the models. After that,
  `export HF_HUB_OFFLINE=1` stops any lookup of a newer Whisper model.
- Recordings, transcripts, labels, results and databases are excluded from git. See
  [`data/README.md`](data/README.md) for how recorded speech is handled.
- No recordings of people are part of this repository.

## Development

```bash
make install     # uv sync --extra ui
make check       # ruff, mypy (strict) and the offline tests; needs no Ollama
make test-llm    # the live-model tests; needs Ollama and takes about 3 minutes
make format      # apply ruff's fixes and formatting
```

346 offline tests pass, and the same checks run on GitHub Actions for every push and
pull request. Of the 53 live-model tests, 51 pass and 2 are expected failures that
document known model limits. `make` clears
`PYTHONPATH` first, so that a shell environment such as ROS cannot shadow the project's
packages.

Conventions: type hints everywhere; no domain vocabulary or user-facing text in
`src/s2r/`; no prompt text, model name, path or threshold in code. Those belong in
`config/` and `prompts/`.

### Repository map

```text
config/            settings, the schema (the whole domain), the scoring rules
prompts/           agent instructions, and user-facing messages per language
src/s2r/           the framework: no horticulture, no German
  audio.py         sample formats
  capture/         recordings and transcripts, stored before any model runs
  asr/             transcription and its vocabulary prompt
  routing/         Context Agent: which record type?
  extraction/      Action Agent: which values?
  clarification/   questions, and reading the answers
  state/           one session's state machine; the only way to a stored record
  schema/          schema format, generated Pydantic models, values and units
  persistence/     derived SQLite tables and validated writes
  eval/            when two values count as equal
  replay.py        the same session without a microphone, for the evaluation
  ui/              web interface
  cli.py           the s2r command
eval/              evaluation tools: run, score, compare, agreement, error causes
tests/             offline and live-model tests
scripts/           sample-list loader, pinned installation, reproduction bundle
data/seed/         sample lists
assets/            logo, badges and the data model diagram
.github/workflows/ continuous integration: lint, type check and offline tests
ADAPTING.md        guide to other domains and languages
EVALUATION.md      results and how to reproduce them
CITATION.cff       how to cite this repository
```

## Troubleshooting

| What you see | What to do |
| --- | --- |
| `Für Gießwagen ist noch nichts eingetragen.` | The lists are empty. Move `data/records.db` away and do [step 6](#6-load-the-sample-lists) |
| `doctor` cannot reach Ollama | Start it with `ollama serve`, and check `llm.base_url` |
| `doctor` says the model is missing | `ollama pull qwen3.5:9b` |
| `libcublas.so.12` not found | Do [step 4](#4-install-the-cuda-library-nvidia-gpu-only), or use the CPU settings of step 5 |
| The first answer takes half a minute | The model is loading. See *For speed* under [Configuration](#configuration) |
| A recording is ignored as silent | Check the microphone; its peak must exceed `whisper.silence_peak` |
| Port 7860 is in use | `S2R_UI_PORT=8000 uv run s2r ui` |
| `FileNotFoundError: eval/gold_dev.jsonl` | The labels are not included. Pass your own with `--gold` |
| Unexpected import errors | Another shell environment may be on `PYTHONPATH`; run `unset PYTHONPATH` |
