<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
    <img src="assets/banner-light.svg" alt="speech2records" width="640">
  </picture>
</p>

<p align="center">
  <a href="LICENSE"><img src="assets/badge-license.svg" alt="License: MIT"></a>
  <img src="assets/badge-python.svg" alt="Python 3.12">
  <img src="assets/badge-local.svg" alt="Runs fully local">
  <img src="assets/badge-language.svg" alt="Speech: German">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#results">Results</a> ·
  <a href="#usage">Usage</a> ·
  <a href="#adapting-it-to-another-domain-or-language">Adapting it</a> ·
  <a href="#citation">Citation</a>
</p>

# From Speech to Structured Records

Say what you did; get a checked database row. A worker describes a finished job
out loud, and the system transcribes it, works out which kind of record it is,
extracts the values, asks about anything missing or invalid, shows the result for
confirmation, and stores it.

Everything runs on your own machine: speech recognition with
[faster-whisper](https://github.com/SYSTRAN/faster-whisper), language
understanding with [Qwen 3.5](https://ollama.com/library/qwen3.5) served by
[Ollama](https://ollama.com), agents with
[Pydantic AI](https://ai.pydantic.dev), and storage in SQLite. No hosted API is
called anywhere in the pipeline.

The shipped configuration documents greenhouse work in **German**. The framework
itself knows nothing about horticulture or German: both come from one file,
[`config/schema.yaml`](config/schema.yaml).

**Results at a glance**, two human speakers reading 160 unseen test phrases (320
sessions): right record type 0.9750, field F1 0.9322, whole session correct 0.7438.
Intervals and the full picture are under [Results](#results).

## Example

The place is missing, so the system asks for it, and only for it:

```text
> Heute mit Cuprozin null Komma zwei Prozent gegen Mehltau gespritzt.
  record type : pflanzenschutz
    Datum = 2026-11-30
    Schaderreger = Mehltau
    Durchgänge = 2
    item 1 = Pflanzenschutzmittel=Cuprozin progress, Menge=0.2 %
  MISSING     : giesswagen
  - Welcher Gießwagen? (Gießwagen Haus 2 | Gießwagen Haus 3 | …)

> Schiff zehn.
    Gießwagen = Gießwagen Schiff 10
    …
  READY TO WRITE (awaiting confirmation)
```

"Cuprozin" became the registered name "Cuprozin progress", "null Komma zwei
Prozent" became `0.2 %`, and "Heute" became a date. Nothing is stored until the
speaker confirms.

## How it works

```mermaid
flowchart TB
    subgraph understand [Understand]
        direction LR
        rec([Spoken report]) --> cap[Capture<br>to disk first] --> asr[Transcription<br>Whisper] --> route[Context Agent<br>which record type?] --> ext[Action Agent<br>which values?]
    end
    subgraph complete [Complete and store]
        direction LR
        chk[Checks in code<br>dates, units, ranges, names] --> gap{Missing or<br>invalid?}
        gap -- yes --> ask[Ask for all of it<br>in one turn] --> ans([Spoken answer]) --> fill[Clarification agent<br>reads the answer] --> chk
        gap -- no --> conf[Speaker confirms<br>or corrects] --> db[(SQLite)]
    end
    understand --> complete
```

1. **Capture.** The recording is saved to disk before any model runs, so a later
   failure costs a retry and not the recording.
2. **Transcription.** Whisper is primed with the domain's vocabulary, and, for an
   answer, with the vocabulary of the fields being asked about.
3. **Routing (Context Agent).** Assigns the utterance to a record type. When unsure,
   it asks which kind of record it was rather than guessing.
4. **Extraction (Action Agent).** Fills that record type's fields. What was not said
   stays empty.
5. **Checks in code.** Dates, units, plausible ranges and names are resolved and
   validated by ordinary code, not by the model. A product or place counts only if
   it matches exactly one entry of the corresponding list.
6. **Clarification.** Everything missing or invalid is asked for in one turn, and the
   answers are merged into the record.
7. **Confirmation.** The speaker sees the record, can correct any value by hand, and
   confirms. Only then is a row written.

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

### Data model

The database tables are derived from the schema; none is written by hand. Each record
type becomes a table, and each list becomes a table that the records refer to.

<p align="center">
  <img src="assets/database-erd.svg" alt="Entity-relationship diagram: six record tables and six list tables" width="820">
</p>

Dark headers are record tables, light headers the lists. An asterisk marks a value the
application requires before writing, and a dagger a pair of which it requires at least
one. These requirements are enforced by the application, not by SQLite. A plant
protection record with several products is stored as one row per product.

## Results

The evaluated build is the commit titled *Schema 3.2.3: plausible ranges for doses in
ml/L, L/ha and kg/ha*. It was frozen before the test runs of 23 November 2026. Later
commits change only comments, documentation, the license, project metadata and two
default audio paths in the evaluation tools.

**160 unseen test phrases, plus scripted answers to the questions.** 64 phrases leave
nothing to ask about, and 96 leave exactly one required value missing, vague or
invalid.

| | **2 human speakers** | 2 synthetic voices | Correct text instead of audio |
| --- | --- | --- | --- |
| Sessions | 320 | 320 | 480 (160 × 3) |
| Word error rate | **0.0413** [0.0293, 0.0556] | 0.0282 [0.0194, 0.0383] | – |
| Right record type | **0.9750** [0.9500, 0.9938] | 0.9750 [0.9500, 0.9938] | 0.9938 [0.9750, 1.0000] |
| Field F1, final record | **0.9322** [0.9114, 0.9510] | 0.9345 [0.9105, 0.9551] | 0.9804 [0.9670, 0.9908] |
| Whole session correct | **0.7438** [0.6874, 0.7969] | 0.7531 [0.6937, 0.8094] | 0.9062 [0.8562, 0.9500] |
| Asked when something was missing | **0.9792** [0.9489, 1.0000] | 0.9792 [0.9451, 1.0000] | 0.9896 [0.9643, 1.0000] |
| Asked although nothing was missing | **0.1771** [0.0930, 0.2738] | 0.1979 [0.1064, 0.3056] | 0.0625 [0.0000, 0.1395] |
| Wrong record stored without asking | **0.0375** [0.0156, 0.0625] | 0.0187 [0.0031, 0.0406] | 0.0187 [0.0000, 0.0437] |
| Time per session, median / p95 | **5.26 / 6.88 s** | 5.81 / 7.43 s | 5.26 / 6.78 s |

Brackets are 95 % bootstrap intervals, resampled by phrase. Sessions that crashed
count as failures. "Whole session correct" means that the stored record matches in
every field, or, for speech that is not a record, that nothing was stored. The
synthetic voices are ElevenLabs `eleven_multilingual_v2`, used only to produce test
audio; they are reported apart and never averaged with the human speakers.

**What asking back adds:** on the human audio, 30.6 % of sessions were correct
without the question step and 74.4 % with it, a gain of 43.75 points [36.56, 50.95].
Most test phrases were written to need a question, so the size of the gain partly
reflects that design.

**How far this reaches:** two speakers, native German, reading a script in quiet
conditions, on one laptop. The phrases and first label drafts were written by a
language model and reviewed by one person. It is not evidence for growers speaking
freely in a greenhouse.

## Quick start

### Requirements

| | Needed | Notes |
| --- | --- | --- |
| OS | Linux or WSL2 | Developed on Ubuntu 22.04 under WSL2. macOS and native Windows are untested |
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
model is not loaded yet. Whisper is downloaded the first time something is
transcribed.

Without an NVIDIA GPU, set these two first (or change them in
`config/settings.yaml`):

```bash
export S2R_WHISPER_DEVICE=cpu
export S2R_WHISPER_COMPUTE_TYPE=int8
```

### 6. Load the sample lists

A new database starts with empty lists, and **with empty lists no record can be
completed**, because every place and product has to match an entry. This loads the
sample data from [`data/seed/master-data.yaml`](data/seed/master-data.yaml) into
`data/records.db`. It changes nothing if that file already exists.

```bash
uv run python - <<'PY'
import sys
from pathlib import Path

sys.path.insert(0, "eval")
from run_eval import _template_database
from s2r.config import load_settings
from s2r.schema import load_domain

target = Path("data/records.db")
if target.exists():
    sys.exit(f"{target} already exists; nothing changed. Move it away first.")
domain = load_domain(load_settings().paths.schema_file)
_template_database(target.parent, domain).rename(target)
print(f"Sample lists loaded into {target}")
PY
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

## Usage

### Web interface

```bash
uv run s2r ui
```

Open <http://localhost:7860>, record an utterance, answer the questions, correct
anything by hand, and confirm. The server listens on `127.0.0.1` only.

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

## Adapting it to another domain or language

Edit `config/schema.yaml`; the code stays as it is. Declare the record types and
their fields, and the routing targets, extraction models, questions and database
tables are derived from them.

```bash
uv run s2r validate                 # is the schema sound?
uv run s2r selftest -v              # do its examples reach the right record type?
uv run s2r try "an utterance"       # what would it extract and ask?
```

[ADAPTING.md](ADAPTING.md) is the full guide. Tests enforce that the core contains no
domain vocabulary and no user-facing text. How well the framework performs in a
second domain has **not** been evaluated.

## Reproducing the evaluation

### Exact versions

`scripts/install.sh` installs the versions the evaluation used (cuBLAS 12.6.4.1,
uv 0.9.26, Python 3.12.12, Ollama 0.30.9) and stops if the model's digest differs. It
needs Ubuntu 22.04 or 24.04, an NVIDIA GPU with about 12 GB, and `sudo`. **It has not
been run on a second machine**, so treat it as a record of the versions first and an
installer second.

### Running the evaluation tools

The recordings, raw results and labels are **not in this repository**: the recordings
and results contain people's speech, and the labels are kept with them. The tools in
[`eval/`](eval) need your own labels and recordings:

```bash
uv run python eval/run_eval.py --manifest audio/manifest.csv --input audio --set dev --gold my_gold.jsonl
uv run python eval/score.py eval/results/<run>.csv
uv run python eval/compare.py eval/results/<A>.csv eval/results/<B>.csv
```

`--input` is `audio`, `gold-text` (correct text, so recognition errors play no part) or
`gold-text-and-table` (the record type is given as well). `--max-turns 1` switches the
questions off. The label format is defined and documented in
[`eval/gold_schema.py`](eval/gold_schema.py), and each tool's docstring explains its
input and output.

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
  listens on `127.0.0.1`, with no share link and with Gradio analytics off.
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

At the evaluated build, 346 offline tests pass. Of the 53 live-model tests, 51 pass
and 2 are expected failures that document known model limits. `make` clears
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
scripts/           pinned installation and reproduction bundle
data/seed/         sample lists
assets/            logo, badges and the data model diagram used in this README
ADAPTING.md        guide to other domains and languages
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

## Citation

If you use this code in your work, please cite it:

```bibtex
@software{azamzubairi_speech2records_2026,
  author  = {azamzubairi},
  title   = {speech2records: From Speech to Structured Records},
  year    = {2026},
  url     = {https://github.com/azamzubairi/speech2records},
  license = {MIT}
}
```

GitHub's *Cite this repository* button, in the sidebar, offers APA and BibTeX
formats generated from [`CITATION.cff`](CITATION.cff). The code was
written for the Master's thesis *From Speech to Structured Records: A Multi-Agent LLM
Architecture for Horticultural Documentation*.

## License

[MIT](LICENSE). Copyright (c) 2026 [azamzubairi](https://github.com/azamzubairi).

The lettering in the logo is drawn from [Figtree](https://github.com/erikdkennedy/figtree),
licensed under the SIL Open Font License 1.1 ([text](assets/FIGTREE-OFL.txt)).
