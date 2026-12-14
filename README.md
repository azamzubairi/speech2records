<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
    <img src="assets/banner-light.svg" alt="speech2records" width="640">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/azamzubairi/speech2records/actions/workflows/check.yml"><img src="https://github.com/azamzubairi/speech2records/actions/workflows/check.yml/badge.svg" alt="Checks"></a>
  <a href="LICENSE"><img src="assets/badge-license.svg" alt="License: MIT"></a>
  <img src="assets/badge-python.svg" alt="Python 3.12">
  <img src="assets/badge-local.svg" alt="Runs fully local">
  <img src="assets/badge-language.svg" alt="Speech: German">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="GUIDE.md">Guide</a> ·
  <a href="ADAPTING.md">Adapting it</a> ·
  <a href="EVALUATION.md">Evaluation</a> ·
  <a href="#citation">Citation</a>
</p>

# From Speech to Structured Records

**Describe a job out loud; get a checked database record.**

speech2records turns a short spoken report of finished work into a validated
database row. It transcribes the speech, decides which kind of record it is,
extracts the values, asks about anything missing or invalid, and stores the record
only after the speaker confirms it.

It runs entirely on your own machine: speech recognition with
[faster-whisper](https://github.com/SYSTRAN/faster-whisper), language understanding
with [Qwen 3.5](https://ollama.com/library/qwen3.5) served by
[Ollama](https://ollama.com), agents built with [Pydantic AI](https://ai.pydantic.dev),
and storage in SQLite. No cloud API is called at any point.

The domain lives in a single file, [`config/schema.yaml`](config/schema.yaml). The
example configuration records greenhouse work spoken in **German**; the code itself
contains no horticulture and no German, so the same pipeline can document other kinds
of work.

## Example

The speaker leaves out where the job was done, so the system asks for that, and
only that:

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

"Cuprozin" was matched to the registered product "Cuprozin progress", "null Komma
zwei Prozent" became `0.2 %`, and "Heute" became a date. Nothing is stored until the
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

1. **Capture.** The recording is saved before any model runs, so nothing is lost if
   a later step fails.
2. **Transcribe.** Whisper is primed with the domain's own vocabulary.
3. **Route.** A Context Agent decides which record type the report belongs to.
4. **Extract.** An Action Agent fills that record type's fields.
5. **Check.** Plain code, not the model, checks dates, units, plausible ranges and
   names. A product or place counts only if it matches exactly one entry in its list.
6. **Ask.** Everything missing or invalid is asked for in a single question.
7. **Confirm.** The record is written only after the speaker confirms it.

The database tables are generated from the schema; see the
[data model](GUIDE.md#data-model).

## Quick start

You need Linux or WSL2, an NVIDIA GPU with about 12 GB of memory, and about 8 GB of
disk space for the models. Transcription can also run on the CPU. The
[guide](GUIDE.md#requirements) covers the details, the CUDA library and the CPU
settings.

```bash
# 1. Get the code and its packages
git clone https://github.com/azamzubairi/speech2records.git
cd speech2records
curl -LsSf https://astral.sh/uv/install.sh | sh    # skip if uv is already installed
uv sync --extra ui

# 2. Get the language model (install Ollama from ollama.com/download first)
OLLAMA_KEEP_ALIVE=30m ollama serve                 # in its own terminal; skip if it runs as a service
ollama pull qwen3.5:9b

# 3. Check the installation: every line should start with [OK  ]
uv run s2r doctor

# 4. Load the sample lists (do this before the first run)
uv run python scripts/load_sample_lists.py

# 5. Try it
uv run s2r try "Heute Schiff neun mit Cuprozin null Komma drei Prozent gegen Mehltau gespritzt."
```

The last command should end with `READY TO WRITE (awaiting confirmation)`. The first
request loads the model and takes about half a minute. If something goes wrong, see
[Troubleshooting](GUIDE.md#troubleshooting).

## Using it

```bash
uv run s2r ui        # web interface at http://localhost:7860: record, answer, correct, confirm
uv run s2r try -i    # the same conversation, typed
uv run s2r records   # list what has been stored
```

Every command and setting is described in the [guide](GUIDE.md#commands). Recordings,
transcripts and records are kept in `data/`, which git ignores.

## Adapting it to your own records

Edit `config/schema.yaml`; no code changes are needed. Record types, fields,
questions and database tables all come from that file, and
[ADAPTING.md](ADAPTING.md) walks through it step by step. Performance in other
domains has **not** been evaluated yet.

## Results

Two human speakers read 160 test phrases that were not used during development,
320 sessions in total:

| Measure | Result [95 % interval] |
| --- | --- |
| Correct record type | 0.9750 [0.9500, 0.9938] |
| Field F1, final record | 0.9322 [0.9114, 0.9510] |
| Whole session correct | 0.7438 [0.6874, 0.7969] |

The speakers read a script in quiet conditions, so these numbers do not show how the
system performs with people speaking freely in a noisy workplace. All measures, the
synthetic-voice results and instructions for reproducing them are in
[EVALUATION.md](EVALUATION.md).

## Limitations

- **Read the record before confirming it.** The system can store plausible-looking
  wrong values; range checks only catch gross errors.
- **Domain words are the main source of recognition errors**, and free-text fields
  such as findings are not checked against a list.
- **One answer to several questions** sometimes loses a quantity, which is then
  asked for again.
- **It is not a compliance tool.** It does not implement the full electronic record
  format of Implementing Regulation (EU) 2023/564.

The full list is in the [guide](GUIDE.md#limitations).

## Project status

This is research software. The version that produced the results above is tagged
[`v0.1.0-evaluated`](https://github.com/azamzubairi/speech2records/tree/v0.1.0-evaluated).
Issues and pull requests are welcome, but there is no guarantee of support or
further development.

## Citation

If you use speech2records in your work, please cite it:

```bibtex
@software{zubairi_speech2records_2026,
  author      = {Zubairi, Azam},
  title       = {speech2records: From Speech to Structured Records},
  year        = {2026},
  institution = {Hochschule Rhein-Waal},
  url         = {https://github.com/azamzubairi/speech2records},
  license     = {MIT}
}
```

GitHub's *Cite this repository* button, in the sidebar, generates APA and BibTeX
entries from [`CITATION.cff`](CITATION.cff). speech2records was developed at
Hochschule Rhein-Waal.

## License

[MIT](LICENSE). Copyright (c) 2026 Azam Zubairi.

The lettering in the logo is drawn from [Figtree](https://github.com/erikdkennedy/figtree),
licensed under the SIL Open Font License 1.1 ([text](assets/FIGTREE-OFL.txt)).
