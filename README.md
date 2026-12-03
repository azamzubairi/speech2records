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
  <a href="GUIDE.md">Guide</a> ·
  <a href="ADAPTING.md">Adapting it</a> ·
  <a href="EVALUATION.md">Evaluation</a> ·
  <a href="#citation">Citation</a>
</p>

# From Speech to Structured Records

Say what you did; get a checked database row. A worker describes a finished job out
loud. The system transcribes it, works out which kind of record it is, extracts the
values, asks about anything missing or invalid, and stores the record once the
speaker confirms it.

Everything runs on your own machine: speech recognition with
[faster-whisper](https://github.com/SYSTRAN/faster-whisper), language understanding
with [Qwen 3.5](https://ollama.com/library/qwen3.5) served by
[Ollama](https://ollama.com), agents with [Pydantic AI](https://ai.pydantic.dev), and
storage in SQLite. No hosted API is called anywhere in the pipeline.

The shipped configuration documents greenhouse work in **German**. The framework
itself knows nothing about horticulture or German: both come from one file,
[`config/schema.yaml`](config/schema.yaml).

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

The recording is saved before any model runs, and Whisper is primed with the
domain's vocabulary. A Context Agent picks the record type and an Action Agent fills
its fields. Dates, units, plausible ranges and names are then checked by ordinary
code, not by the model: a product or place counts only if it matches exactly one
entry of its list. Whatever is missing or invalid is asked for in one turn, and
nothing is written until the speaker confirms. The database tables are derived from
the schema ([data model](GUIDE.md#data-model)).

## Quick start

You need Linux or WSL2, an NVIDIA GPU with about 12 GB, and about 8 GB of disk for
the models. Transcription can also run on the CPU. Details, the CUDA library and
the CPU settings are in the [guide](GUIDE.md#requirements).

```bash
# 1. The code and its packages
git clone https://github.com/azamzubairi/speech2records.git
cd speech2records
curl -LsSf https://astral.sh/uv/install.sh | sh    # skip if uv is installed
uv sync --extra ui

# 2. The language model; install Ollama from ollama.com/download first
OLLAMA_KEEP_ALIVE=30m ollama serve                 # own terminal; skip if it runs as a service
ollama pull qwen3.5:9b

# 3. Check the installation: every line should start with [OK  ]
uv run s2r doctor

# 4. Load the sample lists, before the first run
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
uv run s2r records   # what has been stored
```

All commands and settings are in the [guide](GUIDE.md#commands). Recordings,
transcripts and records stay in `data/`, which git ignores.

## Adapting it to your own records

Edit `config/schema.yaml`; the code stays as it is. The record types, fields,
questions and database tables all come from that file. [ADAPTING.md](ADAPTING.md)
walks through it. How well the framework performs in a second domain has **not** been
evaluated.

## Results

Two human speakers read 160 unseen test phrases, 320 sessions in all:

| Measure | Result [95 % interval] |
| --- | --- |
| Right record type | 0.9750 [0.9500, 0.9938] |
| Field F1, final record | 0.9322 [0.9114, 0.9510] |
| Whole session correct | 0.7438 [0.6874, 0.7969] |

They read a script in quiet conditions, so this is not evidence for growers speaking
freely in a greenhouse. All measures, the synthetic voices and how to reproduce the
results are in [EVALUATION.md](EVALUATION.md).

## Limitations

- **Read the record before confirming it.** The system can store plausible-looking
  wrong values; range checks catch gross errors only.
- **Domain words are the main recognition problem**, and free-text fields such as
  findings are not checked against a list.
- **One answer to several questions** often loses a quantity, which is then asked for
  again.
- **It is not a compliance tool.** It does not implement the full electronic record
  format of Implementing Regulation (EU) 2023/564.

The full list is in the [guide](GUIDE.md#limitations).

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
formats generated from [`CITATION.cff`](CITATION.cff). The code was written for the
Master's thesis *From Speech to Structured Records: A Multi-Agent LLM Architecture
for Horticultural Documentation*.

## License

[MIT](LICENSE). Copyright (c) 2026 [azamzubairi](https://github.com/azamzubairi).

The lettering in the logo is drawn from [Figtree](https://github.com/erikdkennedy/figtree),
licensed under the SIL Open Font License 1.1 ([text](assets/FIGTREE-OFL.txt)).
