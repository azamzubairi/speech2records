# From Speech to Structured Records

Spoken descriptions of completed work become validated database rows — running
entirely on the local machine. A worker says what they did; the system
transcribes it, decides which kind of record it is, extracts the field values,
asks for anything missing, shows the result (any value can be corrected by hand
before saving), and writes it on confirmation.

```
audio ─▶ capture store ─▶ ASR ─▶ Context Agent ─▶ Action Agent ─▶ Session ─▶ SQLite
        (disk first)   whisper   which record    which values    ask for      derived
                                 type?                           missing      tables
                                                                 fields ◀─┐
                                                          Clarifier ──────┘
```

The framework is domain-agnostic. **Everything it knows about what is being
documented comes from one file, `config/schema.yaml`**: the record types, their
fields, which are required, the questions to ask, and the vocabulary to prime
speech recognition with. The database tables, the extraction models and the
clarification dialogue are all derived from it. The shipped schema documents
horticultural work in German; adapting the framework to another domain or
language means editing that file, not the code.

Stack: faster-whisper · Qwen 3.5 via Ollama · Pydantic AI · Pydantic · Python 3.12.
Nothing leaves the machine.

## Install

Requires Python 3.12 (managed by `uv`), [Ollama](https://ollama.com), and a GPU
for comfortable latency (CPU works; set `whisper.compute_type: int8`).

```bash
uv sync --extra ui          # project + dev tools + the web interface
ollama serve                # in another terminal
ollama pull qwen3.5:9b

s2r doctor                  # checks Ollama, the model, Whisper, the schema, the prompts
```

Every entry point is also available as a `make` target (`make install`,
`make check`, `make test-llm`); `make` clears `PYTHONPATH` first so a stray
shell environment cannot shadow the virtualenv.

## Configure

Two files, both commented line by line:

| File | What it holds |
| --- | --- |
| `config/settings.yaml` | model tag, Ollama URL, decoding settings, Whisper settings, thresholds, ports, paths |
| `config/schema.yaml` | record types, fields, types, required-ness, clarification questions, ASR vocabulary, language |

And two folders you may edit but usually won't:

| Folder | What it holds |
| --- | --- |
| `prompts/*.md` | the instructions each agent receives; placeholders are documented at the top of each file |
| `prompts/messages/<lang>.yaml` | every string a user sees, per language; the schema's `language` picks the file |

Any settings key can be overridden from the environment as
`S2R_<SECTION>_<KEY>`, e.g. `S2R_LLM_MODEL=qwen3.5:9b`, or by pointing
`S2R_SETTINGS` (or `s2r --settings`) at another file. Nothing in `src/` needs
editing to change behaviour.

For reproducible runs: keep a sized model tag (`qwen3.5:9b`, not `:latest`), leave
`temperature: 0`, keep `reasoning_effort: none` (with thinking on, qwen3.5
returns empty structured output), and do not mix Whisper compute types within
one evaluation. The settings file says all of this next to each key.

Ollama unloads a model five minutes after its last request, and reloading the
9B weights takes roughly half a minute — so a pause between utterances is what
costs you, not the inference. `s2r ui` preloads the model and holds it for
`llm.keep_alive` (default 30m); `s2r doctor` reports whether it is resident. For
other entry points, or to keep it longer than any one run, start the server with
`OLLAMA_KEEP_ALIVE=30m ollama serve`.

## Run

```bash
s2r validate                # checks the schema; --strict fails on unconfirmed declarations
s2r try "Wagen 4 gegossen, 40 Prozent."
s2r try "Wagen 2, Previcur gegen Pythium." --followup "0,15 Prozent"
s2r try -i                  # a typed conversation: answer each question as it is asked
s2r selftest                # routes every routing_example in the schema; reports accuracy
s2r ui                      # record from a browser at localhost:7860
s2r records                 # what has been stored
s2r captures                # recorded audio and transcripts
```

`s2r try` runs the whole pipeline from text, with `--followup` for the
clarification turns and `--write` to store the result. `s2r try -i` asks for
each answer as the question comes, then for confirmation, then for the next
record — the web interface's conversation, typed. A blank answer discards the
draft; a blank line with nothing in progress, or Ctrl-D, ends it. It is the fast way to
iterate on a schema: seconds per attempt instead of speaking into a microphone.

Audio is written to `data/audio/` and indexed in `data/captures.jsonl` *before*
any model runs, so a failure downstream costs a retry, not the recording. That
store doubles as the evaluation corpus. Confirmed rows go to `data/records.db`,
each stamped with the schema version that produced it.

## Adapt to a new project

See [ADAPTING.md](ADAPTING.md). In short: edit `config/schema.yaml`,
run `s2r validate` and `s2r selftest`, iterate with `s2r try`. The tables and
the dialogue follow.

## Develop

```bash
make check       # ruff + mypy (strict) + the offline test suite
make test-llm    # the tests that need a live model
```

Tests that need Ollama are marked `llm` and deselected by default, so the suite
runs green with the server stopped.

## Repository map

- `src/s2r/` — the core: knows nothing about horticulture, German, or any prompt
- `config/` — settings and the schema
- `prompts/` — agent instructions and per-language messages
- `tests/`, `data/`
- `ADAPTING.md` — how to point the framework at a new domain or language
