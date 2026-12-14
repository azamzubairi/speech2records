# Evaluation

How well the system works on unseen test speech, and how to repeat the measurement.
Back to the [README](README.md).

## The evaluated build

The results below were produced by the commit tagged
[`v0.1.0-evaluated`](https://github.com/azamzubairi/speech2records/tree/v0.1.0-evaluated)
(*Schema 3.2.3: plausible ranges for doses in ml/L, L/ha and kg/ha*), which was frozen
before the test runs of 23 November 2026. Later commits change documentation, project
metadata, the wording of `s2r doctor`, the defaults of the evaluation scripts and the
continuous-integration setup, and add a script that loads the sample lists. None of
them changes how the pipeline handles speech. To reproduce the results exactly, check
out the tag:

```bash
git checkout v0.1.0-evaluated
```

## Test set

**160 unseen test phrases, plus scripted answers to the questions.** 64 phrases leave
nothing to ask about, and 96 leave exactly one required value missing, vague or
invalid.

## Results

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

**How far this reaches:** two native German speakers, reading a script in quiet
conditions, on one laptop. The phrases and first label drafts were written by a
language model and reviewed by one person. It is not evidence for growers speaking
freely in a greenhouse.

## Reproducing it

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
