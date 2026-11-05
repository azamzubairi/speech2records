# `data/` — recordings, consent and retention

This directory holds recorded human speech. Everything in it except this file and
`seed/` is excluded from version control, and that exclusion is deliberate rather
than incidental.

## What is here

| Path | Contents | Tracked |
| --- | --- | --- |
| `audio/<date>/*.wav` | Recorded utterances, mono 16-bit PCM at the original sample rate | no |
| `captures.jsonl` | Append-only index: one entry per recording, with its transcript | no |
| `gold/` | Gold annotations — verbatim transcripts and field values; `phrases-{train,test}.md` and `recording-script-{train,test}.md` for the synthetic corpus | no |
| `eval/` | Evaluation runs, including raw per-utterance model output | no |
| `records.db` | Records written by the pipeline, and the master data | no |
| `seed/` | The master data loaded into `records.db` (invented or public; no personal data) | **yes** |
| `README.md` | This file | **yes** |

The transcripts are excluded for the same reason as the audio: a verbatim
transcript of someone's speech is not less personal than the recording of it.
The gold annotations and the evaluation runs contain that same speech again.

**This file must never contain a participant's name.** It records that consent
exists and where it is held, not who gave it.

## Consent

Every voice in this directory belongs to someone who was told, before recording,
what the recording is for and what happens to it. No recording is made first and
explained afterwards.

Each participant is told:

- The recording is for a Master's thesis evaluating a speech documentation
  system, supervised at Hochschule Rhein-Waal.
- What is recorded: their spoken description of horticultural work, read or
  paraphrased from prepared scenarios.
- Where it goes: onto one machine, processed locally. **No audio and no
  transcript is sent to any online service at any point** — that is a design
  property of the system, not a promise about handling.
- Who hears it: the author, and one second annotator for a sample of the corpus.
- What is published: aggregate numbers and, at most, short quoted transcript
  fragments with names removed. **The audio is not published.**
- That they may withdraw, without giving a reason, and their recordings are
  deleted.
- How long it is kept, and what happens then (see *Retention*).

### Consent record

Signed forms are held **outside this repository**, offline, with the author.
This table records only that they exist.

| Participant | Consent on file | Date | Sessions | Withdrawn |
| --- | --- | --- | --- | --- |
| P1 | | | | |
| P2 | | | | |
| P3 | | | | |
| P4 | | | | |

Participants are referred to by identifier everywhere — here, in the gold
annotations, and in the thesis.

## Personal data in the records themselves

The `durchgefuehrt_von` field names the person who carried out the work, which
is personal data under GDPR regardless of whose voice says it.

It is **pseudonymised at annotation time**: the gold value is a stable initial,
never a full name, and the same mapping is used throughout (see
`docs/annotation-guide.md` §7). The spoken name remains in the audio, which is
one more reason the audio is not published.

## Retention

Recordings, transcripts and gold annotations are kept until the thesis is
examined, and are **deleted within three months of examination**.

If a participant withdraws, their recordings and every annotation derived from
them are deleted within seven days, and any evaluation run that included them is
re-run without them or marked as superseded.

| | Date |
| --- | --- |
| First recording session | |
| Expected examination | |
| Deletion due by | |

## Before a recording session

1. Consent form signed and filed. The table above updated.
2. Microphone checked — `s2r doctor` reports the input level, and a test clip is
   recorded and confirmed above the silence threshold. Six of the first nine
   recordings made on this project were silent; a session that discovers this
   afterwards is a session wasted.
3. The session date noted. Every relative date in the corpus
   (*heute*, *gestern*) resolves against it, and it cannot be reconstructed
   later.

## If you are reading this because you inherited the repository

There is no audio here — it was excluded from version control and deleted under
the retention terms above. The corpus cannot be reconstructed from this
repository, by design. What survives is the scenario design, the annotation
guide, the evaluation harness and the recorded results, which is enough to
repeat the study with new recordings and not enough to identify anyone who took
part in this one.
