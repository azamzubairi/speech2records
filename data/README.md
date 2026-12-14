# `data/`: recordings, records and personal data

This folder is where speech2records keeps what it records and stores. Apart from
this file and `seed/`, everything in it is excluded from version control on
purpose: it holds people's speech.

## What is kept here

| Path | Contents | Tracked by git |
| --- | --- | --- |
| `audio/<date>/*.wav` | Recorded utterances, mono 16-bit PCM at the original sample rate | no |
| `captures.jsonl` | Append-only index: one entry per recording, with its transcript | no |
| `gold/` | Your own evaluation labels: verbatim transcripts and expected field values | no |
| `eval/` | Evaluation runs, including the raw model output for every utterance | no |
| `records.db` | Records written by the pipeline, and the master-data lists | no |
| `seed/` | Sample master data for `records.db` (invented or public; no personal data) | **yes** |
| `README.md` | This file | **yes** |

Transcripts are treated like the audio itself: a verbatim transcript of someone's
speech is no less personal than the recording. Evaluation labels and evaluation runs
contain that same speech again, so they are excluded too.

**Never commit recordings, transcripts, labels, evaluation runs or databases, and
never write a speaker's name into a tracked file.**

## Recording other people

If anyone other than you speaks into the system, get their informed consent
*before* recording, not afterwards. Tell them:

- what the recordings are for;
- what is recorded: their spoken description of their work;
- where it goes: speech2records processes everything on one machine and sends no
  audio or transcript to any online service;
- who will hear or read it;
- what, if anything, will be published (for example aggregate numbers only, never
  the audio);
- that they can withdraw at any time, without giving a reason, and their recordings
  will be deleted;
- how long the recordings are kept, and what happens to them afterwards.

Refer to speakers by an identifier (P1, P2, …) everywhere, and keep signed consent
forms outside this repository.

## Personal data inside the records

A record can name a person even when nobody's voice is in it. In the example schema,
the `durchgefuehrt_von` field names the person who did the work, which is personal
data under the GDPR. When you build evaluation labels, pseudonymise such values
consistently (for example, the same initial for the same person every time). The
spoken name remains in the audio, which is one more reason never to publish it.

## Retention

Decide how long recordings, transcripts and labels are kept before you start, and
write it down. A sensible default is to keep them only as long as the evaluation or
project that needs them, and to delete a speaker's recordings, and everything
derived from them, promptly if they withdraw. Any evaluation run that included
withdrawn recordings should then be repeated without them or marked as superseded.

## Before a recording session

1. Every speaker has given consent.
2. The microphone works: record a short test clip in `s2r ui` and make sure it is
   not rejected as silent (the threshold is `whisper.silence_peak`). A silent
   microphone discovered afterwards means a wasted session.
3. The session date is written down. Relative dates in speech (*heute*, *gestern*)
   are resolved against it, and it cannot be reconstructed later.

## If you cloned this repository

There is no audio here, and none of the original recordings can be recovered from
this repository. It contains the code, the example schema, the sample master data,
the evaluation tools and the reported results: enough to repeat the evaluation with
your own recordings, and nothing that identifies anyone who took part in it.
