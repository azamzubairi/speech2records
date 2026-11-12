# Adapting the framework to a new project

Everything the pipeline knows about *what* is being documented lives in
`config/schema.yaml`. This page walks through changing it. No code is involved.

## What is derived from what

| You declare in the schema | The framework derives |
| --- | --- |
| a record type (`id`, `label`, `description`, `routing_examples`) | a routing target for the Context Agent; a SQLite table named after the `id`; a self-test case per example |
| a field (`name`, `type`, `required`) | a column; a slot in the extraction model; whether the field is asked about when missing |
| `clarify` | the question the speaker hears for that field |
| `vocab_hints` | phrases the transcriber is primed with *while that field is being asked for* |
| `description` on a field | guidance the extraction model sees inside its output schema |
| `unit` on a `quantity` field | the expected unit, stored in a `<name>_unit` column and shown in the question; a value in another unit the record type declares is not kept in this field |
| `units` on a `quantity` field | the permitted units; a number without one of them is asked for its unit alone |
| `require_one_of` on a record type | a set of fields of which one must be filled; one question for the set |
| `type: boolean` | a yes or no, stored as 1 or 0 |
| `default: today` | filled in by code after extraction — never by the model |
| `only_if_said` on an `enum` or `boolean` field | a value is kept only if the words stating it were said (the enum value itself, or one of the field's `vocab_hints`); enforced by code, not left to the model |
| `plausible` on a `quantity`, `integer` or `decimal` field | per unit, the lowest and highest value the field takes when said in that unit; where two fields take the same unit, a value goes to the one it fits, is emptied if it fits none, and is asked about ("which of the two?") if it fits both and the speaker named neither |
| `repeat` | one row per spoken item, all sharing the header fields |
| a master-data table (`id`, `fields`) | a SQLite table for a hand-maintained list, created empty, with its rules enforced by the database; no routing target and no extraction |
| `language` | which `prompts/messages/<language>.yaml` is used, and the transcriber's language |
| `asr_prompt` | the transcriber's base prompt: prose that names the domain's own terms; write numbers the way they are spoken, since the transcriber copies the prompt's style |
| `vocabulary` | domain terms that the evaluation weighs higher; not sent to the transcriber |
| `unit_spellings` | other ways a unit is said or written, keyed by the spelling that is stored; a quantity in any of them is recorded in that one spelling |

## Step by step

1. **Describe the record types.** One entry per kind of record. The
   `description` is what the router uses to tell types apart, so write it to
   *discriminate*: say what distinguishes this type from its neighbours, not
   just what it is. Give at least three `routing_examples` each; `s2r selftest`
   runs them.

2. **Declare the fields.** Pick the narrowest `type` that fits — an `enum` for a
   closed set, a `quantity` for anything spoken with a unit, `string_list` for
   places, `boolean` for a yes or no. If a quantity is spoken in several units,
   list them under `units`. If a record is complete with either of two
   fields, leave both optional and name them in `require_one_of`. Mark `required: true` only for fields the record is unusable
   without: every required field that is missing becomes a question, and five
   questions in a row is a system people stop using. One field name is
   reserved: `unclear_fields` is where the model lists fields that were
   mentioned too vaguely to fill ("last week" for a date), and a schema that
   declares it is refused.

3. **Write the clarification questions** (`clarify`) in the speech language,
   the way a colleague would ask. A generic "Label?" is generated otherwise.

4. **Write short field descriptions.** Positive, independent, with an example
   value. For an amount with several permitted units, name no unit and give
   no example with one: a small model takes a unit it reads there as the unit
   of a number that was spoken without any. Do not describe one field in terms of another ("NOT the
   concentration"): with a small local model that reliably makes it fuse the
   two into one invented field.

5. **Add `vocab_hints`** for fields whose values the transcriber tends to
   mangle — product names, spoken decimals ("null Komma eins Prozent"), units.

6. **Mark guesses.** Any value you have not confirmed with the domain source
   gets `provisional: true`. `s2r validate` lists them and
   `s2r validate --strict` refuses to pass with any present, so a placeholder
   cannot silently reach an evaluation.

7. **Set the language.** `language: de` or `en` selects the message file. For
   another language, copy `prompts/messages/en.yaml` to `<code>.yaml`,
   translate the values, keep the keys and `{placeholders}`. A test asserts all
   message files have identical key sets. The `weekday` names matter beyond
   display: spoken dates are resolved by finding the weekday's name, so they
   must be the words speakers use.

8. **Validate, then iterate from text.**

   ```bash
   s2r validate            # structure, weak declarations, overlapping descriptions
   s2r selftest -v         # does every routing_example route to its own type?
   s2r try "an utterance"  # routing, extraction and the questions it would ask
   ```

   Only then record audio. Iterating on a schema by speaking is far too slow.

## Master data

Some things are referred to in every record and dictated in none: the
equipment, the products, the places. Declare each such list under
`master_data`. It becomes a table that the framework creates empty and that
you fill by hand.

A master-data field has a `name` and a `type` (`string`, `integer`, `decimal`,
`enum`, `string_list`, `decimal_list` or `reference`). Mark it `required`,
`unique`, give it `enum_values`, a `default`, or `references:` another
master-data table. The database enforces these itself, because nothing
validates a hand-typed row before it is stored.

### Names that must come from a list

When a record names something from one of these lists — a machine, a product —
declare that record field as `type: reference` with `references: <table id>`,
and mark the table's name column (and a list column of other names people use,
if any) `matched: true`:

```yaml
master_data:
  - id: machines
    fields:
      - { name: name, type: string, required: true, unique: true, matched: true }
      - { name: aliases, type: string_list, matched: true }

record_types:
  - id: repair
    fields:
      - name: machine
        label: "Machine"
        type: reference
        references: machines
        required: true
        clarify: "Which machine?"
```

What was spoken counts only if it matches the name or one alias of exactly one
row, ignoring case, spacing and surrounding punctuation. There is no
"close enough": an unknown name, or one shared by two rows, is asked about, and
the question lists the rows. Matching is exact, so list every way a name is
actually said — "Machine 3" and "Machine three" are different words. The list
is read on every turn, so a row added while the system runs is found at once.
A stored record holds the row's `_id` (a real foreign key) and, beside it, the
words that were said, in `<field>_spoken`.

Until a list has rows, nothing can name one of them, and every record that needs
one stays open with a question saying so.

## Several projects on one machine

Each project is a schema file. Point `paths.schema_file` in the settings at it,
or pass `s2r --schema path/to/other.yaml`, or set `S2R_PATHS_SCHEMA_FILE`.
Give each its own `paths.data_dir` so records and captures do not mix.

## Changing what the agents are told

`prompts/*.md` are the agent instructions. They are deliberately generic —
they contain no domain terms — and rarely need editing. If they do, keep the
`<!-- placeholders: … -->` header accurate; the set is checked at startup.

The one rule in `extraction.md` that matters most, and the reason it is so
emphatic: a small model will otherwise fill a field it *knows* the answer to
(a product's usual waiting period) rather than leave it null. For records that
must be accurate, an invented value is worse than a question.

## What you cannot express, and what to do about it

The schema is declarative. There is no way to attach code, conditions or
computed fields, and that is intentional: the moment domain logic lives in
Python, the framework is no longer retargetable by editing configuration. If
a project genuinely needs something the format cannot say, extend the format
in `src/s2r/schema/domain.py` so every project benefits — do not add a special
case.
