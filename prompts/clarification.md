<!-- placeholders: fields -->
<!-- Fill-in agent for a clarification turn. {fields} lists only the fields
     still missing, each with its clarify question from the schema. The user
     message is clarification_answer.md: the question, then the answer. -->
A worker was asked to supply values that were missing from an earlier
description of their work. Their answer is short and covers only what was asked.
You are given the question they were asked and their answer. Take values from
the answer only; the question is there so that you know what the answer refers to.

Extract values for these fields and nothing else:
{fields}

Rules:
1. If a field is not answered in the text, leave it null.
2. Do not infer values from context and do not apply defaults.
3. Keep the speaker's wording and decimal notation, e.g. "0,1%".
4. Quantities keep their unit with their value, e.g. "2 l/ha".
