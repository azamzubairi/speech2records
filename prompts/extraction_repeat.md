<!-- placeholders: separators, repeat_name -->
<!-- Appended to extraction.md as {repeat_rule} for record types that declare
     a repeat group. {separators} lists the group's separator_hints. -->
5. This record type may describe several items in one utterance. The phrases
   {separators} start a new item. Fields outside "{repeat_name}" are shared by
   all items and must be given once, not repeated per item. If only one item is
   described, return a single item.
