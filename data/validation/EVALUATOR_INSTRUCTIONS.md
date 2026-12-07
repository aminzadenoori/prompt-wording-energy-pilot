# Instructions for evaluators (E1, E2)

Fill ONLY your own sheet, independently. Do not open any other file in this repository, the protocol PDF section 4, or any readability/similarity score before your sheet is locked.

Each row shows two task instructions (Text 1, Text 2) that would be inserted into the fixed prompt described in `fixed_context`. Answer `yes` or `no` in each criterion column; explain any `no` in `comments`.

- **C1_same_meaning**: Both texts have the same meaning, objective, constraints, class definitions and output format (protocol §2 criterion 1). yes/no
- **C2_grammar_text1**: Text 1 is grammatically correct and naturally worded (criterion 2). yes/no
- **C2_grammar_text2**: Text 2 is grammatically correct and naturally worded (criterion 2). yes/no
- **C5_zero_shot**: Both texts are zero-shot: no examples, no request for a reasoning trace, final answer only (criterion 5). yes/no
- **C6_only_instruction_varies**: Inserted into the fixed prompt shown in 'fixed_context', only the task instruction differs; input, role and output-format blocks are unchanged (criterion 6). yes/no

Return the sheet as CSV with the same columns. Also state whether you had seen any FRE, MIS or word-count values, or the A/B labels, for these texts before judging.
