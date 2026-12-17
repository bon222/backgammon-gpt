# Prompts and AI use

> Author: Aaron Herbert. AI-generated: summarised by Claude Code (Anthropic) on 2026-12-16 from Aaron's Claude Code sessions, at his request. Each entry gives what Aaron was asking for, in plain words, not his exact wording.

**Tool.** Claude Code (Anthropic), an AI coding agent that reads files, runs commands and edits code. We used no custom skills, agents or system prompts. The AI was steered only by Aaron's prompts and the brief below.

**How we worked.** Aaron designed the study in the proposal (October 2026). The AI then wrote the code and ran the jobs in short sessions. Aaron asked questions, made the decisions, checked the results and interpreted them.

## The brief that scoped the AI (16 Nov)

Aaron asked the AI to draft a brief for a fresh agent session, then approved it. Its rules:

- **Scope:** build the data and tooling foundation only (environment, OpenSpiel notes, gnubg, game generator, 2–3 candidate tokenisations, round-trip tests, 5,000-game pilots). **Do not write the model.**
- **Decisions stay with Aaron:** measure the options and recommend, but don't freeze any design choice.
- **No invented numbers:** every reported number must come from a script in the repo.
- **No guessing:** read OpenSpiel's or gnubg's source, or run it, and say which.
- **Readable code:** a student must be able to follow and own it.

## What Aaron asked for, and what it changed

| when | what Aaron was looking for | what it changed |
|---|---|---|
| 2 Nov | Why did Othello need nonlinear probes, and shouldn't we use them too? | Linear probes stay the main test (a weak probe can't do the work itself). An MLP probe was added as a backup check. |
| 16 Nov | Proof that replaying a game from its tokens gives the same game, not just a similar one. | The replay check now compares the exact OpenSpiel action at every one of 1,164,783 decision points. |
| 7 Dec | Where the project stood and a one-week plan, before any building. | A plan. Aaron then accepted the decision memo's nine recommendations, and the AI drafted the model, training and probes. |
| 10 Dec | Keep improving the existing results overnight, but don't add scope. | Loss floor, a second seed on the other data, the 4-token edit and the scale check. A third data type and a tokenisation study were ruled out. |
| 11 Dec | Why should easy tokens (whose turn it is, end of turn) count in the loss? Grade moves only. | Move-token loss, judged against a computed floor, became the headline loss. |
| 13 Dec | Report the best-trained models, not the earlier weaker ones, with every analysis on both seeds. | Everything re-run on the 270M-token runs, which became the headline. |
| 14 Dec | An honest answer: is this new research, or an expected replication? | The report presents the work as an extension of Othello-GPT to a game with dice, not a new method. |
| 14–16 Dec | Slides built from a plan agreed first; then a report written plainly for the professor, and a repo where every file names its author and what the AI wrote. | The final deck (kept outside this repo), the report, the file headers, `AUTHORSHIP.md`, this file and the README. |

## Learning prompts

Many prompts were questions to understand the work rather than build it. Examples:
- what "nonlinear probes read it" means;
- how an MLP probe could do the work itself;
- how steps 5 and 6 of the data walkthrough work;
- whether a probe is just supervised learning on the true board;
- how an edit inside the model shows the model uses its board.

The answers became `docs/WALKTHROUGH.md` and `docs/MODEL_WALKTHROUGH.md`, which include exercises and self-check questions. A session-by-session AI-use log is in §9 of the latter.
