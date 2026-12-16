# Prompts and AI use

> Author: Aaron Herbert. AI-generated: compiled by Claude Code (Anthropic) on 2026-12-16 from Aaron's saved Claude Code session logs, at his request. The prompts quoted below are Aaron's own words. See AUTHORSHIP.md for who wrote each file.

The course allows AI use. This file records how we used it, so the division of labour can be checked.

**Tool.** Claude Code (Anthropic), an AI coding agent that reads files, runs commands and edits code in the repository. We wrote no custom skills, agents or system prompts for it. Its behaviour was steered only by the prompts below and by the written brief in §1.

**Pattern.** Aaron designed the study (proposal, October 2026), then directed the AI in short sessions. The AI wrote the code and ran the jobs. Aaron asked questions, made the decisions, checked the results and interpreted them. The questions that changed the project are in §2.

Prompts are quoted verbatim, typos included. Dates are UTC.

## 1. The brief that scoped the AI (16 Nov 2026)

Aaron's prompt: *"Ok now make a prompt to send off to anither agent that will start working on this. start building and improving. playing around and keep making progress so that I can come back at a later stage and build from there. does that sound good?"*

The AI drafted the brief below; Aaron approved it and pasted it into a fresh session. It deliberately kept the AI to the data foundation and left every design decision to Aaron.

<details>
<summary>The brief (abridged: the full text is in the project notes)</summary>

> **Task: build the foundation for "Backgammon GPT" (weeks 1–2 of an 8-week solo deep-learning project).**
>
> Aaron is a university student (AIM 5007, Neural Networks and Deep Learning). This is his solo final project. [...] Your job is threefold: build the **data and tooling foundation** properly; **measure the facts** he needs for his design decisions; document everything so he can pick it up later *and understand it*. His course says AI use on this project has a "high bar" and overuse is penalised. So stay inside the scope below, and write code a student can read.
>
> **Scope:** (1) pinned Python 3.12 environment with open_spiel, torch, numpy, pytest; (2) explore OpenSpiel's backgammon and write up the findings with runnable examples; (3) GNU Backgammon, time-boxed to about 2 hours, with a documented heuristic fallback; (4) a transcript generator that saves the exact board after every turn, a manifest per dataset, and train/val/test splits **by game**; (5) 2–3 candidate tokenisations, **don't freeze one; Aaron decides**; (6) round-trip and replay tests for every scheme; (7) 5,000-game pilots with a measurement report where **every number must come from a script in the repo, never typed by hand**; (8) a decision memo giving options, measured evidence and a recommendation for each open decision, **leave the choice to Aaron**; (9) a data-loader stub. **Do not write the model.**
>
> **Out of scope:** the GPT model, the training loop, the probes and the controls; training runs; the report and the slides; freezing any design decision; creating or pushing to a GitHub remote. If you finish everything in scope, **stop**.
>
> **Working rules:** commit early and often; seeds everywhere; each step reproducible from one command in the README. **Don't guess facts about OpenSpiel or gnubg. Read the source or run it, and say which you did.**
</details>

Result: the data foundation, tests, `docs/pilot_report.md` and the decision memo `docs/decisions_needed.md` (commits of 16 Nov).

## 2. Prompts that changed the project

| date | Aaron's prompt (verbatim) | what changed |
|---|---|---|
| 2 Nov | "Why are we testing only linbear probing if othello needed non linear?" | Linear probes stay the main test (a weak probe cannot do the work itself), with an MLP probe added as a backup check. |
| 16 Nov | "how do we know the replay wont play the game differently than the original?" | `scripts/replay_all.py`: the replay must choose the *same OpenSpiel action* as the original game, checked at all 1,164,783 decision nodes (commit adbf0ed). |
| 7 Dec | "explain exactly where we are. whats been done? what is therer still to do? i have one week to finihs this. build me a plan(dont implement an yhting for now ...)" | A one-week plan, saved to the project notes. |
| 7 Dec | "accept all" | Aaron froze the nine design decisions by accepting the memo's recommendations (commit 361d68d). The AI then drafted the model, training and probes "for Aaron to own" (commits 3c7a745, dea27d9). |
| 10 Dec | "/goal ... keep building whats useful if it can improve results - note expanding the scope isnt building, only improving s what were looking for" | Overnight work was limited to tightening existing results: loss floor, seed 1 on the other data, 4-token edit, scale check. A third data regime and a tokenisation ablation were ruled out. |
| 11 Dec | "why do we consider the prediction of X,O or EOT useful if it fillows a simple patetrn, surely only actual moves should be considered in our metric?" then "Yes, moves-only" | Headline loss became move-token loss, judged against a computed loss floor (commit dc6a91a). |
| 13 Dec | "the numbers we report shluld be the ones on the best training no? why dies the decision brief incluide the worse miodle numbers?" | Exposed that the headline still used the 90M-token models. |
| 13 Dec | "do it all. make it so all the rsukts are run on that model/data. how long would that take n 2 seeds?" | Every analysis re-run on the 270M-token runs with both seeds; these became the headline (commit 9dd3121). |
| 14 Dec | "are these findings novel? be honest - is it obvious it vould be done or os it real new research. dont just pretend be ocmpletely hosent" | An honest novelty check. The report says the method is Othello-GPT's and the contribution is the extension to a game with dice. |

## 3. Prompts for learning the material

Many prompts were questions to understand the work rather than to build it. Examples: "what does it mean when you say about othello gpt that Nonlinear probes read it" (1 Nov); "how can mlp do some work itself if never given the boards or ruules? amd explain the control" (2 Nov); "Im reading the wlakthrough and i get step 1-4 of the 6 step process but steps 5 and 6 are uncleaer how they work excatly" (16 Nov); "so correct me if im wrong but the probe is really just a su[pervised learnign problem with the actual boatrd in..." (14 Dec); "ok and just explain to me how they tested the model predicts off the board by dong a change" (14 Dec). The answers became `docs/WALKTHROUGH.md`, `docs/MODEL_WALKTHROUGH.md` (with exercises and 15 self-check questions) and Aaron's own study notes.

## 4. Presentation, report and repository

- Midpoint deck (30 Oct) and final deck (14 Dec): drafted by the AI from Aaron's description of what to show (midpoint) and from a slide-by-slide plan agreed with him first (final). These files are in the project folder, not in this repository.
- Final report and repository clean-up (16 Dec). Aaron's goal prompt asked for a report "written plainly for a professor", a repository where "every file names its author and marks what is AI-generated", and a prompts file (this one). The AI drafted the report (`report/`), the file headers, `AUTHORSHIP.md`, this file and the README, and checked every number against `results/`.

The session-by-session AI-use log is in `docs/MODEL_WALKTHROUGH.md` §9.
