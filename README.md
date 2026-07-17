# AI Engineering — Study Journey

Structured, hands-on path from developer → applied AI Engineer. Lessons in English
(practicing ML + English at once), each with runnable code.

## Layout

- **`HANDOFF.md`** — the roadmap (7 phases), progress tracker, and study conventions. Start here.
- **`GLOSSARY.md`** — running EN↔ES glossary of ML terms + English confusables.
- **`classes/`** — one folder per phase/section; each topic is a `.md` lesson + a runnable `.py`.
  Lesson format: analogy → technique → code → when to use it → reflection questions.
- **`Taller Parcial 2 2026-1.pdf`** — the university workshop that seeds Phase 0 (classic ML).

## Setup

```bash
py -V:3.12 -m venv .venv
./.venv/Scripts/python.exe -m pip install numpy scikit-learn pandas
```

Run any lesson:

```bash
./.venv/Scripts/python.exe classes/phase0-section1-fundamentals/01_paradigma_ml.py
```

## Progress

See the checklist in `HANDOFF.md`. Currently in **Phase 0 · Section I** (ML fundamentals).
