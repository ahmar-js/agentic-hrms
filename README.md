# HR policy RAG

Turns HR policy PDFs into searchable, citable chunks in PostgreSQL with pgvector.

## Setup (Windows)

Needs Python 3.10+ and a running PostgreSQL 13+ with
[pgvector](https://github.com/pgvector/pgvector#windows).

opendataloader-pdf, which reads the PDFs, needs Java 11 or later. Install it so that `java` is on
the PATH, or unpack a portable one, such as [Eclipse Temurin](https://adoptium.net), into `.java`
so that `.java\bin\java.exe` exists. Git ignores that folder.

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m policy_pipeline.setup_db
.venv\Scripts\python -m pytest
```

Before `setup_db`, copy `.env.example` to `.env` and fill it in. Never commit `.env`.

## Add a policy or a new version

```
.venv\Scripts\python -m policy_pipeline.pipeline prepare "docs/policies/New Policy.pdf"
.venv\Scripts\python -m policy_pipeline.approve "LA/PC-01" --by "Your Name"
.venv\Scripts\python -m policy_pipeline.pipeline index
```

1. `prepare` parses, structures and checks the PDF, writes its report in `output/review/` and saves it as in
   review. With anything under "Must fix" it is not saved. Preparing the same file again creates no duplicate.
2. Read the report beside the PDF, then approve. Without `--by`, `approve` only shows what changed.
3. `index` cuts all approved policies into chunks and sends only text without an embedding to OpenAI.

A PDF with a policy number that is already approved is a new version. Its report also shows "What changed", and the
corrections and notes that no longer fit, with the old text, the new text and how to add a note for the new text.
Keep the old entries in `docs/corrections.json`: they belong to the old version. A new version must start later than
the one it replaces, which stays in the database and is used until the day before. If a folder has two versions of
one policy, prepare them one at a time, the older one first.

To try something without touching the real data, use another database and output folder in that terminal, and run
`setup_db` first:

```
$env:POSTGRES_DB = "agentic_hrms_test"; $env:OUTPUT_FOLDER = "output/test"
```

The sections below are the single steps, to look at one of them.

## Parse the policies

```
.venv\Scripts\python -m policy_pipeline.parse
```

Reads every PDF in `docs/policies/`, or the file or folder you give it, and saves one JSON file per
policy in `output/parsed/`. Check any page it warns about beside the PDF.

## Build the clause tree

```
.venv\Scripts\python -m policy_pipeline.structure
```

Saves each policy in `output/structured/` as JSON, and as an indented `.txt` outline to check beside
the PDF. Approved corrections and notes on unclear clauses are in `docs/corrections.json`.

## Check and review

```
.venv\Scripts\python -m policy_pipeline.validate
```

Runs all the steps above in memory and saves one report per policy in `output/review/`. A policy
with anything under "Must fix" must not be approved. Look at the "Check" items, and at the clauses at
the end of the report, beside the PDF.

## Save and approve

```
.venv\Scripts\python -m policy_pipeline.pipeline prepare docs/policies
.venv\Scripts\python -m policy_pipeline.approve "LA/PC-01" --by "Your Name"
```

`prepare` writes the review reports and stores each policy as "in review", except those with a "Must fix".
Run it again after changing a correction. `approve` takes one or more policy numbers. It refuses if the
PDF or a correction changed since the policy was saved. An approved version is never changed. When a
newer version is approved, the old one ends the day before the new one starts.

A note on an unclear clause can be added to an approved policy. Write it in `docs/corrections.json`, look at it,
and approve it. The policy text does not change.

```
.venv\Scripts\python -m policy_pipeline.approve "LA/PC-01" --notes
.venv\Scripts\python -m policy_pipeline.approve "LA/PC-01" --notes --by "Your Name"
```

## Cut into chunks

```
.venv\Scripts\python -m policy_pipeline.chunk
```

Cuts every approved policy into chunks, checks them, and stores them without embeddings. If a check
fails, nothing is saved. Safe to run again. Read the result in `output/chunks/`, one file per policy.

## Index and search

```
.venv\Scripts\python -m policy_pipeline.index
.venv\Scripts\python -m policy_pipeline.search "How many sick days do I get?"
```

Both need `OPENAI_API_KEY` in `.env`. `index` sends the text of every chunk that has no embedding yet to
OpenAI and saves the result; run it again if it stops. `search` sends the question, and shows the best
10 chunks with the clauses they refer to. A clause number in the question is looked up directly. An LLM also
rewrites the question in policy wording, which can add up to 5 chunks. It does not write an answer.

```
.venv\Scripts\python -m policy_pipeline.score
```

Runs the questions in `tests/questions.json` and shows how often every correct
clause is in the top 5, the top 10 and everything found. The report and the best similarity of each question are saved in `output/scores/`.

## Answer a question

```
.venv\Scripts\python -m policy_pipeline.answer "How many sick days do I get?"
.venv\Scripts\python -m policy_pipeline.review_answers
```

`answer` sends the clauses that were found to OpenAI and shows the answer, its status (answered, partly,
not_covered or unclear) and the clauses it comes from. An answer that fails a check is not shown.
`review_answers` answers all the test questions and saves them in `output/answers/answers.md` to read.

## Layout

- `policy_pipeline/config.py`: settings from `.env`
- `policy_pipeline/db.py`: database engine and sessions
- `policy_pipeline/models.py`: the seven tables
- `policy_pipeline/setup_db.py`: creates the database and tables, safe to run again
- `policy_pipeline/parse.py`: turns a PDF into ordered blocks of exact text with opendataloader-pdf, checked with
  pdfplumber, and warns about what to review
- `policy_pipeline/structure.py`: builds the clause tree, reads the policy details, applies corrections
- `policy_pipeline/validate.py`: checks each policy and writes its review report
- `policy_pipeline/pipeline.py`: the two commands that run the steps, `prepare` and `index`
- `policy_pipeline/changes.py`: compares a new version with the approved one
- `policy_pipeline/save.py`: stores the policies as in review
- `policy_pipeline/approve.py`: approves reviewed policies
- `policy_pipeline/chunk.py`: cuts approved policies into chunks
- `policy_pipeline/index.py`: gives the chunks their embeddings
- `policy_pipeline/search.py`: finds chunks by meaning or clause number, with the clauses they refer to
- `policy_pipeline/score.py`: scores the search on the test questions
- `policy_pipeline/answer.py`: answers a question and checks its citations
- `policy_pipeline/review_answers.py`: answers the test questions, for review
- `tests/questions.json`: test questions with their correct clauses
- `docs/corrections.json`: approved corrections; each applies only to the exact text it names
- `docs/policies/`: the policy PDFs
- `docs/hr/`: the policy template and the procedure for HR
- `docs/test/`: made-up policies and what they should give. Never load them into `agentic_hrms`
- `tests/`

`setup_db` adds missing tables, and the `links` column of `clauses` and the `clause_positions` column of
`chunks` if they are missing. It changes
nothing else in existing tables.
