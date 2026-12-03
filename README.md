# RouteLab

RouteLab classifies customer-support messages for a bank into one of 77 intents
(for example `card_arrival` or `change_pin`) and stores each prediction as a
ticket. The goal of the project is to route confident predictions automatically
and send uncertain ones to a human reviewer, while measuring how much can be
automated at a given quality level.

**Current state:** a working vertical slice. A message goes from a web form or
the JSON API, through a TF-IDF + logistic regression classifier, into SQLite,
and back to a results page. Routing decisions, the review queue, and the
evaluation report are on the roadmap below and are **not implemented yet**.

## What works today

- `POST /api/v1/messages` validates the message (1-1000 characters, no control
  characters), predicts an intent with two alternatives, and stores a ticket.
- `GET /api/v1/tickets/{id}` returns a stored ticket. Tickets survive restarts.
- Every ticket records the model version that produced it.
- A small HTML interface (no JavaScript) for submitting a message and viewing
  the result. Interactive API docs are at `/docs`.
- `routelab data download` fetches BANKING77 from a pinned commit and verifies
  SHA-256 hashes before anything is used.

## Quick start (macOS)

You need Python 3.13. Check with `python3 --version`; if it is missing, install it
from [python.org](https://www.python.org/downloads/) or with Homebrew
(`brew install python@3.13`).

```bash
python3.13 -m venv .venv
source .venv/bin/activate
make install          # pinned dependencies + RouteLab in editable mode
make data             # download and verify BANKING77 (about 1 MB)
make train            # train the classifier (about 15 seconds on a laptop)
make serve            # http://127.0.0.1:8000
```

No `make`? Run the commands inside `Makefile` directly, for example
`python -m routelab train`.

Try the API from another terminal:

```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{"text": "My new card still has not arrived"}'
```

## Tests

```bash
make test
```

The tests train a tiny model on synthetic sentences, so they run offline and do
not need the downloaded dataset.

## Project layout

```
src/routelab/
  datasets.py   pinned sources, checksum-verified download, CSV loading
  modeling.py   TF-IDF + logistic regression pipeline
  bundle.py     save/load the model with its metadata and hash check
  store.py      SQLite schema, migrations, ticket persistence
  service.py    shared logic used by the API and the web pages
  api.py        JSON endpoints
  web.py        HTML pages (templates/ and static/)
  app.py        FastAPI application factory
  cli.py        `routelab` command-line interface
tests/          pytest suite
```

## Known limitations at this stage

- The model is trained on the full official training split with fixed
  hyperparameters. There is no validation split, model selection, or held-out
  evaluation yet, so **no accuracy numbers are claimed**.
- The confidence score is the classifier's highest softmax output. It is not a
  calibrated probability.
- There is no authentication or rate limiting. Run it locally only.
- The model file is a joblib pickle. Only load model bundles you trained
  yourself.

## Roadmap

1. Audited data splits: duplicate and overlap handling, a validation split, and
   a recorded data report.
2. Model selection and a routing threshold chosen on validation data, with a
   held-out test report (accuracy, macro F1, per-class results, uncertainty).
3. Automatic routing versus human review, with a persistent review queue and an
   audit trail.
4. Reliability: idempotent retries, readiness checks, metrics, safe logging.
5. Access control and rate limits for a public demo.
6. Docker image, CI, and repeatable benchmarks.

## Data and license

The code is MIT licensed (see `LICENSE`). BANKING77 is published by PolyAI under
CC BY 4.0 and is downloaded, not stored here. See [`data/README.md`](data/README.md)
for the source commit, hashes, and citation.
