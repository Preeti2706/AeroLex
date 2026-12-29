# AeroLex v2

AeroLex helps an airline engineering team see which aircraft an Airworthiness
Directive (AD) applies to, why, by when, and what must be done. Each result is
applicable, not applicable or unknown. Missing data always gives "unknown".

AeroLex supports a decision. It never certifies an aircraft as ready to fly.

**Status: early rebuild.** Working today: loading the public BTS Schedule B-43
aircraft list, with a source label on every record. AD matching is not built yet.

**Data:** real maintenance records are private to each airline, so planned demos
will use synthetic records, always labelled as synthetic.

The first version is preserved at tag `v1.0`.

## Setup (Windows CMD)

```
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
copy .env.example .env
pytest
```

Requires Python 3.13. Add your Anthropic and Voyage API keys to `.env`.
