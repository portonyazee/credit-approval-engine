# Credit Approval Engine (CAE) MVP

Phase 1 (MVP) implementation per `tech-spec.md`.

## Komponen
- `cae-api`: REST API sinkronus (FastAPI + Uvicorn).
- `cae-review-ui`: Server-rendered dashboard analis (FastAPI + Jinja2).
- `cae-trainer`: Batch training pipeline (LightGBM + Optuna).

## Quickstart Lokal

```powershell
# 1. Install dependencies (pakai uv atau pip)
pip install -e ".[dev,trainer]"

# 2. Bring up infra
docker compose up -d

# 3. Migrate DB
alembic upgrade head

# 4. Generate stub model
python scripts/train_stub_model.py

# 5. Seed dev data
python scripts/seed_dev_data.py

# 6. Run API
uvicorn cae.main:app --reload --port 8000
```

## Layout
- `cae/` - kode aplikasi (lihat tech-spec section 1.2)
- `tests/` - unit + integration tests
- `scripts/` - utility scripts (seed, stub model, dsb)
- `docs/runbooks/` - operational runbooks

Lihat `tech-spec.md` di repo root untuk detail desain.
