-- Initialise CAE PostgreSQL cluster.
-- Spec section 2.1: cae_app (transactional) + cae_features (feature store)
-- Pada MVP keduanya logically separated dalam satu instance.

\set ON_ERROR_STOP on

-- Buat database cae_features (cae_app sudah dibuat oleh POSTGRES_DB env).
SELECT 'CREATE DATABASE cae_features OWNER cae'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'cae_features')
\gexec

-- Pastikan user cae punya privilege penuh di kedua database.
GRANT ALL PRIVILEGES ON DATABASE cae_app TO cae;
GRANT ALL PRIVILEGES ON DATABASE cae_features TO cae;

-- Aktifkan extension pgcrypto untuk operasi hashing/util di cae_app.
\c cae_app
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- Aktifkan juga di cae_features.
\c cae_features
CREATE EXTENSION IF NOT EXISTS pgcrypto;
