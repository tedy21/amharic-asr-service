#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"

backup_dir="${BACKUP_DIR:-$project_dir/backups}"
retention_days="${BACKUP_RETENTION_DAYS:-30}"
if [[ ! "$retention_days" =~ ^[0-9]+$ ]]; then
  echo "BACKUP_RETENTION_DAYS must be a non-negative integer" >&2
  exit 2
fi

mkdir -p -- "$backup_dir"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
temporary_dir="$(mktemp -d "$backup_dir/.tmp.$stamp.XXXXXX")"
destination="$backup_dir/$stamp"
cleanup() {
  rm -rf -- "$temporary_dir"
}
trap cleanup EXIT

# Stream each backup out of its container so the host backup directory can live on
# a separate disk. PostgreSQL is transactionally consistent; SQLite uses serialize().
docker compose exec -T postgres sh -c \
  'pg_dump -U "$POSTGRES_USER" "$POSTGRES_DB"' | gzip -9 > "$temporary_dir/postgres.sql.gz"

if docker compose run --rm --no-deps -T bot python -c \
  'import os, sys; sys.exit(0 if os.path.isfile("/data/bot/bot.sqlite3") else 1)'; then
  docker compose run --rm --no-deps -T bot python -c \
    'import sqlite3, sys; db=sqlite3.connect("/data/bot/bot.sqlite3"); sys.stdout.buffer.write(db.serialize()); db.close()' \
    > "$temporary_dir/bot.sqlite3"
else
  printf 'Bot database has not been created yet\n' > "$temporary_dir/bot.sqlite3.not-created"
fi

docker compose exec -T api tar -C /data -czf - audio > "$temporary_dir/audio.tar.gz"
printf 'Created %s\n' "$stamp" > "$temporary_dir/manifest.txt"
mv -- "$temporary_dir" "$destination"
trap - EXIT

find "$backup_dir" -mindepth 1 -maxdepth 1 -type d -name '20*' \
  -mtime "+$retention_days" -exec rm -rf -- {} +
printf 'Backup saved to %s\n' "$destination"
