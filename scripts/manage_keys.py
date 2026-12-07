"""Create, list and revoke API keys (FR-13). Uses DATABASE_URL, like the API.

    uv run python scripts/manage_keys.py create --name telegram-bot [--rate-limit 60]
    uv run python scripts/manage_keys.py list
    uv run python scripts/manage_keys.py revoke 3

The plain key is printed once, at creation. Only its SHA-256 hash is stored, so a lost
key cannot be recovered: revoke it and create a new one.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.auth import create_key, list_keys, revoke_key  # noqa: E402
from app.config import Settings  # noqa: E402
from app.models import make_session_factory  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(description="Manage API keys")
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create", help="create a key and print it once")
    create.add_argument("--name", required=True, help="who or what uses the key")
    create.add_argument(
        "--rate-limit",
        type=int,
        default=settings.rate_limit_per_min,
        help=f"requests per minute (default {settings.rate_limit_per_min})",
    )
    sub.add_parser("list", help="list keys (never shows the full key)")
    revoke = sub.add_parser("revoke", help="revoke a key by its id")
    revoke.add_argument("id", type=int)
    args = parser.parse_args(argv)

    settings.check()
    sessions = make_session_factory(settings.database_url)
    with sessions() as session:
        if args.command == "create":
            if args.rate_limit < 1:
                parser.error("--rate-limit must be at least 1")
            key, plain = create_key(session, args.name, args.rate_limit)
            print(f"Created key {key.id} ({key.name}, {key.rate_limit_per_min}/min).")
            print("Copy it now; it will not be shown again:\n")
            print(plain)
        elif args.command == "list":
            keys = list_keys(session)
            if not keys:
                print("No keys yet. Create one with: manage_keys.py create --name <name>")
            for k in keys:
                status = "active" if k.is_active else f"revoked {k.revoked_at:%Y-%m-%d %H:%M}"
                print(
                    f"{k.id:>4}  {k.key_prefix}…  {k.name:<20} {k.rate_limit_per_min:>4}/min  "
                    f"created {k.created_at:%Y-%m-%d %H:%M}  {status}"
                )
        elif args.command == "revoke":
            if not revoke_key(session, args.id):
                print(f"No active key with id {args.id}", file=sys.stderr)
                return 1
            print(f"Revoked key {args.id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
