"""Administrative command. Never expose this entry point as an LLM tool."""
import argparse
import json
from pathlib import Path
from zipfile import BadZipFile

from sqlalchemy.exc import SQLAlchemyError

from database.connection import connect
from .tools.ipeds import download, prepare
from .tools.loader import load


def main():
    parser = argparse.ArgumentParser(description="Validate the 2023 IPEDS pilot and optionally load Supabase")
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--download", action="store_true", help="Fetch missing NCES archives")
    parser.add_argument("--preview", type=Path, help="Save the normalized batch as JSON")
    parser.add_argument("--apply", action="store_true", help="Commit upserts using INGEST_DATABASE_URL")
    args = parser.parse_args()
    try:
        if args.download:
            download(args.raw)
        batch = prepare(args.raw)
        for table, records in batch.items():
            print(f"{table}: {len(records)}")
        if args.preview:
            args.preview.parent.mkdir(parents=True, exist_ok=True)
            args.preview.write_text(json.dumps(batch, indent=2) + "\n")
        if not args.apply:
            print("Dry run. No database connection opened.")
            return
        engine = connect(write=True)
        try:
            load(engine, batch)
        finally:
            engine.dispose()
        print("Committed IPEDS 2023 records.")
    except (ValueError, OSError, BadZipFile) as exc:
        parser.error(str(exc))
    except SQLAlchemyError as exc:
        parser.error(f"Database error ({type(exc).__name__}). Verify credentials, migrations and permissions.")


if __name__ == "__main__":
    main()
