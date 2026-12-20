import os
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.engine import make_url


def setting(key, default=None):
    if key in os.environ:
        return os.environ[key]
    path = Path(__file__).resolve().parents[1] / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip() == key:
                return value.strip().strip("'\x22")
    return default


def connect(*, write=False):
    key = "INGEST_DATABASE_URL" if write else "DATABASE_URL"
    expected = "collegeiq_ingester" if write else "collegeiq_reader"
    if not setting(key):
        raise ValueError(f"Configure {key} in backend/.env")
    url = make_url(setting(key))
    if url.get_backend_name() != "postgresql" or (url.username or "").split(".")[0] != expected:
        raise ValueError(f"{key} must use PostgreSQL role {expected}")
    if url.query.get("sslmode") not in ("require", "verify-ca", "verify-full"):
        raise ValueError(f"Require SSL in {key}")
    engine = create_engine(url.set(drivername="postgresql+psycopg"), pool_pre_ping=True,
                           connect_args={"connect_timeout": 10})

    @event.listens_for(engine, "begin")
    def configure(conn):
        if not write:
            conn.exec_driver_sql("SET TRANSACTION READ ONLY")
        conn.exec_driver_sql("SET LOCAL search_path TO collegeiq")

    return engine
