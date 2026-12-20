"""Transactional writes for the offline importer only."""
from sqlalchemy import text

KEYS = {
    "colleges": ("unit_id",),
    "majors": ("cip_code",),
    "college_admissions": ("unit_id", "year"),
    "college_costs": ("unit_id", "year"),
    "college_majors": ("unit_id", "cip_code", "year"),
}


def load(engine, batch):
    # Identifiers come from the internal mapping. All IPEDS values are bound.
    with engine.begin() as conn:
        for table, keys in KEYS.items():
            records = batch[table]
            columns = list(records[0])
            params = ", ".join(":" + c for c in columns)
            updates = ", ".join(f"{c}=excluded.{c}" for c in columns if c not in keys)
            statement = (
                f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({params}) "
                f"ON CONFLICT ({', '.join(keys)}) DO UPDATE SET {updates}"
            )
            if table == "colleges":
                statement += " WHERE colleges.directory_year <= excluded.directory_year"
            conn.execute(text(statement), records)
