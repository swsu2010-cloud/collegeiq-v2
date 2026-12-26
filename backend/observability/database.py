"""Trace parameterized reader queries at the point rows are consumed, exactly once."""
import re

from .tracer import current, span


def read_rows(conn, stmt, params):
    trace = current()
    if not trace:
        return conn.execute(stmt, params).mappings().all()
    sql = " ".join(str(stmt).split())
    tables = re.findall(r"\b(?:FROM|JOIN) (\w+)", sql, re.I)
    url = conn.engine.url
    postgres = conn.dialect.name == "postgresql"
    info = dict(engine=conn.dialect.name, database=url.database if postgres else "local",
                schema="collegeiq" if postgres else "main",
                role="collegeiq_reader" if postgres else None,
                provider="Supabase" if (url.host or "").endswith((".supabase.com", ".supabase.co")) else "local/other",
                sql=sql, params={k: "<vector>" if k in ("vec", "query") else v for k, v in params.items()})
    lookup = "cosine" if "<=>" in sql else "SQL"
    with span("database", f"{lookup} {' + '.join(tables)}", **info) as output:
        rows = conn.execute(stmt, params).mappings().all()
        if "database" in trace.enabled and trace.level != "SUMMARY":
            output.update(row_count=len(rows), rows=[dict(row) for row in (rows if trace.full else rows[:3])])
        return rows
