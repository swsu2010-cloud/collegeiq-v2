from typing import Literal

from langchain.tools import tool

Residency = Literal["in_state", "out_state", "both"]


def costs(reader, colleges, year, residency):
    rows = reader.read("""
        SELECT c.name, t.* FROM colleges c JOIN college_costs t ON t.unit_id=c.unit_id
        WHERE c.unit_id IN :ids AND t.year=:year ORDER BY c.name
    """, colleges, year)
    for row in rows:
        for category in ("in_state", "out_state"):
            tuition = category + "_tuition"
            fees = category + "_fees"
            if residency not in ("both", category):
                del row[tuition], row[fees]
                continue
            if row[tuition] is not None and row[fees] is not None:
                row[tuition + "_plus_fees"] = row[tuition] + row[fees]
    return {"academic_year": f"{year}-{year + 1}", "annual_usd": rows}


def build(reader):
    @tool
    def get_tuition_costs(colleges: list[str] | None = None, residency: Residency = "both",
                          year: int = 2023) -> dict:
        """Annual tuition, fees and housing/food. Year means starting year. Omit colleges for all."""
        return costs(reader, colleges, year, residency)
    return get_tuition_costs
