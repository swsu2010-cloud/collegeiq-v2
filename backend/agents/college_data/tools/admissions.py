from langchain.tools import tool


def build(reader):
    @tool
    def get_admission_stats(colleges: list[str] | None = None, year: int = 2023) -> dict:
        """Fall institutional admissions, acceptance percentages and score quartiles. Omit colleges for all."""
        rows = reader.read("""
            SELECT c.name, a.* FROM colleges c JOIN college_admissions a ON a.unit_id=c.unit_id
            WHERE c.unit_id IN :ids AND a.year=:year ORDER BY c.name
        """, colleges, year)
        return {"fall": year, "admissions": rows}
    return get_admission_stats
