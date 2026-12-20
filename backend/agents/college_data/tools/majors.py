from langchain.tools import tool


def completions(reader, colleges, year, major):
    rows = reader.read("""
        SELECT c.name, m.name AS major, m.cip_code, cm.degrees_awarded, cm.source_url
        FROM colleges c CROSS JOIN majors m
        LEFT JOIN college_majors cm ON cm.unit_id=c.unit_id
            AND cm.cip_code=m.cip_code AND cm.year=:year
        WHERE c.unit_id IN :ids AND m.cip_code IN :codes ORDER BY c.name, m.name
    """, colleges, year, major)
    return {"period": f"{year-1}-{year}", "first_major_bachelors": rows,
            "note": "Historical counts only. Null means unavailable. Zero is a reported count."}


def build(reader):
    @tool
    def get_major_details(colleges: list[str] | None = None, major: str | None = None,
                          year: int = 2023) -> dict:
        """Historical bachelor's completions by exact major or CIP code. Year means ending year. Omit filters for all."""
        return completions(reader, colleges, year, major)
    return get_major_details
