from langchain.tools import tool


def build(reader):
    @tool
    def get_college_details(colleges: list[str] | None = None, state: str | None = None) -> dict:
        """Look up locations, ownership, locale and websites. Omit colleges for all. State is a US abbreviation."""
        rows = reader.read("""
            SELECT name, city, state, control, locale, website, directory_year, source_url
            FROM colleges WHERE unit_id IN :ids AND directory_year=:year ORDER BY name
        """, colleges, 2023)
        for r in rows:
            r["ownership"] = {1: "Public", 2: "Private nonprofit", 3: "Private for-profit"}.get(r.pop("control"))
            r["setting"] = {11: "Large city", 12: "Midsize city", 13: "Small city",
                            21: "Large suburb", 22: "Midsize suburb", 23: "Small suburb"}.get(r["locale"])
        return {"colleges": [r for r in rows if state is None or r["state"] == state.upper()]}
    return get_college_details
