"""Turn trusted tool results into session-only card data. Never parse model prose."""
from dataclasses import dataclass
from agents.college_data.tools.queries import SCHOOLS, normalize
from agents.college_research.sources import SCHOOLS as CAMPUSES
from agents.majors import MAJORS

LABELS = {uid: name for uid, name in CAMPUSES.values()}


@dataclass(frozen=True)
class Card:
    kind: str
    items: list
    answer: str
    title: str | None = None


def card_group_title(card):
    # Older sessions and unsuccessful title requests still get a useful heading.
    if getattr(card, "title", None):
        return card.title
    if card.kind == "majors":
        return "Your majors of interest could be…"
    if card.kind == "ranking":
        return "Your top college matches" if len(card.items) > 1 else "Your top college match"
    if card.kind == "research":
        schools = {item["college"] for item in card.items}
        programs = {item.get("related_program") or item.get("discipline") for item in card.items}
        program = next(iter(programs)) if len(programs) == 1 else None
        if len(schools) == 1:
            topic = f"Studying {program}" if program else "Undergraduate programs"
            return f"{topic} at {next(iter(schools))}"
        count = {2: "two", 3: "three", 4: "four", 5: "five"}.get(len(schools), "several")
        return f"{program or 'Undergraduate'} programs across {count} colleges"
    metrics = {key for row in card.items for key in ("costs", "admissions", "completions") if key in row}
    if metrics == {"costs"}:
        return "Annual tuition and fees"
    if metrics == {"admissions"}:
        return "College acceptance rates"
    if metrics == {"completions"}:
        return "Bachelor’s degrees awarded"
    return "College facts at a glance"


def college_rows(results):
    """Join the selected metrics by pilot school, retaining periods and source URLs."""
    schools = {}
    for _, data in results:
        if not isinstance(data, dict):
            continue
        for group, field in (("details", "colleges"), ("costs", "annual_usd"),
                             ("admissions", "admissions"), ("completions", "first_major_bachelors")):
            part = data if isinstance(data.get(field), list) else data.get(group)
            if not isinstance(part, dict):
                continue
            for row in part.get(field, []):
                uid = row.get("unit_id") or SCHOOLS.get(normalize(row["name"]))
                if uid not in LABELS:
                    continue
                school = schools.setdefault(uid, {"college": LABELS[uid], "sources": {}})
                if group == "completions":
                    school.setdefault(group, {})[row["major"]] = row["degrees_awarded"]
                else:
                    school[group] = row
                school[group + "_year"] = next((part[k] for k in ("fall", "period", "academic_year")
                                               if k in part), row.get("directory_year"))
                if row.get("source_url"):
                    school["sources"][group] = row["source_url"]
    return list(schools.values())


def present(route, results, answer, *, profile=None, title=None):
    if not results:
        return None
    if route == "data":
        items = college_rows(results)
        # Keep the tuition comparison tied to the budget at the time of the turn.
        if profile and profile.get("budget") is not None:
            for item in items:
                item["budget"] = profile["budget"]
                item["residency"] = profile.get("residency")
        kind = "colleges"
    elif route == "majors":
        kind = "majors"
        items = list(dict.fromkeys(
            item["cip_code"] for _, data in results
            for item in (data if isinstance(data, list) else [data])
            if isinstance(item, dict) and item.get("cip_code") in MAJORS))
    elif route == "research":
        kind = "research"
        items = [hit for name, hits in results if name == "search_college_programs"
                 for hit in hits if hit.get("college") in LABELS.values() and hit.get("source_url")]
    elif route == "recommend":
        kind = "ranking"
        items = [row for row in results[-1][1].get("recommendations", [])
                 if row.get("college") in LABELS.values() and row.get("score") is not None]
    else:
        return None
    return Card(kind, items, answer, title) if items else None
