from agents.college_data.tools import build_tools
from agents.college_research.sources import SCHOOLS
from agents.college_research.tools.search import search as research
from agents.major_discovery.tools.search import search as discover
from observability.callbacks import callbacks
from observability.tracer import event
from .scoring import WEIGHTS, pricing, score


def recommend(engine, profile, *, client=None):
    return rank(profile, *retrieve(engine, profile, client=client))


def retrieve(engine, profile, *, client=None):
    majors = discover(engine, profile.interests, client=client, limit=3)
    compare = next(t for t in build_tools(engine) if t.name == "compare_colleges")
    data = compare.invoke({"criteria": ["details", "costs", "admissions"]}, config=callbacks())
    evidence = {major["cip_code"]: research(
        profile.academic_preferences or profile.interests, engine,
        major=major["cip_code"], client=client) for major in majors}
    return majors, data, evidence


def rank(profile, majors, data, evidence):
    """Reuse evidence when only budget or location changes."""
    costs = {r["unit_id"]: r for r in data["costs"]["annual_usd"]}
    admissions = {r["unit_id"]: r for r in data["admissions"]["admissions"]}
    states = {r["name"]: r["state"] for r in data["details"]["colleges"]}
    campuses = {label: uid for uid, label in SCHOOLS.values()}
    candidates = []
    skipped = []
    for major in majors:
        hits = evidence[major["cip_code"]]
        # Research returns the strongest passages first within each school.
        best = {}
        for hit in hits:
            best.setdefault(hit["college"], hit)
        for college, uid in campuses.items():
            hit = best.get(college)
            cost = costs.get(uid, {})
            state = states.get(cost.get("name"))
            price = pricing(cost, state, profile)
            if not hit or not state or (profile.budget is not None and price["estimated_usd"] is None):
                skipped.append([college, major["name"]])
                continue
            admission = admissions.get(uid, {})
            value, points = score(profile, state, price, major["similarity"], hit["similarity"])
            event("scoring.candidate", college, major=major["name"], weights=WEIGHTS,
                  interest_similarity=major["similarity"], passage_similarity=hit["similarity"],
                  points=points, score=round(value, 3))
            candidates.append(dict(
                college=college, state=state, discipline=major["name"],
                related_program=hit["related_program"], score=value, points=points,
                major_description=major["description"], **price,
                acceptance_rate_pct=admission.get("acceptance_rate_pct"),
                evidence=hit["content"], section=hit["section"],
                sources=dict(program=hit["source_url"], costs=cost.get("source_url"),
                             admissions=admission.get("source_url"))))
    ranked = {}
    for row in sorted(candidates, key=lambda r: (-r["score"], r["college"], r["discipline"])):
        row["score"] = round(row["score"], 3)
        ranked.setdefault(row["college"], row)
    top = list(ranked.values())[:3]
    event("scoring.ranking", "shortlist", skipped=skipped, results=[
        {k: row[k] for k in ("college", "discipline", "score")} for row in top])
    return dict(recommendations=top, skipped_missing_data=skipped,
                majors_considered=[m["name"] for m in majors],
                ipeds_cost_year=data["costs"]["academic_year"],
                ipeds_admissions_fall=data["admissions"]["fall"])
