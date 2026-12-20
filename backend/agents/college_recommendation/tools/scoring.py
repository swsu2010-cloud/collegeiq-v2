"""Score comparable candidates with shared weights. Never score admissions."""
WEIGHTS = {"interest": 40, "affordability": 25, "program": 20, "location": 15}


def pricing(cost, state, profile):
    rates = {k: cost.get(k + "_tuition_plus_fees") for k in ("in_state", "out_state")}
    if profile.residency:
        basis = "in_state" if state == profile.residency else "out_state"
        amount = rates[basis]
    else:
        basis = "higher_published_rate"
        amount = max(rates.values()) if None not in rates.values() else None
    over = None if amount is None or profile.budget is None else max(0, amount - profile.budget)
    return dict(annual_tuition_and_fees_usd=rates, pricing_basis=basis,
                estimated_usd=amount, over_budget_usd=over)


def score(profile, state, price, interest, passage):
    components = {"interest": max(0, min(1, interest)), "program": max(0, min(1, passage))}
    if profile.budget is not None:
        amount = price["estimated_usd"]
        if amount is None:
            raise ValueError("Missing tuition or fees for a budget comparison.")
        components["affordability"] = 1 if amount <= profile.budget else profile.budget / amount
    if profile.preferred_states:
        components["location"] = int(state in profile.preferred_states)
    total = sum(WEIGHTS[key] for key in components)
    points = {key: value * WEIGHTS[key] * 100 / total for key, value in components.items()}
    return sum(points.values()), {k: round(v, 3) for k, v in points.items()}
