"""Empirical development comparisons only. No release or deployment authority."""
from collections import defaultdict
from math import ceil, exp, expm1, isfinite, lgamma, log, log1p
from statistics import mean

from carryform_tool import check


def summarize(draws):
    """Weight each workload group equally, regardless of how many variants it has."""
    groups = defaultdict(list)
    for draw in draws:
        groups[draw["group"]].append(draw)
    check(groups, "no observations")
    summary = {"groups": len(groups)}
    for event in ("failure", "regression"):
        rates = [mean(d[event] for d in rows) for rows in groups.values()]
        summary[event + "_mean"] = mean(rates)
        summary[event + "_groups"] = sum(r > 0 for r in rates)
        summary[event + "_risk"] = summary[event + "_groups"] / len(groups)
    return summary


def upper_limit(k, n, tail):
    """Invert P(X <= k) at the allocated tail. Sum backwards from the largest included mass."""
    if k == n:
        return 1.0
    if not k:
        return -expm1(log(tail) / n)
    lo, hi = k / n, 1.0
    coefficient = lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)
    for _ in range(64):
        p = (lo + hi) / 2
        if p in (lo, hi):
            break
        term = total = exp(coefficient + k * log(p) + (n - k) * log1p(-p))
        for i in range(k, 0, -1):
            term *= (i / (n - i + 1)) * ((1 - p) / p)
            if term == 0 or total >= tail:
                break
            total += term
        if total >= tail:
            lo = p
        else:
            hi = p
    return hi


def bounds_text(result, trial):
    count = trial["required_clean_groups"]
    design = "unattainable" if count is None else str(count)
    return (f'{result["risk_tier"].upper()} development comparison at {100*result["confidence"]:.8g}% '
            f'simultaneous confidence. U_F {trial["achieved_upper_bound_failure"]:.10g}, '
            f'U_R {trial["achieved_upper_bound_regression"]:.10g}. '
            f'{trial["groups"]} observed groups. Clean design {design}. No release authority.')


def screen(trials, max_failure, max_regression, max_ms, max_peak_mib, *, tier="custom", confidence=None):
    check(tier in ("custom", "screening", "certification"), "unknown risk tier")
    if tier != "custom":
        check(max_failure is max_regression is confidence is None, "override limits only under custom")
        max_failure = max_regression = .05 if tier == "screening" else .01
    check(None not in (max_failure, max_regression), "custom requires both risk limits")
    confidence = .95 if confidence is None else confidence
    check(.5 <= confidence <= .999999, "invalid simultaneous confidence")
    tail = (1 - confidence) / 4
    check(0 <= max_failure <= 1 and 0 <= max_regression <= 1,
          "failure and regression limits must be between zero and one")
    check(all(isfinite(n) and n > 0 for n in (max_ms, max_peak_mib)), "invalid device limits")
    results = []
    for index, (report, cents) in enumerate(trials, 1):
        check(report["workload_id"] == trials[0][0]["workload_id"],
              "compare the same source, inputs, groups, contract and approvals")
        check(type(cents) is int and 0 < cents <= 10**15, "supply positive allocated trial costs in cents")
        draws = report["observations"]
        risks = summarize(draws)
        ceiling = min(max_failure, max_regression)
        risks["observed_groups"] = risks["groups"]
        risks["required_clean_groups"] = (None if not ceiling else 1 if ceiling == 1
                                          else ceil(log(tail) / log1p(-ceiling)))
        worst = max(d["elapsed_ms"] for d in draws)
        accepted = sum(not d["failure"] and d["elapsed_ms"] <= max_ms for d in draws)
        reasons = []
        for key, limit in (("failure", max_failure), ("regression", max_regression)):
            upper = upper_limit(risks[key + "_groups"], risks["groups"], tail)
            risks["achieved_upper_bound_" + key] = upper
            # Preserve the original observed-rate comparison for custom development trials.
            if (risks[key + "_risk"] if tier == "custom" else upper) > limit:
                reasons.append(key)
        if worst > max_ms:
            reasons.append("latency")
        if report["peak_mib"] > max_peak_mib:
            reasons.append("memory")
        if not accepted:
            reasons.append("no_accepted_results")
        results.append({"trial": index, "recipe_id": report["recipe_id"], "target": report["target"],
                        "accepted": accepted, "trial_cents": cents, "peak_mib": report["peak_mib"],
                        "max_ms": worst, "cents_per_accepted": cents / accepted if accepted else None,
                        "excluded": reasons, **risks})
    eligible = [r for r in results if not r["excluded"]]
    best = min(eligible, key=lambda r: (r["cents_per_accepted"], r["max_ms"], r["peak_mib"]), default=None)
    return {"status": "development_only" if best else "hold",
            "risk_tier": tier, "confidence": confidence,
            "workload_id": trials[0][0]["workload_id"], "trials": results,
            "preferred_trial": best["trial"] if best else None,
            "limits": dict(failure=max_failure, regression=max_regression, ms=max_ms, peak_mib=max_peak_mib)}
