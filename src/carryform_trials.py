"""Empirical development comparisons only. No release or deployment authority."""
from collections import defaultdict
from math import isfinite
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


def screen(trials, max_failure, max_regression, max_ms, max_peak_mib):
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
        worst = max(d["elapsed_ms"] for d in draws)
        accepted = sum(not d["failure"] and d["elapsed_ms"] <= max_ms for d in draws)
        reasons = []
        for key, limit in (("failure", max_failure), ("regression", max_regression)):
            if risks[key + "_risk"] > limit:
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
            "workload_id": trials[0][0]["workload_id"], "trials": results,
            "preferred_trial": best["trial"] if best else None,
            "limits": dict(failure=max_failure, regression=max_regression, ms=max_ms, peak_mib=max_peak_mib)}
