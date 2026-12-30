"""Self-contained offline HTML and Markdown Migration Readiness Reports.

Zero external CDNs, zero external fonts, print-ready CSS, and Carryform visual tokens.
"""
from datetime import datetime, timezone
from html import escape
import json
from math import ceil
from statistics import median


def _latency_stats(observations):
    if not observations:
        return {"p50": 0, "p95": 0, "max": 0, "total": 0}
    times = sorted(int(row["elapsed_ms"]) for row in observations)
    p50 = round(median(times))
    p95 = times[max(0, ceil(0.95 * len(times)) - 1)]
    return {"p50": p50, "p95": p95, "max": times[-1], "total": sum(times)}


def _pct(num, den):
    if not den:
        return "0.0%"
    return f"{100.0 * num / den:.1f}%"


def _safe_excerpt(text, limit=180):
    clean = " ".join(str(text).split())
    return clean if len(clean) <= limit else clean[: limit - 3] + "..."


def _cost_projection(cost_params):
    if not cost_params:
        return None
    monthly_calls = cost_params.get("monthly_calls")
    api_per_1k = cost_params.get("api_cost_per_1k_usd")
    local_monthly = cost_params.get("local_monthly_usd")
    if monthly_calls is None or api_per_1k is None or local_monthly is None:
        return None
    api_monthly = (monthly_calls / 1000.0) * api_per_1k
    delta = api_monthly - local_monthly
    return {
        "monthly_calls": monthly_calls,
        "api_cost_per_1k_usd": api_per_1k,
        "local_monthly_usd": local_monthly,
        "api_monthly_usd": round(api_monthly, 2),
        "monthly_delta_usd": round(delta, 2),
        "annual_delta_usd": round(delta * 12.0, 2),
    }


_REPORT_CSS = """
:root{
  --paper:#FFFFFF;--ink:#082F24;--forest:#084732;--evergreen:#146548;
  --body:#455E55;--mist:#F2F8F4;--rule:#D6E4DC;
  --crimson:#9E2A2B;--crimson-bg:#FBF4F4;--amber:#9A5B13;--amber-bg:#FDF9F1;
  --sans:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
  --mono:"Geist Mono","SFMono-Regular",Consolas,"Liberation Mono",monospace;
}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font:400 15px/1.6 var(--sans);
  letter-spacing:-.014em;font-variant-numeric:tabular-nums}
.wrap{max-width:1040px;margin:0 auto;padding:40px 28px 68px}
header{display:flex;align-items:center;justify-content:space-between;gap:16px;
  padding-bottom:18px;border-bottom:1px solid var(--rule);flex-wrap:wrap}
.brand{display:flex;align-items:center;gap:10px;font-weight:620;font-size:21px;letter-spacing:-.045em;color:var(--ink)}
.meta{font:450 11.5px/1.5 var(--mono);color:var(--body);text-transform:uppercase;letter-spacing:.06em}
.verdict{margin:24px 0 0;padding:24px 0;border-bottom:1px solid var(--rule);
  display:flex;justify-content:space-between;align-items:flex-end;gap:20px;flex-wrap:wrap}
.verdict[data-state="ready"]{border-top:2px solid var(--forest)}
.verdict[data-state="hold"]{border-top:2px solid var(--crimson)}
.verdict h1{margin:10px 0 6px;font-size:clamp(26px,3.2vw,36px);font-weight:540;letter-spacing:-.05em;line-height:1.12}
.verdict p{margin:0;color:var(--body);font-size:14px}
.badge{display:inline-flex;align-items:center;padding:3px 9px;border-radius:3px;
  font:600 10.5px/1.25 var(--mono);text-transform:uppercase;letter-spacing:.07em}
.badge-ready{background:var(--forest);color:#fff}
.badge-hold{background:var(--crimson);color:#fff}
.badge-lost{background:var(--crimson-bg);color:var(--crimson);border:1px solid #E8C5C5}
.badge-missed{background:var(--amber-bg);color:var(--amber);border:1px solid #EDD7B4}
.badge-fixed{background:var(--mist);color:var(--forest);border:1px solid #B7D9C6}
.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));border-bottom:1px solid var(--rule)}
.card{padding:20px 20px 20px 0}
.card+.card{padding-left:20px;border-left:1px solid var(--rule)}
.card .label{font:500 10.5px/1.3 var(--mono);text-transform:uppercase;letter-spacing:.06em;color:var(--body)}
.card .val{margin-top:8px;font-size:24px;font-weight:550;letter-spacing:-.045em;color:var(--ink)}
.card .sub{margin-top:4px;font:450 11.5px/1.4 var(--mono);color:var(--body)}
section{margin-top:34px}
h2{font-size:17px;font-weight:580;letter-spacing:-.03em;margin:0 0 12px;padding-bottom:8px;border-bottom:1px solid var(--rule)}
.scroll{overflow-x:auto;border-bottom:1px solid var(--rule)}
table{width:100%;border-collapse:collapse;font-size:13px;text-align:left}
th{color:var(--body);font:550 10.5px/1.3 var(--mono);text-transform:uppercase;
  letter-spacing:.06em;padding:10px 14px 10px 0;border-bottom:1px solid var(--rule);white-space:nowrap}
td{padding:11px 14px 11px 0;border-top:1px solid var(--rule);vertical-align:top}
td.mono,code{font-family:var(--mono);font-size:12px}
.counts{display:flex;gap:24px;flex-wrap:wrap;padding:14px 0;border-bottom:1px solid var(--rule)}
.pill{font:500 12px var(--mono);color:var(--ink)}
.calc{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px;padding:20px;
  border:1px solid var(--rule);border-radius:4px;background:var(--mist)}
.calc label{display:block;font-size:12px;font-weight:550;color:var(--ink)}
.calc input{margin-top:6px;width:100%;padding:8px 10px;border:1px solid #B5CBBF;border-radius:3px;
  font:500 13px var(--mono);background:#fff;color:var(--ink)}
.calc input:focus-visible{outline:2px solid var(--evergreen);outline-offset:2px}
.calc-out{grid-column:1/-1;display:flex;gap:20px;flex-wrap:wrap;padding-top:12px;border-top:1px solid var(--rule);
  font:500 12.5px var(--mono)}
.note{margin-top:12px;font-size:12.5px;color:var(--body)}
footer{margin-top:44px;padding-top:16px;border-top:1px solid var(--rule);font:450 11px/1.6 var(--mono);color:var(--body);
  display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap}
@media(max-width:820px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}.card:nth-child(3){padding-left:0;border-left:0;border-top:1px solid var(--rule)}.card:nth-child(4){border-top:1px solid var(--rule)}.calc{grid-template-columns:1fr}}
@media(max-width:500px){.grid{grid-template-columns:1fr}.card+.card{padding-left:0;border-left:0;border-top:1px solid var(--rule)}.wrap{padding:20px 14px 40px}}
@media print{
  body{font-size:12px}.wrap{max-width:none;padding:0}
  .verdict,.card,.scroll,.calc{break-inside:avoid}
  .calc input{border:none;padding:2px 0;background:transparent}
}
"""

_MARK_SVG = (
    '<svg width="26" height="26" viewBox="0 0 48 48" fill="none" aria-hidden="true">'
    '<path d="M40 8H20a16 16 0 1 0 0 32h20M35 15H20a9 9 0 1 0 0 18h15M30 22H20a2 2 0 1 0 0 4h10" '
    'stroke="#084732" stroke-width="3.6" stroke-linecap="round"/></svg>'
)


def _cost_script_html(cost_params):
    calls = (cost_params or {}).get("monthly_calls")
    api_rate = (cost_params or {}).get("api_cost_per_1k_usd")
    local_cost = (cost_params or {}).get("local_monthly_usd")
    c_val = "" if calls is None else str(calls)
    a_val = "" if api_rate is None else str(api_rate)
    l_val = "" if local_cost is None else str(local_cost)
    return f"""
<section>
  <h2>Transparent API vs. Local Cost Worksheet</h2>
  <p class="note">Supply your own monthly call volume, hosted API unit rate, and full local hardware/operations cost. No savings are assumed or pre-filled.</p>
  <div class="calc" id="cost-calc">
    <label>Monthly decisions (calls)<input type="number" id="c-calls" min="0" step="1000" placeholder="e.g. 100000" value="{escape(c_val)}"></label>
    <label>Hosted API cost per 1,000 calls (USD)<input type="number" id="c-api" min="0" step="0.01" placeholder="e.g. 15.00" value="{escape(a_val)}"></label>
    <label>Allocated local hardware &amp; ops / month (USD)<input type="number" id="c-local" min="0" step="1" placeholder="e.g. 250" value="{escape(l_val)}"></label>
    <div class="calc-out" id="c-out">Enter all three parameters above to calculate monthly and annual cost delta.</div>
  </div>
</section>
<script>
(function(){{
  var els=['c-calls','c-api','c-local'].map(function(id){{return document.getElementById(id)}});
  var out=document.getElementById('c-out');
  function update(){{
    var n=parseFloat(els[0].value), a=parseFloat(els[1].value), l=parseFloat(els[2].value);
    if(!(n>0 && a>=0 && l>=0 && isFinite(n) && isFinite(a) && isFinite(l))){{
      out.textContent='Enter all three parameters above to calculate monthly and annual cost delta.';
      return;
    }}
    var apiMo=(n/1000)*a, delta=apiMo-l, ann=delta*12;
    out.textContent='Hosted: $'+apiMo.toFixed(2)+'/mo  |  Local: $'+l.toFixed(2)+'/mo  |  Delta: '+(delta>=0?'+':'-')+'$'+Math.abs(delta).toFixed(2)+'/mo ('+(ann>=0?'+':'-')+'$'+Math.abs(ann).toFixed(2)+'/yr)';
  }}
  els.forEach(function(el){{el.addEventListener('input',update)}});
  update();
}})();
</script>
"""


def render_replay_markdown(result, *, details=None, cost_params=None):
    exact_pass = result["exact_cases"] == result["cases"]
    headline = "All recorded cases matched approvals. Review before use." if exact_pass else "HOLD - local errors remain"
    stats = _latency_stats(result.get("observations", []))
    c = result["counts"]
    lines = [
        "# Carryform Diff Migration Readiness Report",
        "",
        f"**Gate verdict:** {headline}",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Source model | `{result.get('source', 'before')}` ({result['before']}/{result['fields']} fields, {_pct(result['before'], result['fields'])}) |",
        f"| Local target | `{result.get('target', 'after')}` ({result['after']}/{result['fields']} fields, {_pct(result['after'], result['fields'])}) |",
        f"| Exact cases | {result['exact_cases']}/{result['cases']} ({_pct(result['exact_cases'], result['cases'])}) |",
        f"| Field breakdown | {c['kept']} kept, {c['lost']} lost, {c['fixed']} fixed, {c['missed']} missed |",
        f"| Latency (p50 / p95 / max) | {stats['p50']} ms / {stats['p95']} ms / {stats['max']} ms |",
        f"| Peak process RAM | {result.get('peak_mib', 0)} MiB |",
        f"| Device / KV cache | `{result.get('device', 'cpu')}` / `{result.get('kv_type', 'f16')}` ({result.get('context', '')} ctx) |",
        f"| Recipe ID | `{result.get('recipe_id', '')[:16]}` |",
        "",
    ]
    issues = [row for row in result.get("changes", []) if row["change"] in ("lost", "missed")]
    lines.append("## Disagreements (LOST and MISSED)")
    lines.append("")
    if not issues:
        lines.append("No lost or missed fields recorded on this sample. Validate on an untouched holdout before switching traffic.")
    else:
        if details:
            lines.append("| Case | Field | Status | Input excerpt | Approved | Hosted API | Local model |")
            lines.append("| --- | --- | --- | --- | --- | --- | --- |")
            for row in issues:
                d = details.get(row["id"], {})
                f = row["field"]
                lines.append(
                    f"| `{row['id']}` | `{f}` | **{row['change'].upper()}** | "
                    f"{_safe_excerpt(d.get('text', ''), 80).replace('|', '/')} | "
                    f"`{json.dumps(d.get('approved', {}).get(f))}` | "
                    f"`{json.dumps(d.get('before', {}).get(f))}` | "
                    f"`{json.dumps(d.get('after', {}).get(f))}` |"
                )
        else:
            lines.append("| Case | Field | Status |")
            lines.append("| --- | --- | --- |")
            for row in issues:
                lines.append(f"| `{row['id']}` | `{row['field']}` | **{row['change'].upper()}** |")
            lines.append("")
            lines.append("Raw inputs and answers were omitted by default to protect private data. Pass `--include-values` if authorized to embed side-by-side excerpts.")
    proj = _cost_projection(cost_params)
    if proj:
        lines.extend([
            "",
            "## Cost Estimate (User-Supplied Inputs)",
            "",
            f"- Monthly calls: {proj['monthly_calls']:,}",
            f"- Hosted API rate: ${proj['api_cost_per_1k_usd']:.2f} / 1,000 calls (${proj['api_monthly_usd']:,.2f}/mo)",
            f"- Local hardware and operations: ${proj['local_monthly_usd']:,.2f}/mo",
            f"- Monthly delta: ${proj['monthly_delta_usd']:,.2f}/mo (${proj['annual_delta_usd']:,.2f}/yr)",
        ])
    lines.extend(["", "Development report only. Verify authority, retention, and an untouched holdout before release."])
    return "\n".join(lines) + "\n"


def render_replay_html(result, *, details=None, cost_params=None):
    exact_pass = result["exact_cases"] == result["cases"]
    state = "ready" if exact_pass else "hold"
    badge_text = "READY FOR REVIEW" if exact_pass else "HOLD"
    headline = "All recorded cases matched approvals. Review before use." if exact_pass else "HOLD - local errors remain"
    stats = _latency_stats(result.get("observations", []))
    c = result["counts"]
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    issues = [row for row in result.get("changes", []) if row["change"] in ("lost", "missed")]

    if not issues:
        diff_body = '<p class="note">Zero lost or missed fields recorded on this sample. Validate on an untouched holdout before moving traffic.</p>'
    else:
        if details:
            rows_html = []
            for row in issues:
                d = details.get(row["id"], {})
                f = row["field"]
                kind = row["change"]
                rows_html.append(
                    f"<tr><td class='mono'>{escape(row['id'])}</td>"
                    f"<td class='mono'>{escape(f)}</td>"
                    f"<td><span class='badge badge-{kind}'>{kind.upper()}</span></td>"
                    f"<td>{escape(_safe_excerpt(d.get('text', ''), 120))}</td>"
                    f"<td class='mono'>{escape(json.dumps(d.get('approved', {}).get(f)))}</td>"
                    f"<td class='mono'>{escape(json.dumps(d.get('before', {}).get(f)))}</td>"
                    f"<td class='mono'>{escape(json.dumps(d.get('after', {}).get(f)))}</td></tr>"
                )
            diff_body = (
                "<div class='scroll'><table><thead><tr>"
                "<th>Case</th><th>Field</th><th>Status</th><th>Input excerpt</th>"
                "<th>Approved</th><th>Hosted API</th><th>Local model</th>"
                "</tr></thead><tbody>" + "".join(rows_html) + "</tbody></table></div>"
            )
        else:
            rows_html = [
                f"<tr><td class='mono'>{escape(row['id'])}</td>"
                f"<td class='mono'>{escape(row['field'])}</td>"
                f"<td><span class='badge badge-{row['change']}'>{row['change'].upper()}</span></td></tr>"
                for row in issues
            ]
            diff_body = (
                "<div class='scroll'><table><thead><tr><th>Case</th><th>Field</th><th>Status</th></tr></thead>"
                "<tbody>" + "".join(rows_html) + "</tbody></table></div>"
                "<p class='note'>Raw input excerpts and field values are redacted by default. Re-run with <code>--include-values</code> if authorized to inspect side-by-side values.</p>"
            )

    unpinned_note = ""
    if result.get("unpinned_weights"):
        unpinned_note = (
            "<p class='note'><strong>Warning:</strong> Generated via loopback openai-compat server. "
            "Weights were not SHA-256 pinned like a local GGUF file.</p>"
        )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Carryform Migration Readiness Report</title>
<style>{_REPORT_CSS}</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">{_MARK_SVG}<span>Carryform Diff</span></div>
    <div class="meta">Offline Readiness Report / {escape(stamp)}</div>
  </header>

  <div class="verdict" data-state="{state}">
    <div>
      <span class="badge badge-{state}">{badge_text}</span>
      <h1>{escape(headline)}</h1>
      <p>Target <code>{escape(str(result.get('target', 'local')))}</code> vs source <code>{escape(str(result.get('source', 'before')))}</code> &middot; Provider <code>{escape(str(result.get('provider', 'file-diff')))}</code></p>
    </div>
    <div class="meta">Recipe {escape(str(result.get('recipe_id', 'file-only'))[:12])}</div>
  </div>
  {unpinned_note}

  <div class="grid">
    <div class="card">
      <div class="label">Field Accuracy (Before -> After)</div>
      <div class="val">{_pct(result['before'], result['fields'])} -> {_pct(result['after'], result['fields'])}</div>
      <div class="sub">{result['before']}/{result['fields']} -> {result['after']}/{result['fields']} fields</div>
    </div>
    <div class="card">
      <div class="label">Exact-Case Match</div>
      <div class="val">{result['exact_cases']} / {result['cases']}</div>
      <div class="sub">{_pct(result['exact_cases'], result['cases'])} full-case parity</div>
    </div>
    <div class="card">
      <div class="label">Latency (p50 / p95 / max)</div>
      <div class="val">{stats['p50']} ms</div>
      <div class="sub">p95 {stats['p95']} ms &middot; max {stats['max']} ms</div>
    </div>
    <div class="card">
      <div class="label">Peak Process RAM</div>
      <div class="val">{result.get('peak_mib', 0)} MiB</div>
      <div class="sub">{escape(str(result.get('device', 'cpu')))} &middot; kv {escape(str(result.get('kv_type', 'f16')))}</div>
    </div>
  </div>

  <div class="counts">
    <span class="pill">KEPT: {c['kept']}</span>
    <span class="pill">LOST: {c['lost']}</span>
    <span class="pill">FIXED: {c['fixed']}</span>
    <span class="pill">MISSED: {c['missed']}</span>
  </div>

  <section>
    <h2>Lost and Missed Decisions</h2>
    {diff_body}
  </section>

  {_cost_script_html(cost_params)}

  <footer>
    <span>Carryform Diff &middot; Offline local verification (no external requests)</span>
    <span>Development report only. Verify untouched holdout before production switch.</span>
  </footer>
</div>
</body>
</html>
"""


def render_optimize_markdown(result):
    best = result["preferred_trial"]
    headline = f"Development choice: trial {best}. Verify on a fresh sample." if best else "HOLD - no feasible trial"
    lines = [
        "# Carryform Diff Trial Optimization Report",
        "",
        f"**Gate verdict:** {headline}",
        "",
        "| Trial | Target | Accepted | Failure risk | Regression risk | Max ms | Peak MiB | Unit cost (cents) | Status |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for t in result["trials"]:
        unit = f"{t['cents_per_accepted']:.2f}" if t["cents_per_accepted"] is not None else "n/a"
        status = ", ".join(t["excluded"]) or "within observed limits"
        lines.append(
            f"| {t['trial']} | `{t['target']}` | {t['accepted']} | {100*t['failure_risk']:.1f}% | "
            f"{100*t['regression_risk']:.1f}% | {t['max_ms']} | {t['peak_mib']} | {unit} | {status} |"
        )
    return "\n".join(lines) + "\n"


def render_optimize_html(result):
    best = result["preferred_trial"]
    state = "ready" if best else "hold"
    headline = f"Development choice: trial {best}. Verify on a fresh sample." if best else "HOLD - no feasible trial"
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    rows = []
    for t in result["trials"]:
        unit = f"{t['cents_per_accepted']:.2f}" if t["cents_per_accepted"] is not None else "n/a"
        excluded = ", ".join(t["excluded"]) or "within observed limits"
        badge = "ready" if not t["excluded"] else "hold"
        rows.append(
            f"<tr><td class='mono'>{t['trial']}</td><td class='mono'>{escape(t['target'])}</td>"
            f"<td class='mono'>{t['accepted']}</td>"
            f"<td class='mono'>{100*t['failure_risk']:.1f}%</td>"
            f"<td class='mono'>{100*t['regression_risk']:.1f}%</td>"
            f"<td class='mono'>{t['max_ms']} ms</td>"
            f"<td class='mono'>{t['peak_mib']} MiB</td>"
            f"<td class='mono'>{unit}</td>"
            f"<td><span class='badge badge-{badge}'>{escape(excluded)}</span></td></tr>"
        )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Carryform Trial Optimization Report</title>
<style>{_REPORT_CSS}</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">{_MARK_SVG}<span>Carryform Diff</span></div>
    <div class="meta">Trial Screening Report / {escape(stamp)}</div>
  </header>
  <div class="verdict" data-state="{state}">
    <div>
      <span class="badge badge-{state}">{"CANDIDATE FOUND" if best else "HOLD"}</span>
      <h1>{escape(headline)}</h1>
      <p>Workload <code>{escape(result['workload_id'][:16])}</code> &middot; {len(result['trials'])} matched trials compared</p>
    </div>
  </div>
  <section>
    <h2>Matched Trial Comparison</h2>
    <div class="scroll"><table><thead><tr>
      <th>Trial</th><th>Target</th><th>Accepted</th><th>Failure risk</th><th>Regression risk</th>
      <th>Max latency</th><th>Peak RAM</th><th>Cents / accepted</th><th>Status</th>
    </tr></thead><tbody>{"".join(rows)}</tbody></table></div>
  </section>
  <footer>
    <span>Carryform Diff &middot; Offline local trial comparison</span>
    <span>Development selection only. Validate on fresh groups before production use.</span>
  </footer>
</div>
</body>
</html>
"""


def write_reports(action, result, *, html_path=None, md_path=None, details=None, cost_params=None):
    if html_path:
        html_path.parent.mkdir(parents=True, exist_ok=True)
        body = render_optimize_html(result) if action == "optimize" else render_replay_html(
            result, details=details, cost_params=cost_params
        )
        html_path.write_text(body, encoding="utf-8")
    if md_path:
        md_path.parent.mkdir(parents=True, exist_ok=True)
        body = render_optimize_markdown(result) if action == "optimize" else render_replay_markdown(
            result, details=details, cost_params=cost_params
        )
        md_path.write_text(body, encoding="utf-8")


def write_diff_reports(result, *, html_path=None, md_path=None):
    enriched = {
        **result,
        "exact_cases": result["cases"] - len({row["id"] for row in result["changes"] if row["change"] in ("lost", "missed")}),
        "source": "before",
        "target": "after",
        "provider": "jsonl-diff",
        "recipe_id": "file-compare",
        "peak_mib": 0,
        "device": "file",
        "kv_type": "n/a",
        "observations": [],
    }
    write_reports("replay", enriched, html_path=html_path, md_path=md_path)
