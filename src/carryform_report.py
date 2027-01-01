"""Self-contained offline HTML and Markdown Migration Readiness Reports.

Zero external CDNs, zero external fonts, print-ready CSS, and Carryform visual tokens.
"""
from base64 import b64encode
from importlib.resources import files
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


def _fonts():
    # Keep CLI comparisons independent of the renderer and the browser offline.
    fonts = files("carryform_fonts")
    styles = []
    for name in ("inter", "geist-mono"):
        data = b64encode((fonts / f"{name}.woff2").read_bytes()).decode("ascii")
        notice = (fonts / f"{name}-LICENSE.txt").read_bytes()
        styles.append(f"@font-face{{font-family:{name};src:url(data:font/woff2;base64,{data});"
                      "font-weight:100 900;font-display:swap}"
                      f"/* SIL OFL notice (base64): {b64encode(notice).decode('ascii')} */")
    return "".join(styles)


_REPORT_CSS = """
:root{--ink:#082F24;--forest:#084732;--rule:#D6E4DC;--mist:#F2F8F4;--body:#455E55;--mono:geist-mono,Consolas,monospace}
*{box-sizing:border-box}
body{margin:0;background:white;color:var(--ink);font:400 15px/1.5 Inter,Arial,sans-serif;letter-spacing:-.015em}
.wrap{width:min(1100px,90%);margin:auto;padding:32px 0}
header,footer,.brand,.verdict,.outcomes{display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap}
header{padding-bottom:24px}
.brand{font-size:23px;font-weight:620;letter-spacing:-.05em;gap:9px}
.meta,code,.mono,.badge,dd,dt,input,.calc-out,th,.outcomes{font-family:var(--mono);font-variant-numeric:tabular-nums}
.meta,dt,th{font-size:11px;letter-spacing:.045em;text-transform:uppercase;color:var(--body)}
.verdict>div:first-child{flex:1 1 440px}
.verdict{padding:26px 30px;background:var(--mist);border-left:4px solid #146548;border-radius:0 6px 6px 0}
.verdict[data-state=hold]{background:#FEF5E7;border-left-color:#9A5B13}
.badge{display:inline-block;border-radius:4px;padding:3px 8px;font-size:11px;font-weight:600;letter-spacing:.03em}
.badge-hold{color:white;background:#9A5B13}
.badge-ready{color:white;background:#146548}
.badge-fixed{color:#146548;background:#E8F5EE}
.badge-missed{color:#9A5B13;background:#FEF5E7}
.badge-lost{color:#B42318;background:#FEECEB}
h1,h2{letter-spacing:-.045em;line-height:1.1;font-weight:570}
h1{margin:14px 0 10px;font-size:clamp(26px,3vw,38px)}
h2{margin:0 0 14px;font-size:24px}
p{margin:0;color:var(--body);overflow-wrap:anywhere}
code{color:var(--forest);font-size:.92em}
.outcomes{justify-content:start;gap:10px 32px;font-size:13px;margin:22px 0;color:var(--body)}
dl{margin:0;display:grid;grid-template-columns:repeat(4,1fr) 1.6fr 1.25fr 1.9fr;border-block:1px solid var(--rule)}
dl div{padding:20px 14px;min-width:0}
dl div+div{border-left:1px solid var(--rule)}
dd{margin:8px 0 0;line-height:1.2;font-size:26px;font-weight:540;letter-spacing:-.04em;overflow-wrap:anywhere}
dd.digest{font-size:12px;line-height:1.6;letter-spacing:0}
dd.empty{font-size:13px;color:var(--body);letter-spacing:0}
.fingerprint{display:block;font-size:11px;overflow-wrap:anywhere;letter-spacing:0}
section{margin-top:36px}
.scroll{overflow:auto}
table{border-collapse:collapse;width:100%;text-align:left;font-size:13px}
th{background:var(--mist);font-weight:550}
td,th{border-bottom:1px solid var(--rule);padding:12px 16px;overflow-wrap:anywhere}
td{vertical-align:top}
.note,footer{font-size:13px;color:var(--body)}
.note{margin:14px 0}
.calc{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;font-size:13px}
input{width:100%;display:block;border:1px solid var(--rule);border-radius:4px;padding:10px;margin-top:8px}
input:focus-visible{outline:2px solid #146548}
.calc-out{grid-column:1/-1;background:#061F18;color:white;border-radius:5px;padding:16px}
footer{margin-top:36px;padding-top:18px;border-top:1px solid var(--rule)}
@media screen{
  dl{border:1px solid var(--ink);border-radius:6px;overflow:hidden;background:#061F18;color:white}
  dl dt,dl dd.empty{color:#BCD8C9}
  dl div{--rule:#345549}
  dl div:nth-child(2) dd{color:#9DE9BE}
  dl div:nth-child(3) dd{color:#FFD2AF}
  .scroll{border:1px solid var(--rule);border-radius:5px}
  tbody tr:last-child td{border-bottom:0}
  tbody tr:hover{background:#F7FBF9}
  td+td,th+th{border-left:1px solid var(--rule)}
  td .badge{font-size:11px}
}
@media screen and (max-width:970px){
  dl{grid-template-columns:repeat(4,minmax(0,1fr))}
  dl div:nth-child(n+5){border-top:1px solid var(--rule)}
  dl div:nth-child(5){border-left:none}
  dl div:last-child{grid-column:span 2}
}
@media screen and (max-width:650px){
  .wrap{padding-top:22px}header{gap:7px}.meta{font-size:10px}
  .verdict{padding:20px 16px}.outcomes{gap:5px;margin:16px 0;font-size:12px;flex-direction:column;align-items:start}
  dl div{padding:14px 8px}dt{font-size:10px}dd{font-size:22px}
  dl div:nth-child(n+5){grid-column:span 2}dl div:last-child{grid-column:1/-1;border-left:0}
  dd.empty{font-size:12px}.calc{grid-template-columns:1fr}td,th{padding:10px 7px;font-size:12px}
  table.wide{min-width:800px}section{margin-top:26px}h2{font-size:22px}
}
@page{size:auto;margin:14mm}
@media print{
  *{print-color-adjust:exact;-webkit-print-color-adjust:exact}
  body{font-size:10pt}.wrap{width:100%;padding:0}header{padding-bottom:12pt}
  h1{font-size:21pt}h2{font-size:15pt;break-after:avoid}
  .meta,dt,th{font-size:7pt;letter-spacing:0}
  .verdict{padding:12pt}.outcomes{margin:12pt 0;font-size:9pt}
  dd{font-size:13pt}dl div{padding:8pt 4pt}dd.digest,dd.empty{font-size:7pt}
  section,footer{margin-top:16pt}
  .scroll{overflow:visible}table{table-layout:fixed}thead{display:table-header-group}
  td,th{padding:5pt;font-size:8pt}td .badge{font-size:7pt;padding:2pt}
  .verdict,dl,tr,footer,.worksheet{break-inside:avoid}
  .outcomes,.note{orphans:2;widows:2}
  .calc-out{padding:6pt;color:var(--ink);background:var(--mist)}
  .worksheet .note{margin:6pt 0}
  .wide th,.wide td{padding:4pt;font-size:7pt}
  td,th,dt{overflow-wrap:anywhere}
  .note,footer,.calc{font-size:8pt}.worksheet:not(:has(input:not(:placeholder-shown))){display:none}
  input::placeholder{color:transparent}
  input{border:0;padding:0}.fingerprint{font-size:6pt}
}
"""

_MARK_SVG = (
    '<svg width="32" height="30" viewBox="0 0 52 48" fill="none" aria-hidden="true">'
    '<path d="M43 4H22a20 20 0 1 0 0 40h21M38 12H22a12 12 0 1 0 0 24h16M33 20H22a4 4 0 1 0 0 8h11" '
    'transform="translate(7 0) skewX(-11)" stroke="#084732" stroke-width="5.3"/></svg>'
)


def _cost_script_html(cost_params):
    calls = (cost_params or {}).get("monthly_calls")
    api_rate = (cost_params or {}).get("api_cost_per_1k_usd")
    local_cost = (cost_params or {}).get("local_monthly_usd")
    c_val = "" if calls is None else str(calls)
    a_val = "" if api_rate is None else str(api_rate)
    l_val = "" if local_cost is None else str(local_cost)
    return f"""
<section class="worksheet">
  <h2>Monthly cost comparison</h2>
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
    stats = _latency_stats(result.get("observations", []))
    c = result["counts"]
    headline = "All recorded cases matched approvals. Review before use." if exact_pass else "HOLD - local errors remain"
    lines = [
        "# Carryform Local Migration Readiness Report",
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
    stats = _latency_stats(result.get("observations", []))
    c = result["counts"]
    if exact_pass:
        headline = "All recorded cases matched."
    elif c["lost"]:
        headline = "One field regressed." if c["lost"] == 1 else f"{c['lost']} fields regressed."
    else:
        headline = "Some fields still miss their approved values."
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    issues = result.get("changes", [])
    warm = result.get("observations", [])[1:]
    warm_ms = _latency_stats(warm)["p50"] if warm else None
    weight = result.get("weight_sha256") or result.get("sha256")
    metrics = [("Kept", c["kept"]), ("Fixed", c["fixed"]), ("Lost", c["lost"]), ("Missed", c["missed"]),
               ("Warm p50 · ms", warm_ms), ("Peak MiB", result.get("peak_mib") or None), ("Weight SHA-256", weight)]
    kpis = []
    for label, value in metrics:
        style = "empty" if value is None else "digest" if label == "Weight SHA-256" else "metric"
        display = "Not recorded" if value is None else escape(str(value))
        if style == "digest":
            display = f'<span class="fingerprint">{display}</span>'
        kpis.append(f'<div><dt>{label}</dt><dd class="{style}">{display}</dd></div>')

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
                "<div class='scroll'><table class='wide'><thead><tr>"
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

    if result.get("provider") == "jsonl-diff":
        context = "Saved JSONL files compared with approved answers. Each regression needs review, even when another field improves."
    else:
        context = (f"Target <code>{escape(str(result.get('target', 'local')))}</code> vs source "
                   f"<code>{escape(str(result.get('source', 'before')))}</code> &middot; "
                   f"Provider <code>{escape(str(result.get('provider', 'file-diff')))}</code>")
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
<title>Carryform Local Migration Readiness Report</title>
<style>{_fonts()}{_REPORT_CSS}</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">{_MARK_SVG}<span>Carryform Local</span></div>
    <div class="meta">Offline Readiness Report / {escape(stamp)}</div>
  </header>

  <div class="verdict" data-state="{state}">
    <div>
      <span class="badge badge-{state}">{badge_text}</span>
      <h1>{escape(headline)}</h1>
      <p>{context}</p>
    </div>
    <div class="meta">{"File comparison" if result.get("provider") == "jsonl-diff" else "Recipe " + escape(str(result.get("recipe_id", ""))[:12])}</div>
  </div>
  {unpinned_note}

  <div class="outcomes">
    <span>Field match &nbsp; {result['before']}/{result['fields']} → {result['after']}/{result['fields']}</span>
    <span>Exact cases &nbsp; {result['exact_cases']}/{result['cases']}</span>
    {f"<span>p95 &nbsp; {stats['p95']} ms</span>" if result.get("observations") else ""}
  </div>
  <dl>{"".join(kpis)}</dl>

  <section>
    <h2>Field changes</h2>
    {diff_body}
  </section>

  {_cost_script_html(cost_params)}

  <footer>
    <span>Carryform Local &middot; Offline local verification (no external requests)</span>
    <span>Development report only. Verify untouched holdout before production switch.</span>
  </footer>
</div>
</body>
</html>
"""


def _limits(result):
    from carryform_trials import bounds_text
    return [f"Trial {row['trial']} · " + bounds_text(result, row) for row in result["trials"]]


def render_optimize_markdown(result):
    best = result["preferred_trial"]
    headline = f"Development choice: trial {best}. Verify on a fresh sample." if best else "HOLD - no feasible trial"
    lines = [
        "# Carryform Local Trial Optimization Report",
        "",
        f"**Gate verdict:** {headline}",
        "",
        *_limits(result), "",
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
<title>Carryform Local Trial Optimization Report</title>
<style>{_fonts()}{_REPORT_CSS}</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">{_MARK_SVG}<span>Carryform Local</span></div>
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
    {"".join("<p>" + escape(line) + "</p>" for line in _limits(result))}
    <div class="scroll"><table class="wide"><thead><tr>
      <th>Trial</th><th>Target</th><th>Accepted</th><th>Failure risk</th><th>Regression risk</th>
      <th>Max latency</th><th>Peak RAM</th><th>Cents / accepted</th><th>Status</th>
    </tr></thead><tbody>{"".join(rows)}</tbody></table></div>
  </section>
  <footer>
    <span>Carryform Local &middot; Offline local trial comparison</span>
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
