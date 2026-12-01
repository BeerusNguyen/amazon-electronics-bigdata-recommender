"""Collect E8 run evidence and build the T33-T35 tables and figures.

Inputs (all produced by deployment/gcp/submit.py and the T33 builder):
  results/gcp/runs/*.json             one record per Dataproc batch (sanitized)
  results/gcp/t33_manifests/*.json    one manifest per T33 sample
  gs://.../runs/<run_id>/e5/run-summary-validation.json and spark_resources.json
                                      fetched once per E5 run and cached, sanitized, in
                                      results/gcp/e5_summaries/<run_id>.json

Outputs:
  results/e8/scalability.csv          T33: E5 on each sample size, same profile and config
  results/e8/resource_benchmark.csv   T34: the 5M sample on the small and large profiles
  results/e8/cost_report.csv          T35: every batch, usage, DCU-based estimate, billed cost if exported
  results/e8/figures/*.png
  results/gcp/billed_by_run.json      copy of the billed cost per run_id (used by --no-fetch)

Run from the repository root:  python deployment/gcp/e8_report.py [--no-fetch]
"""
import argparse
import csv
import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deployment" / "gcp"))
import submit  # noqa: E402  (settings, gcloud helpers, sanitizing)

RUNS = ROOT / "results" / "gcp" / "runs"
MANIFESTS = ROOT / "results" / "gcp" / "t33_manifests"
SUMMARIES = ROOT / "results" / "gcp" / "e5_summaries"
BILLED = ROOT / "results" / "gcp" / "billed_by_run.json"
OUT = ROOT / "results" / "e8"
SAMPLE_ORDER = ("t33_2m", "t33_5m", "t33_10m", "t33_full")
# Effective price from the Billing "SKUs - this month" report, November 2026:
# Dataproc Serverless DCU (milli) hours, asia-southeast1: 1.5495 DCU-hours billed at 2,965 VND.
DEFAULT_PRICE_VND_PER_DCU_HOUR = 2965 / 1.5495

# Chart tokens: reference palette slots 1-4 (validated: light mode, adjacent pairs) and chrome.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


# --- collection ------------------------------------------------------------------------------
def load_records():
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RUNS.glob("*.json"))]


def load_manifests():
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(MANIFESTS.glob("*.json"))}


def sample_of(record):
    uri = record.get("input_uri", "") or ""
    tail = uri.rstrip("/").rsplit("/", 1)[-1]
    for marker, name in (("/processed/e4/", "e4_local_v1"), ("/processed/pilot/", "pilot_tiny_v1"),
                         ("/processed/ratings_enriched/", "ratings_enriched_v1")):
        if marker in uri:
            return name
    return tail


def fetch_e5_summary(record, gcloud, settings):
    """Cache the parts of an E5 run's summary and resources that the report needs."""
    cache = SUMMARIES / f"{record['run_id']}.json"
    if cache.is_file():
        return json.loads(cache.read_text(encoding="utf-8"))
    if gcloud is None or record.get("state") != "SUCCEEDED":
        return None
    base = submit.unsanitize_uri(record["output_uri"], settings)
    summary = json.loads(submit.run([gcloud, "storage", "cat", f"{base}/run-summary-validation.json"], capture=True))
    try:
        resources = json.loads(submit.run([gcloud, "storage", "cat", f"{base}/spark_resources.json"], capture=True))
    except Exception:
        resources = {}
    kept = {
        "run_id": record["run_id"],
        "runtime_seconds": summary.get("runtime_seconds", {}),
        "evaluation_users": summary["methods"]["popularity"].get("evaluation_users"),
        "relevant_users": summary["methods"]["popularity"].get("relevant_users"),
        "methods": {m: {k: summary["methods"][m].get(k) for k in
                        ("recall_at_k", "ndcg_at_k", "user_coverage", "full_k_coverage")}
                    for m in ("popularity", "als", "als_plus_popularity")},
        "resources": {k: resources.get(k) for k in ("executor_count", "default_parallelism", "conf", "spark_version")},
    }
    SUMMARIES.mkdir(parents=True, exist_ok=True)
    cache.write_text(submit.sanitize(json.dumps(kept, indent=2) + "\n", settings), encoding="utf-8")
    return kept


def billed_by_run(settings, gcloud):
    """Billed cost per run_id label from the BigQuery billing export (empty until data arrives)."""
    sql = ("SELECT (SELECT value FROM UNNEST(labels) WHERE key = 'run_id') AS run_id, "
           "ROUND(SUM(cost), 2) AS cost, ROUND(SUM((SELECT SUM(c.amount) FROM UNNEST(credits) c)), 2) AS credits "
           f"FROM `{settings['project']}.billing_export.gcp_billing_export_resource_v1_*` "
           "GROUP BY run_id HAVING run_id IS NOT NULL")
    try:
        token = submit.run([gcloud, "auth", "print-access-token"], capture=True).strip()
        body = json.dumps({"query": sql, "useLegacySql": False, "timeoutMs": 60000}).encode()
        request = urllib.request.Request(
            f"https://bigquery.googleapis.com/bigquery/v2/projects/{settings['project']}/queries", data=body,
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
        result = json.load(urllib.request.urlopen(request))
        return {r["f"][0]["v"]: (float(r["f"][1]["v"] or 0), float(r["f"][2]["v"] or 0)) for r in result.get("rows", [])}
    except Exception as exc:  # report the gap instead of inventing numbers
        print(f"billing export not available: {type(exc).__name__}")
        return {}


def billed_costs(settings, gcloud):
    """Billed cost per run: query the export when online and keep a copy, so the report can be
    rebuilt offline or after the billing account becomes unreachable."""
    cached = json.loads(BILLED.read_text(encoding="utf-8")).get("runs", {}) if BILLED.is_file() else {}
    fresh = billed_by_run(settings, gcloud) if gcloud else {}
    if fresh:
        cached.update({run_id: {"billed_cost_vnd": cost, "billed_credits_vnd": credits}
                       for run_id, (cost, credits) in fresh.items()})
        BILLED.write_text(json.dumps({
            "source": "BigQuery detailed usage cost export, SUM(cost) and SUM(credits) per run_id label",
            "currency": "VND, list price before credits",
            "queried_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "runs": dict(sorted(cached.items())),
        }, indent=2) + "\n", encoding="utf-8")
    return {run_id: (v["billed_cost_vnd"], v["billed_credits_vnd"]) for run_id, v in cached.items()}


# --- tables ----------------------------------------------------------------------------------
def run_row(record, summary, manifests, price, billed=None):
    sample = sample_of(record)
    manifest = manifests.get(sample, {})
    runtime = (summary or {}).get("runtime_seconds", {})
    stages = runtime.get("generation_stages", {})
    methods = (summary or {}).get("methods", {})
    conf = ((summary or {}).get("resources") or {}).get("conf") or {}
    dcu = record.get("dcu_hours")
    return {
        "run_id": record["run_id"], "exp": record.get("labels", {}).get("exp", ""), "job": record["job"],
        "sample": sample, "pairs": manifest.get("actual_unique_pairs", ""), "users": manifest.get("user_count", ""),
        "items": manifest.get("item_count", ""), "train_pairs": manifest.get("train_count", ""),
        "profile": record.get("profile"), "vcpus": record.get("vcpus"),
        "executors": ((summary or {}).get("resources") or {}).get("executor_count", ""),
        "executor_memory": conf.get("spark.executor.memory", ""),
        "state": record.get("state"),
        "etl_build_seconds": (manifest.get("build_seconds") or {}).get("this_sample_total", ""),
        "popularity_seconds": _r(runtime.get("popularity_baseline")),
        "als_train_save_seconds": _r(runtime.get("als_training_and_save")),
        "als_generation_eval_seconds": _r(runtime.get("als_generation_and_evaluation")),
        "als_candidate_generation_seconds": _r(stages.get("als_candidate_generation")),
        "metric_computation_seconds": _r(stages.get("metric_computation")),
        "in_app_total_seconds": _r(runtime.get("total")),
        "pending_seconds": record.get("pending_seconds"), "running_seconds": record.get("running_seconds"),
        "wall_seconds": record.get("wall_seconds"), "dcu_hours": dcu,
        "est_cost_vnd": round(dcu * price) if isinstance(dcu, (int, float)) else "",
        "billed_cost_vnd": billed if billed is not None else "",
        "evaluation_users": (summary or {}).get("evaluation_users", ""),
        "popularity_recall_at_10": _r((methods.get("popularity") or {}).get("recall_at_k"), 6),
        "als_plus_pop_recall_at_10": _r((methods.get("als_plus_popularity") or {}).get("recall_at_k"), 6),
        "als_plus_pop_ndcg_at_10": _r((methods.get("als_plus_popularity") or {}).get("ndcg_at_k"), 6),
        "als_user_coverage": _r((methods.get("als") or {}).get("user_coverage"), 4),
    }


def _r(value, digits=1):
    return round(value, digits) if isinstance(value, (int, float)) else ""


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(rows[0]) if rows else ["note"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows or [{"note": "no runs yet"}])
    print(f"wrote {path.relative_to(ROOT).as_posix()} ({len(rows)} rows)")


# --- figures ---------------------------------------------------------------------------------
def _style(ax, title, ylabel, subtitle=None):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    ax.set_title(title, color=INK, fontsize=12, loc="left", pad=22 if subtitle else 10)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=INK_2, fontsize=9)


def stacked_stage_chart(rows, labels, path, title, subtitle):
    import matplotlib.pyplot as plt
    stages = [("Popularity", "popularity_seconds"), ("ALS train + save", "als_train_save_seconds"),
              ("ALS Top-10 + metrics", "als_generation_eval_seconds"),
              ("T33 sample build\n(separate batch)", "etl_build_seconds")]
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=150)
    bottoms = [0.0] * len(rows)
    for color, (name, key) in zip(SERIES, stages):
        values = [float(r[key]) if r[key] != "" else 0.0 for r in rows]
        bars = ax.bar(labels, values, bottom=bottoms, color=color, width=0.56, edgecolor="white", linewidth=2, label=name)
        for bar, value, base in zip(bars, values, bottoms):
            if value >= 0.07 * max(sum(float(r[k]) if r[k] != "" else 0 for _, k in stages) for r in rows):
                ax.text(bar.get_x() + bar.get_width() / 2, base + value / 2, f"{value:.0f}", ha="center",
                        va="center", fontsize=8, color="#0b0b0b" if color == SERIES[3] else "white")
        bottoms = [b + v for b, v in zip(bottoms, values)]
    for x, total in zip(labels, bottoms):
        ax.text(x, total, f"{total:.0f} s", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xlim(-0.75, max(len(rows), 4) - 0.25)  # keep bar width sensible with few bars
    _style(ax, title, "seconds", subtitle)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0), labelcolor=INK_2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT).as_posix()}")


def scaling_curve(rows, path):
    import matplotlib.pyplot as plt
    points = [(float(r["pairs"]) / 1e6, float(r["in_app_total_seconds"])) for r in rows
              if r["pairs"] != "" and r["in_app_total_seconds"] != ""]
    if len(points) < 2:
        return
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
    x0, y0 = points[0]
    ax.plot([p[0] for p in points], [y0 * p[0] / x0 for p in points], color=AXIS, linewidth=2, linestyle="--")
    ax.text(points[-1][0], y0 * points[-1][0] / x0, " linear from smallest", color=INK_2, fontsize=8, va="center")
    ax.plot([p[0] for p in points], [p[1] for p in points], color=SERIES[0], linewidth=2, marker="o", markersize=8,
            markeredgecolor="white", markeredgewidth=2)
    for x, y in points:
        ax.annotate(f"{y:.0f} s", (x, y), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9, color=INK)
    _style(ax, "E5 run time vs data size (12 vCPU, same config)", "seconds in application",
           "Measured total (blue) against linear growth from the 2M run (dashed)")
    ax.set_xlabel("unique user-item pairs (millions)", color=INK_2, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT).as_posix()}")


def resource_chart(rows, path):
    import matplotlib.pyplot as plt
    stages = [("Popularity", "popularity_seconds"), ("ALS train + save", "als_train_save_seconds"),
              ("ALS Top-10 + metrics", "als_generation_eval_seconds"), ("Total", "in_app_total_seconds")]
    profiles = [p for p in ("small", "large") if any(r["profile"] == p for r in rows)]
    if len(profiles) < 2:
        return
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
    width = 0.36
    for offset, (profile, color) in enumerate(zip(profiles, SERIES)):
        runs = [r for r in rows if r["profile"] == profile and r["in_app_total_seconds"] != ""]
        means = [sum(float(r[k]) for r in runs) / len(runs) for _, k in stages]
        xs = [i + (offset - 0.5) * width for i in range(len(stages))]
        vcpu = runs[0]["vcpus"]
        ax.bar(xs, means, width=width - 0.04, color=color, edgecolor="white", linewidth=2,
               label=f"{profile} ({vcpu} vCPU), mean of {len(runs)} run(s)")
        for x, (_, key), mean in zip(xs, stages, means):
            values = [float(r[key]) for r in runs]
            ax.scatter([x] * len(runs), values, s=18, color="white", edgecolor=INK, linewidth=1, zorder=3)
            # label above the highest of bar and dots so it never sits on a dot
            ax.annotate(f"{mean:.0f}", (x, max(values + [mean])), textcoords="offset points", xytext=(0, 5),
                        ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(range(len(stages)), [s for s, _ in stages])
    _style(ax, "Same 5M sample on two resource profiles", "seconds",
           "Bars: mean per profile; dots: individual runs")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0), labelcolor=INK_2)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT).as_posix()}")


def cost_runtime_chart(rows, path):
    import matplotlib.pyplot as plt
    points = [r for r in rows if r["job"] == "e5" and r["est_cost_vnd"] != "" and r["running_seconds"]]
    if len(points) < 2:
        return
    # billed cost when the export has every run, otherwise the DCU estimate for all (never mixed)
    use_billed = all(r["billed_cost_vnd"] != "" for r in points)
    cost_key = "billed_cost_vnd" if use_billed else "est_cost_vnd"
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
    names = {"t33_2m": "2M", "t33_5m": "5M", "t33_10m": "10M", "t33_full": "Full 20.6M", "e4_local_v1": "E4 1M"}
    x_max = max(float(r["running_seconds"]) for r in points)
    for profile, color in (("small", SERIES[0]), ("large", SERIES[1])):
        mine = [r for r in points if r["profile"] == profile]
        if not mine:
            continue
        ax.scatter([float(r["running_seconds"]) for r in mine], [float(r[cost_key]) for r in mine], s=64,
                   color=color, edgecolor="white", linewidth=2, label=f"{profile} profile ({mine[0]['vcpus']} vCPU)",
                   zorder=3)
        for sample in dict.fromkeys(r["sample"] for r in mine):  # one label per sample, beside its rightmost run
            runs = [r for r in mine if r["sample"] == sample]
            anchor = max(runs, key=lambda r: float(r["running_seconds"]))
            x, y = float(anchor["running_seconds"]), float(anchor[cost_key])
            text = names.get(sample, sample) + (f" ({len(runs)} runs)" if len(runs) > 1 else "")
            right_edge = x > 0.8 * x_max
            ax.annotate(text, (x, y), textcoords="offset points", xytext=(-8, 4) if right_edge else (8, 4),
                        ha="right" if right_edge else "left", fontsize=8, color=INK_2)
    if use_billed:
        _style(ax, "Billed cost vs running time per E5 run", "billed cost (VND, list price before credits)",
               "Billing export rows per run_id label (compute + shuffle storage); running time excludes start-up")
    else:
        _style(ax, "Estimated cost vs running time per E5 run", "estimated cost (VND, DCU-hours x billed rate)",
               "Running time excludes machine startup; cost estimate from Dataproc-reported DCU-hours")
    ax.set_xlabel("running seconds", color=INK_2, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0), labelcolor=INK_2)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT).as_posix()}")


# --- main ------------------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-fetch", action="store_true", help="use cached summaries only (no gcloud)")
    parser.add_argument("--price-vnd-per-dcu-hour", type=float, default=DEFAULT_PRICE_VND_PER_DCU_HOUR)
    args = parser.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["font.family"] = ["Segoe UI", "Arial", "DejaVu Sans"]

    settings = submit.load_settings()
    gcloud = None if args.no_fetch else submit.find_gcloud()
    manifests = load_manifests()
    records = load_records()
    billed = billed_costs(settings, gcloud)
    rows = [run_row(r, fetch_e5_summary(r, gcloud, settings) if r["job"] == "e5" else None, manifests,
                    args.price_vnd_per_dcu_hour, billed.get(r["run_id"], (None, None))[0]) for r in records]

    order = {s: i for i, s in enumerate(SAMPLE_ORDER)}
    t33 = sorted([r for r in rows if r["job"] == "e5" and r["exp"] == "t33" and r["sample"] in order
                  and r["profile"] == "small"], key=lambda r: (order[r["sample"]], r["run_id"]))
    t34 = sorted([r for r in rows if r["job"] == "e5" and r["exp"] in ("t33", "t34") and r["sample"] == "t33_5m"],
                 key=lambda r: (r["profile"] != "small", r["run_id"]))
    cost = []
    for r in rows:
        cost_billed, credits = billed.get(r["run_id"], (None, None))
        cost.append({k: r[k] for k in ("run_id", "job", "exp", "sample", "profile", "vcpus", "state",
                                       "pending_seconds", "running_seconds", "wall_seconds", "dcu_hours", "est_cost_vnd")}
                    | {"billed_cost_vnd": cost_billed if cost_billed is not None else "",
                       "billed_credits_vnd": credits if credits is not None else "",
                       "cost_source": "billed: billing export rows with this run_id label (Dataproc compute + "
                                      "shuffle storage; Network Intelligence Center fees carry no run label)"
                       if cost_billed is not None
                       else "estimate only: Dataproc DCU-hours x billed DCU rate (no shuffle-storage or network "
                            "fees; billing export not yet updated for this run)"})

    write_csv(OUT / "scalability.csv", t33)
    write_csv(OUT / "resource_benchmark.csv", t34)
    write_csv(OUT / "cost_report.csv", cost)
    figures = OUT / "figures"
    done = [r for r in t33 if r["state"] == "SUCCEEDED"]
    if done:
        labels = [f"{float(r['pairs']) / 1e6:.1f}M" for r in done]
        stacked_stage_chart(done, labels, figures / "t33_runtime_by_stage.png",
                            "Where the time goes at each data size (12 vCPU)",
                            "In-application seconds per stage; machine startup not included")
        scaling_curve(done, figures / "t33_scaling_curve.png")
    resource_chart([r for r in t34 if r["state"] == "SUCCEEDED"], figures / "t34_resource_profiles.png")
    cost_runtime_chart([r for r in rows if r["state"] == "SUCCEEDED"], figures / "t35_cost_vs_runtime.png")


if __name__ == "__main__":
    main()
