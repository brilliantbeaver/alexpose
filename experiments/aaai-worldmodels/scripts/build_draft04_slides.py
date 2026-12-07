"""Build the workshop tutorial from portable evidence using NumPy and the Python standard library.

Run this after generating the draft04 evidence. Chrome produces a searchable
vector PDF from the same HTML that serves as the interactive teaching deck.
"""

from __future__ import annotations

import argparse
import csv
import html
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import tempfile

PROJECT = Path(__file__).resolve().parents[1]
SLIDES = PROJECT / "slides"
D3 = PROJECT / "docs/draft03"
D4 = PROJECT / "docs/draft04"
FORECAST = PROJECT / "artifacts/draft04_forecast"
COVERAGE = PROJECT / "artifacts/draft04_coverage"
TEAL = "#00766d"
RUST = "#a53e20"
NAVY = "#15364c"
MUTED = "#485d69"
GRID = "#c8d3d0"


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def data(path):
    return json.loads(path.read_text())


def escape(value):
    return html.escape(str(value))


def table(headers, body):
    head = "".join(f'<th scope="col">{escape(v)}</th>' for v in headers)
    tr = []
    for row in body:
        cells = "".join(f"<td>{escape(v)}</td>" for v in row[1:])
        tr.append(f'<tr><th scope="row">{escape(row[0])}</th>{cells}</tr>')
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(tr)}</tbody></table>"


def text(x, y, value, size=22, color=NAVY, extra=""):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" {extra}>'
            f'{escape(value)}</text>')


def line(x1, y1, x2, y2, color=GRID, width=2, extra=""):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}" {extra}/>'


def svg(label, width, height, elements):
    return f'<svg role="img" aria-label="{escape(label)}" viewBox="0 0 {width} {height}"><title>{escape(label)}</title>{"".join(elements)}</svg>'


def steps(stages):
    # The arrows connect the output of one procedure to the input of the next.
    out = []
    for i, (title, explanation) in enumerate(stages):
        if i:
            out.append('<span aria-hidden="true" class="arrow">→</span>')
        out.append(f'<div class="stage"><b>{escape(title)}</b><p>{escape(explanation)}</p></div>')
    return '<div class="flow">' + ''.join(out) + '</div>'


def timeline():
    marks = []
    for i in range(24):
        x = 45 + i * 42
        color = TEAL if i < 16 else RUST
        marks.append(line(x, 95, x, 147, color, 6))
    marks.extend([text(44, 60, "Sixteen observed positions", 27, TEAL),
                  text(706, 60, "Eight forecast times", 27, RUST),
                  text(44, 193, "−1.5 s"), text(673, 193, "0 s", 22, NAVY, 'text-anchor="end"'),
                  text(1016, 193, "+0.8 s", 22, NAVY, 'text-anchor="end"')])
    return svg("Schematic of sixteen observations ending at zero followed by eight forecast times.", 1060, 224, marks)


def example_plot():
    observations = rows(D3 / "figures/forecast_example_data.csv")
    x = lambda t: 110 + (t - .1) * 1170
    y = lambda v: 226 - (v + .6) * 102
    out = []
    for v in [-.5, 0, .5, 1.0]:
        out += [text(67, y(v) + 6, f"{v:.1f}", 18, MUTED, 'text-anchor="end"'),
                line(80, y(v), 960, y(v), GRID, 1)]
    for col, color, dash in [('observed_x', NAVY, ''), ('posture_x', TEAL, ''), ('persistence_x', RUST, 'stroke-dasharray="8 5"')]:
        pts = " ".join(f"{x(float(r['time_s'])):.2f},{y(float(r[col])):.2f}" for r in observations)
        out.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="4" {dash}/>')
        for r in observations:
            if col == 'observed_x':
                out.append(f'<circle cx="{x(float(r["time_s"]))}" cy="{y(float(r[col]))}" r="5" fill="{color}"/>')
    for i in range(1, 9):
        out.append(text(x(i / 10), 252, f"{i / 10:.1f}", 18, MUTED, 'text-anchor="middle"'))
    out.extend([text(80, 35, "Left ankle horizontal position in torso units", 20),
                text(955, 281, "Seconds after the last input", 19, NAVY, 'text-anchor="end"')])
    return svg("The observed ankle swings farther right than either forecast near 0.6 seconds.", 1030, 294, out)


def pair_plot():
    evidence = rows(D3 / "figures/ranking_comparison_data.csv")
    comparisons = [r for r in evidence if r["quantity"] != "Forecast minus movement AUROC"]
    out = []
    x = lambda v: 370 + 635 * v
    for v in (0, .25, .5, .75, 1):
        out += [text(x(v), 236, f"{v:.2f}", 17, MUTED, 'text-anchor="middle"'),
                line(x(v), 14, x(v), 209, GRID, 1)]
    for i, r in enumerate(comparisons):
        yi = 36 + i * 48
        forecast = r["quantity"].startswith("Forecast")
        color = TEAL if forecast else RUST
        label = "Forecast score" if forecast else "Low future motion"
        lo, mid, hi = [float(r[k]) for k in ("lower95", "estimate", "upper95")]
        out += [text(6, yi+6, r["dataset"], 20, NAVY), text(111, yi+6, label, 19, color),
                line(x(lo), yi, x(hi), yi, color, 3),
                line(x(lo), yi-6, x(lo), yi+6, color), line(x(hi), yi-6, x(hi), yi+6, color),
                f'<circle cx="{x(mid)}" cy="{yi}" r="7" fill="{color}"/>',
                text(1030, yi+6, f"{mid:.3f}", 19, NAVY)]
    return svg("AUROC and 95 percent intervals for the low-motion and locked forecast scores in each cohort.", 1090, 250, out)


def link(label, target):
    if not target.startswith("https://") and not (SLIDES / target).is_file():
        raise FileNotFoundError(target)
    return f'<a href="{escape(target)}">{escape(label)}</a>'


def page(section, title, lead, graphic, caption, references):
    return (f'<article><div class="section">{escape(section)}</div><h1>{escape(title)}</h1>'
            f'<p class="lead">{escape(lead)}</p><div class="visual">{graphic}</div>'
            f'<p class="caption">{escape(caption)}</p><footer>{" · ".join(link(*r) for r in references)}</footer></article>')


def historical_pages():
    attr = rows(PROJECT / "docs/reference_v2/data_attrition_by_label.csv")
    methods = {r["Forecast"]: r for r in rows(D3 / "forecasts.csv")}
    ev = data(D3 / "evidence.json")["displayed_values"]
    d3 = lambda name: "../docs/draft03/" + name
    ref = lambda name: "../docs/reference_v2/" + name
    papers = [("Plotnik et al.", "https://doi.org/10.1007/s00221-007-0955-7"),
              ("Clark et al.", "https://doi.org/10.1152/jn.00825.2009"),
              ("Steele et al.", "https://doi.org/10.1111/dmcn.12826")]
    frames = [
        page("Research question", "How far should a gait model move from the last pose?",
             "When a leg swings, the last pose and its recent movement offer different clues about what comes next. We test what these clues add and whether a transition learned from normal walking transfers across recordings.",
             timeline(), "The clock shows the nominal sampling times in both studies. The experiments compare predictions against measured two-dimensional joint positions.",
             [("Observation protocol", ref("protocol.md")), ("Workshop scope", "https://med-wm.github.io/aaai27-mwm/")]),
        page("Movement and measurement", "Why the direction of a step could matter",
             "Laboratory studies link walking impairment to changes in bilateral timing in Parkinson’s disease and in muscle coordination after stroke and in cerebral palsy.",
             steps([("Movement", "A leg swings, slows and reverses direction during walking."),
                    ("Visible evidence", "A camera records the changing image positions of joints."),
                    ("Forecast question", "Does the direction of recent image motion help once current posture is known?")]),
             "A similar two-dimensional path can arise from different movements, compensations or camera views. The videos provide neither muscle recordings nor a clinical severity score.", papers),
        page("GAVD cohort", "Which recordings reached the earlier benchmark?",
             "The five requested annotation groups span 666 sequences in 103 source videos. Timing, media availability and observation checks left 456 sequences in 91 videos.",
             table(["GAVD annotation", "Catalog sequences", "Retained sequences", "Retained videos", "Windows"],
                   [["Parkinson’s" if r["label"] == "parkinsons" else r["label"].capitalize(), r["catalog_sequences"], r["model_sequences"], r["model_sources"], f'{int(r["model_windows"]):,}'] for r in attr]),
             "Normal walks supplied 29 retained recording groups. Their repeated windows offer more observations of those recordings. The number of unique people is unknown.",
             [("Source and sequence counts", ref("data_attrition_by_label.csv")), ("GAVD dataset", "https://doi.org/10.1109/ACCESS.2025.3545787")]),
        page("Video ingestion", "How an annotation becomes a pose sequence",
             "Each sequence points to an original video, a person box and one-based native frame numbers. The original media stay together under data/videos-gavd.",
             steps([("Find the source", "Ambient resolves the original recording in the shared video cache."),
                    ("Decode frames", "The decoder uses zero-based indices. Keep the original frame numbers and actual times."),
                    ("Check the pose", "The earlier protocol checks the detected pelvis against the annotated person box and retains joint visibility.")]),
             "Converting frame indices once prevents a one-frame shift at every forecast target. A box check can still miss a person switch when two people overlap.",
             [("Ambient cache", "../../../ambient/utils/youtube_cache.py"), ("Ambient pose API", "../../../ambient/pose/keypoint_extractor.py"), ("Benchmark contract", ref("protocol.md"))]),
        page("Observation model", "The forecast describes articulation in the image",
             "The earlier benchmark centers each frame on the pelvis and divides horizontal and vertical coordinates by a torso scale estimated from the past.",
             table(["Measurement", "Use in the forecast"],
                   [["Body reference", "Both hips define the pelvis. The coordinates describe relative joint position."],
                    ["Pose visibility", "Each joint retains its observed or missing status. Only observed future targets receive an error."],
                    ["Target joints", "The model predicts each knee, ankle, heel and foot index on both legs."],
                    ["Actual time", "The last query spans 0.767 to 0.834 seconds after the prefix across retained windows."]]),
             "Normalization removes image translation and adjusts scale. Camera angle and occlusion can still change measured articulation.",
             [("Sampling audit", d3("sampling_summary.json")), ("Observation contract", ref("model_contract.md"))]),
        page("Evaluation design", "A recording stays intact during evaluation",
             "The earlier benchmark puts related windows and sequences in the same outer fold. Forecast fitting and model selection use normal development recordings.",
             steps([("Fit", "Normal training recordings supply the parameters for each forecaster."),
                    ("Evaluate", "Apply each forecaster to the same visible targets from held-out recordings."),
                    ("Compare", "Average windows within sequences, then sequences within recordings. Compare the paired recording errors.")]),
             "The five evaluation folds share some training data. The bootstrap intervals resample recording groups conditional on the fitted models.",
             [("Evaluation contract", ref("evaluation_contract.md")), ("Outer fold counts", d3("fold_counts.csv"))]),
        page("Earlier forecasts", "Current posture predicts part of the short future",
             "Persistence repeats the last position. A posture-conditioned transition learns where a joint is likely to move from its current configuration.",
             table(["Forecast", "Mean squared error × 1,000", "95% recording interval"],
                   [[name.replace("Current-posture transition", "Posture-conditioned transition"), methods[name]["MSE x1,000"], methods[name]["95% interval"]] for name in
                    ["Persistence", "Normal mean pose (post hoc)", "Bilateral history", "Current-posture transition", "Posture plus velocity"]]),
             f'The posture transition reduced mean squared error by {ev["posture_relative"]}% on 29 held-out normal recordings. The paired reduction was {ev["posture_gain"]} squared torso units, with a 95% interval of {ev["posture_gain_ci"]}.',
             [("Forecast estimates", d3("forecasts.csv")), ("Paired effects", d3("evidence.json"))]),
        page("Example recording", "One left ankle across eight future observations",
             "The dark line follows the measured ankle. The posture model predicts a different position for each query, while persistence stays fixed at the last observed value.",
             '<div class="legend"><span>● Observed</span><span class="teal">━ Current posture</span><span class="rust">┄ Persistence</span></div>' + example_plot(),
             "This is the first eligible normal window in lexical ID order with complete distal targets. At 0.6 seconds both forecasts miss the larger excursion.",
             [("Window selection", d3("figures/forecast_example_selection.json")), ("Trajectory values", d3("figures/forecast_example_data.csv"))]),
        page("Earlier training experiment", "Does hiding parts of the past improve forecasting?",
             "Six training masks hide roughly 40% of eligible observations in a fixed coordinate predictor. Each keeps the latest measured joint anchors available. A seventh arm uses the observed past.",
             table(["Training input", "Mean squared error × 1,000"],
                   [[name, next(r["MSE x1,000"] for r in rows(D3 / "complete_forecasts.csv") if r["Every declared forecast"] == name)] for name in
                    ["No prefix masking", "Uniform masking", "Anatomical tubes", "Motion-balanced masking"]]),
             "The displayed three-seed ensembles use the same targets. Grouping hidden joints by anatomy or balancing motion gave higher average error than uniform masking.",
             [("All seven arms and seeds", d3("complete_forecasts.csv")), ("Realized masking rates", d3("mask_exposure.csv"))]),
        page("Earlier anomaly experiment", "Does forecast error identify unusual gait?",
             "The locked score asks whether a recording is unusually easy or difficult to forecast given its prior movement and missingness. A comparator simply assigns a higher score to less observed future motion.",
             pair_plot(), "AUROC measures how often a labeled abnormal group ranks above a normal group. Lines show 95% bootstrap intervals. GAVD uses within-fold recording pairs. External transfer uses 90 coded participants.",
             [("Comparison data and paired intervals", d3("figures/ranking_comparison_data.csv")), ("External cohort", d3("external_cohort.csv"))]),
    ]
    return frames


def coverage_flow(full):
    names = [("Catalog", "annotated_sequences"), ("Local media", "decodable_sequences"),
             ("Reviewed poses", "reviewed_poses"), ("Pass target checks", "quality_sequences"),
             ("Disjoint spans", "retained_sequences")]
    out = []
    for i, (label, key) in enumerate(names):
        x = 12 + i * 216
        if i:
            out.append(line(x-45, 93, x-12, 93, GRID, 3))
            out.append(text(x-9, 99, "›", 25, MUTED))
        out.append(text(x, 100, f'{int(full[key]):,}', 44, TEAL))
        out.append(text(x, 145, label, 19))
    return svg("Sequence counts at each step of full GAVD processing.", 1080, 180, out)


def direction_plot(records):
    out = []
    x = lambda v: 405 + (v + 10) * 8.25
    for v in range(-10, 71, 10):
        out.append(line(x(v), 18, x(v), 172, NAVY if v == 0 else GRID, 1))
        out.append(text(x(v), 199, str(v).replace("-", "−"), 17, MUTED, 'text-anchor="middle"'))
    for i, (key, name, color) in enumerate([("unsigned", "Unsigned minus directional", TEAL),
                                            ("reversed", "Reversed minus directional", RUST)]):
        row = records[8, key]
        yi = 60 + 75*i
        lo, mid, hi = [1000 * float(row[k]) for k in ("lower95", "gain", "upper95")]
        out += [text(6, yi + 7, name, 22, color), line(x(lo), yi, x(hi), yi, color, 4),
                line(x(lo), yi-8, x(lo), yi+8, color, 2), line(x(hi), yi-8, x(hi), yi+8, color, 2),
                f'<circle cx="{x(mid)}" cy="{yi}" r="7" fill="{color}"/>']
    out.append(text(1040, 235, "Mean paired error difference × 1,000", 19, NAVY, 'text-anchor="end"'))
    return svg("Paired conditional 95 percent bootstrap intervals for error differences on 26 normal recording groups.", 1100, 250, out)


def expanded_pages():
    by_label = {r["label"]: r for r in rows(COVERAGE / "coverage.csv")}
    full, five, normal = (by_label[v] for v in ["all", "five requested", "normal"])
    paired = {(int(r["horizon"]), r["reference"]): r for r in rows(FORECAST / "paired_contrasts.csv") if r["label"] == "normal"}
    primary, reverse = paired[8, "unsigned"], paired[8, "reversed"]
    stats = data(D4 / "threshold_ranking.json")
    rates = [r for r in rows(D4 / "threshold_rates.csv") if r["feature"] == "prefix_motion"]
    cohort = [("Coverage by annotation", "../artifacts/draft04_coverage/coverage.csv"),
              ("Cohort and sampling rules", "../artifacts/draft04_coverage/cohort_identity.json")]
    forecasts = [("Analysis protocol", "../artifacts/draft04_forecast/protocol.md"),
                 ("Paired errors", "../artifacts/draft04_forecast/paired_contrasts.csv")]
    scales = lambda r: f'{1000*float(r):.2f}'.replace("-", "−")
    methods = [(name, key) for name, key in [("Persistence", "persistence"), ("Posture and support", "posture"),
               ("Posture and unsigned slopes", "unsigned"), ("Posture with unsigned and signed slopes", "directional"),
               ("Directional fit evaluated with reversed signs", "reversed")]]
    score_table = []
    for label, key in methods:
        score_table.append([label] + [scales(paired[h, "unsigned"]["directional_mse"] if key == "directional" else paired[h, key]["reference_mse"]) for h in (4, 8)])
    return [
        page("Expanded GAVD benchmark", "The new cohort covers all twelve annotations",
             "The Gait Abnormality Video Dataset (GAVD) contains 1,874 annotated sequences from 348 uploads. We reuse reviewed native-frame poses and retain measured targets on a common time grid.",
             coverage_flow(full),
             f'{int(full["retained_windows"]):,} windows remain in {full["retained_uploads"]} uploads. Grouping known or suspected related recordings leaves {full["retained_groups"]} groups. The diagram counts sequences throughout.',
             cohort),
        page("Expanded GAVD benchmark", "Five annotations define the direction experiment",
             "Normal recordings supply the training reference. Parkinson’s, stroke, cerebral palsy and myopathic annotations provide descriptive tests on other movement patterns.",
             table(["Annotation", "Sequences", "Uploads", "Groups present", "Disjoint windows"],
                   [[("Five annotations combined" if r["label"] == "five requested" else "Parkinson’s" if r["label"] == "parkinsons" else r["label"].capitalize()), r["retained_sequences"], r["retained_uploads"], r["retained_groups"], f'{int(r["retained_windows"]):,}']
                    for r in [normal, by_label["parkinsons"], by_label["stroke"], by_label["cerebral palsy"], by_label["myopathic"], five]]),
             "The combined row counts distinct groups across the five labels. All 32 cataloged normal uploads fall in these five folders, and 27 contributed eligible windows.",
             cohort),
        page("Observation pipeline", "Which joint positions enter a forecast?",
             "The expanded cohort uses poses measured within the annotated person’s box, expanded by 5%. The coordinates return to full-frame pixels before body normalization.",
             steps([("Sample", "Match each nominal 10 Hz query to a measured presentation time within 50 milliseconds."),
                    ("Normalize", "Center 16 joints on the pelvis and estimate the torso scale using only the past."),
                    ("Retain", "Require sufficient visible targets on each leg. Keep windows whose native-frame spans do not intersect within an upload.")]),
             "A visibility threshold of 0.5 and a finite two-dimensional position determine whether a joint can contribute. The future remains hidden when the model predicts.",
             cohort),
        page("Directional model", "Two fits isolate the value of knowing direction",
             "All models receive the same forecast targets. Three ridge models use the latest eight leg landmarks, their visibility, time since observation and recent observation counts.",
             table(["Model", "Access to recent movement"],
                   [["Posture", "Uses last positions and observation support."],
                    ["Unsigned slopes", "Adds the magnitude of each horizontal and vertical coordinate slope."],
                    ["Signed slopes", "Also adds the sign of each coordinate slope, which distinguishes opposite directions."],
                    ["Reversal check", "Uses the fitted signed model with every slope sign reversed. Its other inputs stay fixed."]]),
             "A straight line estimates each slope from measured times in the last six prefix samples. A joint with fewer than two observations receives zero slope. Reversing slopes may produce an uncommon input.",
             forecasts),
        page("Grouped evaluation", "How the direction comparison keeps recordings together",
             "Five folds separate groups of related recordings. The ridge models train only on normal observations from eligible training groups. Each fitted model uses the same fixed penalty.",
             steps([("Predict", "Forecast both coordinates of four landmarks per leg at eight future times."),
                    ("Pair", "Compare models on exactly the same observed future targets within each test window."),
                    ("Aggregate", "Average across legs, then windows within sequences and sequences within groups. Give each group equal weight.")]),
             "The primary contrast averages the first eight future samples. The four-sample result describes a shorter interval. Both use cumulative error across the interval.",
             forecasts),
        page("Directional model results", "A posture transition performs well on normal walks",
             "The table shows mean squared coordinate error on held-out normal recording groups, multiplied by 1,000. Lower values indicate closer predictions.",
             table(["Forecast", "First four samples", "First eight samples"], score_table),
             f'Across {primary["recordings"]} groups, signed slopes gave a lower eight-sample error than unsigned slopes in {primary["directional_wins"]}. The group mean was similar for the two fits.',
             forecasts),
        page("Directional model results", "Reversing a feature tests model reliance",
             "The primary comparison asks whether learning from signed slopes improves forecasting. The second comparison asks how a model that already uses them responds when the signs change.",
             direction_plot(paired),
             f'At eight samples the primary difference was {scales(primary["gain"])} [{scales(primary["lower95"])}, {scales(primary["upper95"])}]. Reversal raised error by {scales(reverse["gain"])} [{scales(reverse["lower95"])}, {scales(reverse["upper95"])}]. Positive values favor the directional model. Intervals resample groups with the fitted models fixed.',
             forecasts),
        page("External operating point", "An external ranking can survive a failed cutoff",
             "The third-smallest prefix-motion value among 29 earlier GAVD normal recordings sets a cutoff of 0.54832 torso units per second. External participants with a lower movement value would be flagged.",
             table(["External annotation", "Participants flagged", "Flag rate", "Exact 95% interval"],
                   [["Parkinson’s" if r["label"] == "parkinsons" else r["label"].capitalize(), f'{r["flagged"]} of {r["total"]}', f'{100*float(r["rate"]):.0f}%',
                     f'{100*float(r["lower"]):.1f}% to {100*float(r["upper"]):.1f}%'] for r in rates]),
             f'Low prefix motion reached external AUROC {stats["auc_prefix"]:.3f}, yet the fixed cutoff flagged nobody. Future-motion AUROC was {stats["auc_future"]:.3f}. Their paired difference was {stats["difference"]:.4f} [{stats["interval"][0]:.4f}, {stats["interval"][1]:.4f}]. This retrospective rule has no validated clinical operating point.',
             [("Threshold protocol", "../docs/draft04/threshold_protocol.md"), ("Observed counts", "../docs/draft04/threshold_rates.csv"),
              ("Paired rankings", "../docs/draft04/threshold_ranking.json"), ("Executed notebook 30", "../30_threshold_transport.ipynb")]),
    ]


STYLE = """
:root{--ink:#15364c;--teal:#00766d;--rust:#a53e20;--muted:#485d69;--grid:#c8d3d0;--paper:#fffefb}
*{box-sizing:border-box}
body{margin:0;background:#cbd4d4;color:var(--ink);font-family:Arial,Helvetica,sans-serif}
article{position:relative;display:flex;flex-direction:column;margin:24px auto;width:1200px;height:675px;padding:40px 64px 30px;background:var(--paper);break-after:page}
h1{margin:8px 0 11px;font-family:Georgia,serif;font-weight:normal;font-size:45px;line-height:1.07;letter-spacing:-1.5px}
.section{color:var(--teal);font-size:17px;font-weight:700;letter-spacing:.7px}
p{margin:0}
.lead{font-size:23px;line-height:1.34;max-width:1060px}
.visual{flex:1;min-height:0;display:flex;flex-direction:column;justify-content:center;padding:12px 0}
.visual svg{display:block;width:100%;height:auto;max-height:100%;font-family:Arial,Helvetica,sans-serif}
.caption{border-top:1px solid var(--grid);padding-top:13px;color:#384e5a;font-size:20px;line-height:1.36}
footer{font-size:14px;color:var(--muted);padding-top:15px;padding-right:54px}
footer a{color:inherit;text-decoration:underline;text-underline-offset:2px}
.num{position:absolute;bottom:28px;right:64px;font-size:14px;color:var(--muted)}
.flow{display:flex;align-items:flex-start;gap:13px}
.stage{width:30%;flex:1;border-top:4px solid var(--teal);padding-top:16px}
.stage b{font-family:Georgia,serif;font-weight:normal;font-size:29px;color:var(--teal)}
.stage p{font-size:22px;line-height:1.38;margin-top:10px}
.arrow{font-size:28px;color:var(--muted);margin-top:14px}
table{border-collapse:collapse;width:100%;font-size:21px;line-height:1.22;font-variant-numeric:tabular-nums}
th,td{text-align:left;vertical-align:middle;padding:8px 15px;border-bottom:1px solid #cfdbd9}
tr> :first-child{padding-left:0}thead th{font-size:17px;color:var(--teal);border-bottom:2px solid var(--teal)}
tbody th{font-weight:600}.legend{display:flex;gap:25px;font-size:18px;margin-bottom:0}.rust{color:var(--rust)}.teal{color:var(--teal)}
nav{position:fixed;bottom:8px;right:8px;display:flex;gap:6px;z-index:5}
nav button{border:1px solid var(--grid);border-radius:3px;padding:8px 14px;background:white;color:var(--ink);font-size:15px}
@media screen and (max-width:1220px){article{width:100%;height:auto;min-height:min(100vh,675px);margin:8px 0;padding:30px 4.5% 45px}.visual{min-height:180px;padding:25px 0}.num{bottom:20px;right:4.5%}}
@media screen and (max-width:720px){h1{font-size:32px}.lead,.caption,.stage p{font-size:17px}.flow{flex-direction:column;gap:10px}.arrow{display:none}.stage{width:100%;padding-top:8px}.stage b{font-size:23px}table{font-size:15px}th,td{padding:6px 4px}thead th{font-size:13px}.legend{font-size:13px}}
@page{size:1200px 675px;margin:0}
@media print{body{background:white}article{margin:0;break-inside:avoid;box-shadow:none}article:last-of-type{break-after:auto}nav{display:none}*{-webkit-print-color-adjust:exact;print-color-adjust:exact}}
"""

NAV = """
<nav aria-label="Slide navigation"><button id="prev" aria-label="Previous slide">Previous</button><button id="next" aria-label="Next slide">Next</button></nav>
<script>
const slides = [...document.querySelectorAll('article')];
function move(direction) {
  let nearest = slides.reduce((p,s,i) => Math.abs(s.getBoundingClientRect().top) < Math.abs(slides[p].getBoundingClientRect().top) ? i : p, 0);
  slides[Math.max(0, Math.min(slides.length-1, nearest+direction))].scrollIntoView();
}
document.getElementById('prev').onclick = () => move(-1);
document.getElementById('next').onclick = () => move(1);
document.addEventListener('keydown', e => {
  if (['ArrowLeft','ArrowRight','PageUp','PageDown'].includes(e.key)) {
    e.preventDefault(); move(['ArrowLeft','PageUp'].includes(e.key) ? -1 : 1);
  }
});
</script>
"""


def pose_strip():
    import numpy as np

    inventory = rows(COVERAGE / "windows.csv")
    receipt = data(COVERAGE / "cohort_identity.json")
    archive_path = COVERAGE / "windows.npz"
    for name in ("windows.csv", "windows.npz"):
        if hashlib.sha256((COVERAGE / name).read_bytes()).hexdigest() != receipt["outputs"][name]:
            raise ValueError(f"Observation identity changed: {name}")
    times_used = [0, 5, 10, 15, 19, 23]
    order = sorted(range(len(inventory)), key=lambda i: inventory[i]["window_id"])
    with np.load(archive_path, allow_pickle=False) as archive:
        valid = archive["valid"]
        index = next(i for i in order if inventory[i]["label"] == "normal"
                     and inventory[i]["view"] in ("left side", "right side") and valid[i, times_used][:, [0, 1, *range(6, 16)]].all())
        poses = archive["x"][index, times_used].astype(float)
        times = archive["times"][index, times_used]
    # BlazePose 11–16 and 23–32 in ascending order. Lines follow anatomical
    # shoulder-hip and hip-knee-ankle-heel/foot paths.
    left = [(0, 6), (6, 8), (8, 10), (10, 12), (12, 14), (10, 14)]
    right = [(a + 1, b + 1) for a, b in left]
    landmarks = [0, 1, *range(6, 16)]
    shown = poses[:, landmarks]
    ymin, ymax = shown[:, :, 1].min(), shown[:, :, 1].max()
    scale = min(155 / (ymax-ymin), 132 / (shown[:, :, 0].max() - shown[:, :, 0].min()))
    draw = []
    for n, (pose, time) in enumerate(zip(poses, times)):
        x = 90 + n * 176 + pose[:, 0] * scale
        y = 13 + (pose[:, 1] - ymin) * scale
        for a, b in [(0, 1), (6, 7)]:
            draw.append(line(x[a], y[a], x[b], y[b], MUTED, 1.6))
        for edges, color, dash in [(right, RUST, 'stroke-dasharray="4 2"'), (left, TEAL, "")]:
            for a, b in edges:
                draw.append(line(x[a], y[a], x[b], y[b], color, 2.5, dash))
        for j in landmarks:
            xx, yy = x[j], y[j]
            draw.append(f'<circle cx="{xx}" cy="{yy}" r="2.7" fill="{TEAL if j%2 == 0 else RUST}"/>')
        label = f"{float(time-times[3]):+.2f} s" if n != 3 else "0.00 s"
        draw.append(text(90 + n * 176, 207, label, 20, NAVY, 'text-anchor="middle"'))
    draw.append(line(701, 9, 701, 209, MUTED, 1, 'stroke-dasharray="4 5"'))
    label = "Six measured postures from the same window at the indicated times, each centered on its own pelvis."
    return svg(label, 1060, 220, draw), inventory[index]


def transport_page():
    panels = {r["panel"]: r for r in rows(COVERAGE / "transport.csv")}
    sensitivity = rows(COVERAGE / "exercise_transport_sensitivity.csv")
    panels.update({r["panel"]: r for r in sensitivity if r["analysis"] == "original panel"})
    selected = [("Normal", "normal"), ("Four focal conditions", "four focal conditions"),
                ("Seven other contexts", "seven other contexts"),
                ("Exercise alone", "exercise alone"),
                ("Six contexts excluding exercise", "six other contexts excluding exercise")]
    body = []
    for name, key in selected:
        r = panels[key]
        low, mid, high = [f'{1000*float(r[k]):.2f}'.replace("-", "−") for k in ("ci_low", "difference", "ci_high")]
        body.append([name, r["groups"], mid, f"[{low}, {high}]"])
    return page("Transport across recording contexts", "Exercise changes the conclusion across contexts",
                "This normal-trained model uses sixteen past samples. It loses to persistence across seven additional GAVD contexts, but gains ground when exercise recordings are excluded.",
                table(["Evaluation subset", "Groups", "Paired gain × 1,000", "95% interval"], body),
                "Positive gains favor the learned transition. A post hoc check also removed 42 windows from one upload with overlapping abnormal and cerebral palsy annotations. Both the seven-context loss and the six-context gain persisted.",
                [("Group estimates", "../artifacts/draft04_coverage/transport.csv"), ("Exercise sensitivity", "../artifacts/draft04_coverage/exercise_transport_sensitivity.csv"), ("Annotation overlap", "../artifacts/draft04_coverage/cross_label_intersections.csv")])


def new_pose_page():
    strip, sample = pose_strip()
    return page("Observation pipeline", "Six measured postures from one normal-labeled walk",
                "The solid teal lines join left-side landmarks, and the dashed orange lines join right-side landmarks. Each pose has its own pelvis origin. All six use the same scale. The diagram shows the shoulders and lower body.",
                strip,
                f'The vertical divider separates input from observed future. The example comes from upload {sample["source_id"]}, selected as the first normal side-view window by ID with all plotted joints visible. No forecast errors enter selection.',
                [("Window identities and native frame numbers", "../artifacts/draft04_coverage/windows.csv"),
                 ("Joint order", "../worldmodels/data.py"), ("Cohort identity", "../artifacts/draft04_coverage/cohort_identity.json")])


def adaptive_pages():
    source = "../artifacts/draft04_adaptive/"
    refs = [("Mixture protocol", source+"protocol.md"), ("Paired comparisons", source+"adaptive_results.csv")]
    records = {r["reference"]: r for r in rows(PROJECT/"artifacts/draft04_adaptive/adaptive_results.csv") if r["panel"] == "seven other contexts"}
    half = records["half"]
    contrasts = {r["reference"]: r for r in rows(PROJECT/"artifacts/draft04_adaptive/adaptive_half_contrasts.csv") if r["panel"] == "seven other contexts"}
    six = {r["reference"]: r for r in rows(PROJECT/"artifacts/draft04_adaptive/adaptive_half_contrasts.csv") if r["panel"] == "six other contexts excluding exercise"}
    name = {"persistence": "Hold the last pose", "posture": "Take the whole learned step",
            "half": "Take half the learned step", "constant": "Learn a constant weight on normal groups"}
    body = [[name[k], f'{1000*float(records[k]["reference_mse"]):.2f}'] for k in name]
    body.append(["Choose the weight from the observed prefix", f'{1000*float(half["adaptive_mse"]):.2f}'])
    return [
        page("Choosing the forecast step", "How far should the forecast move from the last pose?",
             "Persistence takes no step. A normal-trained transition takes a full step toward its predicted position. A mixture can take any fraction of that step.",
             steps([("First eight samples", "Use their latest measured posture to forecast the next eight observations."),
                    ("Next eight samples", "Compare that forecast with the now-observed positions. Find the fraction between zero and one that best fits them."),
                    ("Final eight samples", "Apply that fraction to the new transition from the second block. Only now reveal the future targets to score the forecast.")]),
             "All methods share the same eight-sample origin and future targets. The common torso scale uses the full sixteen-sample prefix, so the first comparison is retrospective. One window lacks the required final support.",
             refs),
        page("Choosing the forecast step", "The two weights gave similar mean errors",
             f'The prespecified comparison covers {int(half["windows"]):,} windows in {half["groups"]} recording groups across seven other GAVD contexts. Each row uses the shorter eight-sample origin.',
             table(["How the forecast moves from its anchor", "Mean squared error × 1,000"], body),
             f'The fixed-half error minus adaptive error was {1000*float(half["gain"]):.2f} [{1000*float(half["lower95"]):.2f}, {1000*float(half["upper95"]):.2f}]. The adaptive forecast won in {half["wins"]} of {half["groups"]} groups. Earlier outcomes motivated this exploratory experiment.',
             refs),
        page("Choosing the forecast step", "How much did the half step gain over each endpoint?",
             "Using the eight-sample origin, the half step reduced average error against each endpoint across seven contexts. This table gives the post hoc contrasts for those 202 groups.",
             table(["Comparison with fixed half", "Mean error reduction × 1,000", "95% group interval", "Groups improved"],
                   [[name[k], f'{1000*float(contrasts[k]["gain"]):.2f}',
                     f'[{1000*float(contrasts[k]["lower95"]):.2f}, {1000*float(contrasts[k]["upper95"]):.2f}]',
                     f'{contrasts[k]["wins"]} of {contrasts[k]["groups"]}'] for k in ("persistence", "posture")]),
             f'The fixed half step also gained after excluding exercise. Across {six["posture"]["groups"]} groups, its error reduction was {1000*float(six["persistence"]["gain"]):.2f} against persistence and {1000*float(six["posture"]["gain"]):.2f} against the full transition, on the same scale. The intervals hold the fitted models fixed.',
             [("Endpoint contrasts", source+"adaptive_half_contrasts.csv"), ("Primary adaptive comparison", source+"adaptive_results.csv")])
    ]


def closing_page():
    return page("Interpretation", "What a movement-observation model can establish",
                "These experiments ask whether a model predicts a measured joint trajectory on an unfamiliar recording. The clinical meaning of its errors requires a separate study.",
                table(["Evidence", "What follows from this study"],
                      [["Time and movement", "On normal recordings, current posture contains information about the short future. The incremental benefit of signed slopes remains uncertain."],
                       ["Different recording contexts", "Across seven further contexts, taking half the learned step improved on both endpoints. A weight chosen from previous movement gave a similar mean error."],
                       ["Clinical transport", "The external cohort preserves a movement ranking, while the fixed GAVD cutoff flags no external participants. A clinical threshold needs intended-use data."]]),
                "Keeping repeated footage and related recording series together limits leakage, but patient and site identities remain unverified. The study does not observe progression, treatment response or clinical decisions.",
                [("Direction estimates", "../artifacts/draft04_forecast/paired_contrasts.csv"),
                 ("Transport estimates", "../artifacts/draft04_coverage/transport.csv"), ("Cutoff counts", "../docs/draft04/threshold_rates.csv"), ("Current manuscript", "../docs/draft04/manuscript.pdf")])


def build():
    old = historical_pages()
    new = expanded_pages()
    pages = [old[0], old[1], new[0], new[1], new[2], new_pose_page(), new[3], new[4], new[5], new[6], transport_page(), *adaptive_pages(),
             old[2], old[3], old[4], old[5], old[6], old[7], old[8], old[9], new[7], closing_page()]
    numbered = [p.replace('</article>', f'<span class="num">{i} / {len(pages)}</span></article>') for i, p in enumerate(pages, 1)]
    body = ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>How far should a gait model move from the last pose?</title>'
            f'<style>{STYLE}</style></head><body>{"".join(numbered)}{NAV}</body></html>')
    if '—' in body:
        raise ValueError("Unexpected em dash in presentation")
    path = SLIDES / "draft04.html"
    path.write_text(body)
    return path, len(pages)


def export_pdf(path):
    chrome = os.environ.get("CHROME_BIN") or next((shutil.which(name) for name in
            ("google-chrome", "chromium", "chromium-browser") if shutil.which(name)), None)
    if not chrome:
        chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    if not Path(chrome).is_file():
        raise RuntimeError("Set CHROME_BIN to a local Chrome or Chromium executable.")
    with tempfile.TemporaryDirectory(prefix="medwm-slides-") as profile:
        pdf = Path(profile) / "slides.pdf"
        # Keep study-source links relative in the interactive deck. In the
        # portable PDF, print their labels without exposing absolute host paths.
        print_page = Path(profile) / "print.html"
        printable = re.sub(r'<a href="(?!https://)[^"]+">([^<]*)</a>', r'<span>\1</span>', path.read_text())
        print_page.write_text(printable)
        subprocess.run([chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--user-data-dir={profile}", f"--print-to-pdf={pdf}", print_page.as_uri()],
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True, timeout=90)
        if not pdf.is_file():
            raise RuntimeError("Chrome did not produce the PDF")
        shutil.copyfile(pdf, path.with_suffix(".pdf"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html-only", action="store_true", help="Skip the Chrome print export.")
    args = parser.parse_args()
    path, count = build()
    if not args.html_only:
        export_pdf(path)
    print(f"Built {count} pages at {path}")
