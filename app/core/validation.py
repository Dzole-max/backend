"""Validation Lab core: ground-truth CSV parsing and accuracy scoring.

CSV format (header required, extra columns ignored):

    question,kind,option,percent[,segment_dimension,segment_value]

- kind: single | multi | likert
- likert options are the rating labels "1".."7" (scale inferred)
- rows without segment columns are the overall distribution; rows with
  them are per-segment breakdowns (e.g. segment_dimension=gender,
  segment_value=female)
"""

from __future__ import annotations

import csv
import io
from typing import Any

from . import analysis, calibration

SUPPORTED_KINDS = {"single", "multi", "likert"}


class GroundTruthError(ValueError):
    pass


def parse_ground_truth_csv(text: str) -> dict[str, Any]:
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        raise GroundTruthError("The CSV is empty.")
    fields = {f.strip().lower() for f in reader.fieldnames}
    required = {"question", "kind", "option", "percent"}
    missing = required - fields
    if missing:
        raise GroundTruthError(
            f"CSV is missing required columns: {sorted(missing)}. "
            f"Expected header: question,kind,option,percent[,segment_dimension,segment_value]"
        )

    questions: dict[str, dict[str, Any]] = {}
    for line_no, row in enumerate(reader, start=2):
        row = { (k or "").strip().lower(): (v or "").strip() for k, v in row.items() }
        text_q = row.get("question", "")
        kind = row.get("kind", "").lower()
        option = row.get("option", "")
        if not text_q or not option:
            continue  # blank line
        if kind not in SUPPORTED_KINDS:
            raise GroundTruthError(
                f"Line {line_no}: unsupported kind {kind!r}. Supported: {sorted(SUPPORTED_KINDS)}"
            )
        try:
            percent = float(row.get("percent", ""))
        except ValueError as exc:
            raise GroundTruthError(f"Line {line_no}: percent {row.get('percent')!r} is not a number.") from exc
        if not (0 <= percent <= 100):
            raise GroundTruthError(f"Line {line_no}: percent must be between 0 and 100.")

        q = questions.setdefault(
            text_q, {"text": text_q, "kind": kind, "options": [], "real": {}, "segments": {}}
        )
        if q["kind"] != kind:
            raise GroundTruthError(f"Line {line_no}: question {text_q!r} appears with two kinds.")
        if option not in q["options"]:
            q["options"].append(option)

        seg_dim = row.get("segment_dimension", "")
        seg_val = row.get("segment_value", "")
        if seg_dim and seg_val:
            q["segments"].setdefault(seg_dim, {}).setdefault(seg_val, {})[option] = percent
        else:
            q["real"][option] = percent

    if not questions:
        raise GroundTruthError("No data rows found in the CSV.")

    out = []
    for q in questions.values():
        if not q["real"]:
            raise GroundTruthError(f"Question {q['text']!r} has only segment rows, no overall distribution.")
        total = sum(q["real"].values())
        # Multi-select rows are % of respondents per option and may sum past 100.
        if q["kind"] != "multi" and not (85 <= total <= 115):
            raise GroundTruthError(
                f"Question {q['text']!r}: overall percentages sum to {total:.0f} — expected ~100. "
                "(Multi-select questions may legitimately exceed 100; if so, mark kind=multi.)"
            )
        if q["kind"] == "likert":
            try:
                ratings = sorted(int(o) for o in q["options"])
            except ValueError as exc:
                raise GroundTruthError(
                    f"Question {q['text']!r}: likert options must be integer ratings."
                ) from exc
            q["scale_max"] = max(ratings)
            q["options"] = [str(r) for r in ratings]
        else:
            q["scale_max"] = None
        out.append(q)
    return {"questions": out}


def score_validation(
    ground_truth: dict[str, Any],
    synthetic_by_question: dict[str, dict[str, Any]],  # question text -> distribution dict
    synthetic_segments: dict[str, dict[str, dict[str, Any]]] | None = None,
    # question text -> dim -> {segment: distribution}
) -> dict[str, Any]:
    """Compare real vs synthetic distributions. Returns the metrics blob
    stored on the ValidationStudy and rendered by the report UI."""
    per_question = []
    cal_points: list[tuple[str, float, float]] = []

    for q in ground_truth["questions"]:
        dist = synthetic_by_question.get(q["text"])
        if dist is None:
            continue
        options = q["options"]
        real = [float(q["real"].get(o, 0.0)) for o in options]
        synth = [float((dist.get("percentages") or {}).get(o, 0.0)) for o in options]

        per_option = [
            {"option": o, "real": r, "synthetic": s, "error": s - r}
            for o, r, s in zip(options, real, synth)
        ]
        for o, r, s in zip(options, real, synth):
            cal_points.append((q["text"], s, r))

        segments_out = {}
        if synthetic_segments and q.get("segments"):
            for dim, real_segs in q["segments"].items():
                synth_segs = (synthetic_segments.get(q["text"]) or {}).get(dim) or {}
                seg_rows = {}
                for seg, real_dist in real_segs.items():
                    sdist = synth_segs.get(seg)
                    if sdist is None:
                        continue
                    r_vec = [float(real_dist.get(o, 0.0)) for o in options]
                    s_vec = [float((sdist.get("percentages") or {}).get(o, 0.0)) for o in options]
                    seg_rows[seg] = {
                        "mae": calibration.mae(s_vec, r_vec),
                        "n": sdist.get("n", 0),
                    }
                if seg_rows:
                    segments_out[dim] = seg_rows

        per_question.append(
            {
                "text": q["text"],
                "kind": q["kind"],
                "options": options,
                "n_synthetic": dist.get("n", 0),
                "per_option": per_option,
                "pearson": calibration.pearson(synth, real),
                "spearman": calibration.spearman(synth, real),
                "mae": calibration.mae(synth, real),
                "jsd": calibration.jensen_shannon_divergence(synth, real),
                "segments": segments_out,
            }
        )

    def _mean(values: list[float | None]) -> float | None:
        vals = [v for v in values if v is not None]
        return sum(vals) / len(vals) if vals else None

    report = calibration.calibrate(cal_points)
    scatter = [
        {"question": g, "synthetic": s, "real": r} for g, s, r in cal_points
    ]
    return {
        "per_question": per_question,
        "overall": {
            "n_questions": len(per_question),
            "pearson": _mean([q["pearson"] for q in per_question]),
            "spearman": _mean([q["spearman"] for q in per_question]),
            "mae": _mean([q["mae"] for q in per_question]),
            "jsd": _mean([q["jsd"] for q in per_question]),
        },
        "calibration": report.to_dict() if report else None,
        "scatter": scatter,
    }


def questions_for_study(ground_truth: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert parsed ground truth into study question payloads."""
    out = []
    for q in ground_truth["questions"]:
        out.append(
            {
                "kind": q["kind"],
                "text": q["text"],
                "options": None if q["kind"] == "likert" else q["options"],
                "scale_max": q.get("scale_max"),
            }
        )
    return out


def crosstab_dimensions(ground_truth: dict[str, Any]) -> set[str]:
    dims: set[str] = set()
    for q in ground_truth["questions"]:
        dims.update(q.get("segments", {}).keys())
    return dims & set(analysis.DEMOGRAPHIC_DIMS)
