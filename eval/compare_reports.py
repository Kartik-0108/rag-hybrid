"""Compare the latest timestamped retrieval reports without rerunning retrieval."""

import argparse
import sys
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field, NonNegativeInt

from app.config import Settings
from eval.run_eval import Location, Miss

MODES = {
    "bm25": "BM25",
    "dense": "Dense",
    "hybrid": "Hybrid RRF",
    "hybrid_rerank": "Hybrid + Rerank",
}
METRICS = ("recall@5", "recall@10", "mrr@10")
Score = Annotated[float, Field(ge=0, le=1)] | None


class Benchmark(BaseModel):
    retriever: str
    sample: bool
    dataset_sha256: str = Field(min_length=1)
    chunks_sha256: str = Field(min_length=1)
    answerable_count: NonNegativeInt
    unanswerable_count: NonNegativeInt
    page: dict[str, Score]
    quote: dict[str, Score]
    misses: list[Miss] | None = None


def load_latest(directory: Path, sample: bool = False) -> dict[str, Benchmark]:
    """UTC timestamps in run_eval filenames sort chronologically, even after copying."""
    reports: dict[str, Benchmark] = {}
    prefix = "sample-" if sample else ""
    for mode in MODES:
        path = max(directory.glob(f"{prefix}{mode}-*Z.json"), key=lambda p: p.name, default=None)
        if path is None:
            raise ValueError(f"No {prefix}{mode} report in {directory}. Run all four modes.")
        report = Benchmark.model_validate_json(path.read_bytes())
        if report.retriever != mode or report.sample != sample:
            raise ValueError(f"Report metadata disagrees with filename: {path.name}")
        for group in (report.page, report.quote):
            for metric in METRICS:
                if metric not in group or (group[metric] is None) != (report.answerable_count == 0):
                    raise ValueError(f"Missing or inconsistent {metric} in {path.name}")
        reports[mode] = report

    for field in ("dataset_sha256", "chunks_sha256", "answerable_count", "unanswerable_count"):
        if len({getattr(report, field) for report in reports.values()}) != 1:
            raise ValueError(f"Latest reports differ on {field}. Rerun on the same inputs.")
    return reports


def _cell(value: Score, baseline: Score, show_delta: bool) -> str:
    if value is None or baseline is None:
        return "N/A"
    delta = f" ({value - baseline:+.3f})" if show_delta else ""
    return f"{value:.3f}{delta}"


def _escape(value: str) -> str:
    return " ".join(value.split()).replace("|", r"\|")


def _location(hit: Location) -> str:
    end = f"-{hit.page_end}" if hit.page_end != hit.page_start else ""
    return f"{_escape(hit.doc_id)} p.{hit.page_start}{end}"


def _failure_lines(reports: dict[str, Benchmark]) -> list[str]:
    lines = ["", "### Missed questions", ""]
    for mode, report in reports.items():
        lines.append(f"#### {MODES[mode]}")
        lines.append("")
        if report.misses is None and report.quote["recall@5"] != 1:
            lines.append("No diagnostics in this older report. Rerun this mode with eval.run_eval.")
        elif not report.misses:
            lines.append("No misses at 5 or 10." if report.answerable_count else "No answerable questions.")
        else:
            lines.extend([
                "| Question | Expected | Page rank | Quote rank | Top 3 in order |",
                "|---|---|---:|---:|---|",
            ])
            # Put page misses first, then quote misses, then late hits.
            ordered = sorted(
                report.misses,
                key=lambda m: (m.page_rank is None, m.quote_rank is None,
                               m.quote_rank or 0, m.page_rank or 0),
                reverse=True,
            )
            for miss in ordered:
                hits = ", ".join(map(_location, miss.top_3[:3])) or "No hits"
                lines.append(
                    f"| {_escape(miss.question)} | {_escape(miss.expected_doc)} p.{miss.expected_page} "
                    f"| {miss.page_rank or 'Miss@10'} | {miss.quote_rank or 'Miss@10'} | {hits} |"
                )
        lines.append("")
    return lines


def compare_reports(directory: Path, *, sample: bool = False, show_failures: bool = False) -> str:
    reports = load_latest(directory, sample)
    base = reports["bm25"]
    count = base.answerable_count + base.unanswerable_count
    label = "Sample" if sample else "Benchmark"
    lines = [
        f"**{label}** - {count} questions - {base.answerable_count} answerable",
        "",
        "Scores use a 0 to 1 scale. Parentheses show absolute deltas vs BM25.",
        "",
        "| Mode | Page Recall@5 | Page Recall@10 | Page MRR@10 | Quote Recall@5 "
        "| Quote Recall@10 | Quote MRR@10 | unanswerable_count |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, report in reports.items():
        cells = [
            _cell(group[key], reference[key], mode != "bm25")
            for group, reference in ((report.page, base.page), (report.quote, base.quote))
            for key in METRICS
        ]
        lines.append(f"| {MODES[mode]} | {' | '.join(cells)} | {report.unanswerable_count} |")
    if show_failures:
        lines.extend(_failure_lines(reports))
    return "\n".join(lines).rstrip()


def main() -> None:
    if sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports-dir", type=Path, default=Settings().eval_reports_dir)
    parser.add_argument("--sample", action="store_true", help="Only compare sample reports.")
    parser.add_argument("--show-failures", action="store_true", help="List misses at 5 or 10.")
    args = parser.parse_args()
    try:
        print(compare_reports(args.reports_dir, sample=args.sample, show_failures=args.show_failures))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()


