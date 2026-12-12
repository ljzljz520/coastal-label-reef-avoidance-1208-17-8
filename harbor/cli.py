"""Command line entry point.

  python -m harbor.cli gen-suite OUT_DIR [--svg]
  python -m harbor.cli check OUT_DIR
  python -m harbor.cli benchmark
  python -m harbor.cli viewer CHART_ID OUT_HTML
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from .benchmark import run_benchmark
from .charts import build_suite, write_suite
from .render import write_svgs
from .verification import run_full_check
from .viewer import write_viewer


def cmd_gen_suite(args):
    charts = build_suite()
    write_suite(charts, args.out_dir)
    if args.svg:
        write_svgs(charts, os.path.join(args.out_dir, "svg"))
    print(f"wrote {len(charts)} charts to {args.out_dir}")


def cmd_check(args):
    charts = build_suite()
    report = run_full_check(charts)
    print(json.dumps(report, indent=1, ensure_ascii=False))
    if not report["all_ok"]:
        sys.exit(1)
    print(f"ALL CHECKS PASSED; max arc error "
          f"{report['max_arc_error_mm']:.2e} mm (tolerance 0.3 mm)")


def cmd_benchmark(args):
    res = run_benchmark(threads=args.threads, repeats=args.repeats)
    print("OVERALL:", "PASS" if res.passes else "FAIL")
    if not res.passes:
        sys.exit(1)


def cmd_viewer(args):
    charts = {c.chart_id: c for c in build_suite()}
    if args.chart_id not in charts:
        print(f"unknown chart {args.chart_id}; "
              f"choose from {sorted(charts)[:8]} ...")
        sys.exit(2)
    write_viewer(charts[args.chart_id], args.out_html)
    print(f"wrote {args.out_html}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="harbor")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("gen-suite")
    p.add_argument("out_dir")
    p.add_argument("--svg", action="store_true")
    p.set_defaults(func=cmd_gen_suite)

    p = sub.add_parser("check")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("benchmark")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--repeats", type=int, default=3)
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("viewer")
    p.add_argument("chart_id")
    p.add_argument("out_html")
    p.set_defaults(func=cmd_viewer)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
