"""mapoc CLI: derive | run | eval | report | compare | protocol | arrays."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser("mapoc")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("derive", help="build a derived / synthetic dataset from a spec")
    d.add_argument("kind", choices=["syn"])
    d.add_argument("spec")
    d.add_argument("--fs", type=int, help="override fs in the spec")

    r = sub.add_parser("run", help="run an experiment config (process + evaluate)")
    r.add_argument("config")
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--limit", type=int)
    r.add_argument("--results", help="results root (default ./results)")

    e = sub.add_parser("eval", help="re-score existing run directories (outputs kept; refreshes metrics / summary / protocol)")
    e.add_argument("run_dirs", nargs="+")
    e.add_argument("--workers", type=int, default=8)

    rp = sub.add_parser("report", help="table of summary.json across runs")
    rp.add_argument("runs", nargs="+")
    rp.add_argument("--metrics", nargs="*")

    c = sub.add_parser("compare", help="paired comparison B vs A on common items (bootstrap CI, win rate, Wilcoxon)")
    c.add_argument("run_a")
    c.add_argument("run_b")
    c.add_argument("--metrics", nargs="*")
    c.add_argument("--group", help="cluster key for the bootstrap (default: g_room / g_scene / g_session if present)")
    c.add_argument("--json", help="also write the rows to this file")

    pr = sub.add_parser("protocol", help="evaluation protocol lock: write or verify configs/protocol/lock.json")
    pr.add_argument("action", choices=["lock", "check"])

    a = sub.add_parser("arrays", help="print array geometry facts (aperture, spacing, alias freq)")
    a.add_argument("ids", nargs="*")

    args = ap.parse_args(argv)
    if args.cmd == "derive":
        from mapoc.datasets import syn_track
        spec = args.spec
        if args.fs:
            import tempfile, yaml
            cfg = yaml.safe_load(Path(spec).read_text()); cfg["fs"] = args.fs
            tmp = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False); yaml.safe_dump(cfg, tmp); tmp.close()
            spec = tmp.name
        syn_track.build(spec)
    elif args.cmd == "run":
        from mapoc.run import run_experiment
        run_experiment(args.config, args.results, args.workers, args.limit)
    elif args.cmd == "eval":
        from mapoc.run import evaluate, load_items
        for rd in args.run_dirs:
            cfg = json.loads((Path(rd) / "run.json").read_text())["config"]
            evaluate(Path(rd), load_items(cfg), cfg, args.workers)
            print(f"[mapoc] re-scored {rd}")
    elif args.cmd == "protocol":
        from mapoc import protocol
        if args.action == "lock":
            lk = protocol.make_lock()
            print(f"wrote {protocol.LOCK} (eval code {lk['eval_code_sha256'][:12]})")
        else:
            probs = protocol.check()
            print("protocol" + (": OK" if not probs else ": MISMATCH\n  " + "\n  ".join(probs)))
            raise SystemExit(1 if probs else 0)
    elif args.cmd == "compare":
        from mapoc.eval.compare import compare, print_table, write_json
        rows = compare(Path(args.run_a), Path(args.run_b), args.metrics, args.group)
        print_table(rows, Path(args.run_a).name, Path(args.run_b).name)
        if args.json:
            write_json(rows, Path(args.json))
    elif args.cmd == "report":
        rows = []
        for rd in args.runs:
            s = json.loads((Path(rd) / "summary.json").read_text())["metrics"]
            rows.append((Path(rd).name, s))
        keys = args.metrics or sorted({k for _, s in rows for k in s if not k.startswith(("erle_m", "num_", "fs", "failed"))})
        print("| run | " + " | ".join(keys) + " |")
        print("|---|" + "---|" * len(keys))
        for name, s in rows:
            cells = []
            for k in keys:
                v = s.get(k, {})
                cells.append(f"{v['mean']:.2f} [{v.get('ci_lo', float('nan')):.2f},{v.get('ci_hi', float('nan')):.2f}]" if "mean" in v else "N/A")
            print(f"| {name} | " + " | ".join(cells) + " |")
    elif args.cmd == "arrays":
        from mapoc.geometry import ArrayGeometry
        root = Path(__file__).resolve().parents[2] / "configs" / "arrays"
        ids = args.ids or sorted(p.stem for p in root.glob("*.yaml"))
        for i in ids:
            g = ArrayGeometry.load(root / f"{i}.yaml")
            print(f"{g.id:22s} M={g.num_mics:2d} aperture={g.aperture_m*100:6.2f} cm  min_d={g.min_spacing_m*100:5.2f} cm  "
                  f"alias>{g.spatial_alias_hz()/1000:5.2f} kHz  ambiguity={g.ambiguity}")


if __name__ == "__main__":
    main()
