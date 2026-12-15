"""Markdown table rows for the optimization log.

    python evals/table.py BASELINE_TEST TEST[=label] [TEST[=label] ...] [--samples-file FILE]

One row per test: precision / recall / class ok / score (non-cut objects, %), score difference to the baseline
with its paired 95% bootstrap interval, and the all-object numbers for context."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import yaml  # noqa: E402

import evaluate as E  # noqa: E402

HERE = Path(__file__).resolve().parent.parent


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    keys = None
    if "--samples-file" in args:
        i = args.index("--samples-file")
        keys = {l.strip() for l in Path(args[i + 1]).read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")}
        del args[i:i + 2]
    base, rest = args[0], args[1:]
    cfg = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
    names = [base] + [r.split("=")[0] for r in rest]
    labels = {base: base} | {r.split("=")[0]: (r.split("=")[1] if "=" in r else r) for r in rest}
    tests = {n: E.load_test(n, cfg, keys) for n in names}
    shared = sorted(set.intersection(*(set(v) for v in tests.values())))
    b = [tests[base][k][0] for k in shared]
    print(f"| variant | n | precision | recall | class ok | score | Δ score vs baseline [95% CI] | all P / R / cls | cut flag | letter |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for n in names:
        cs = [tests[n][k][0] for k in shared]
        m = E.metrics(E.total(cs))
        if n == base:
            d = "–"
        else:
            ci = E.bootstrap(cs, ref=b)["score"]
            d = f"{100 * (m['score'] - E.metrics(E.total(b))['score']):+.1f} [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]"
        f = lambda v: "–" if v != v else f"{100 * v:.1f}"
        print(f"| {labels[n]} | {len(shared)} | {f(m['precision'])} | {f(m['recall'])} | {f(m['class_ok'])} | **{f(m['score'])}** | {d} | "
              f"{f(m['all_precision'])} / {f(m['all_recall'])} / {f(m['all_class_ok'])} | {f(m['cutflag_ok'])} | {f(m['letter_ok'])} |")


if __name__ == "__main__":
    main()
