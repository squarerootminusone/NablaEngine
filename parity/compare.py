"""Did a merge make any scene worse? Compares two parity summaries scene by scene.

  python3 parity/compare.py BASE.json NEW.json      # summaries from summarize.py / parity/results

Prints scenes that passed in BASE and fail in NEW (regressions), scenes that newly pass, and scenes missing from
either run. Exit code 1 when there is a regression.
"""
import json
import sys


def rows(f):
    j = json.load(open(f))
    return {r["scene"]: r for s in j["steps"].values() for r in s["rows"] if r["done"]}, j


def main():
    a, ja = rows(sys.argv[1])
    b, jb = rows(sys.argv[2])
    worse = sorted(n for n in a if n in b and a[n]["passed"] and not b[n]["passed"])
    better = sorted(n for n in a if n in b and not a[n]["passed"] and b[n]["passed"])
    both = [n for n in a if n in b]
    print(f"{ja['engine']} -> {jb['engine']} ({jb['mode']}): {len(both)} scenes in both, "
          f"{sum(a[n]['passed'] for n in both)} -> {sum(b[n]['passed'] for n in both)} pass")
    for n in worse:
        print(f"  WORSE  {n}: {a[n].get('verdict', 'pass')} -> {b[n].get('verdict', 'fail')}")
    for n in better:
        print(f"  better {n}: {a[n].get('verdict', 'fail')} -> {b[n].get('verdict', 'pass')}")
    only = sorted(set(a) ^ set(b))
    if only:
        print(f"  in one run only: {len(only)} ({', '.join(only[:8])}{' ...' if len(only) > 8 else ''})")
    sys.exit(1 if worse else 0)


if __name__ == "__main__":
    main()
