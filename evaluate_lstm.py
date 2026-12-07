"""
Compare the old and the simplified next-icon LSTM with bigram and unigram
baselines on held-out example sequences (seed_corpus() from train_lstm.py).

Splits: the distinct sequences are sorted, shuffled with random.Random(100 + f)
for f = 0..4, and the last 15% are held out. Each model trains on the full
corpus (with repeats) minus the held-out sequences. At every position after the
first icon, all icons are ranked, skipping <bos> and the icon just tapped.
Reports Top-1, Top-3 and MRR as mean ± std over the 5 folds, plus Top-3 after
2+ icons, on math sequences (any num_ / math_ icon) and on general sequences.

Usage:
  python evaluate_lstm.py
  python evaluate_lstm.py --out results/evaluation.json
"""

import argparse
import json
import math
import random
import sys
import time

from lstm_model import NextIconLSTM
from train_lstm import ICON_IDS, seed_corpus, _bigram_baseline, _unigram_baseline

FOLDS = range(5)
TEST_FRAC = 0.15
EPOCHS = 40
LEARNING_RATE = 0.01
CONFIGS = {
    "old LSTM": dict(embed_dim=24, hidden_dim=48, weight_decay=1e-4),
    "new LSTM": dict(embed_dim=12, hidden_dim=16, weight_decay=1e-3),
}
SLICES = {
    "all": lambda seq, t: True,
    "after 2+ icons": lambda seq, t: t >= 2,
    "math": lambda seq, t: _is_math(seq),
    "general": lambda seq, t: not _is_math(seq),
}


def _is_math(seq):
    return any(tok.startswith(("num_", "math_")) for tok in seq)


def evaluate(rank, sentences):
    """Top-1, Top-3 and MRR per slice, counted per prediction position."""
    acc = {s: [0, 0, 0.0, 0] for s in SLICES}
    for seq in sentences:
        for t in range(1, len(seq)):
            ranked = rank(seq[:t])
            rr = 1.0 / (ranked.index(seq[t]) + 1) if seq[t] in ranked else 0.0
            for name, keep in SLICES.items():
                if keep(seq, t):
                    a = acc[name]
                    a[0] += ranked[:1] == [seq[t]]
                    a[1] += seq[t] in ranked[:3]
                    a[2] += rr
                    a[3] += 1
    return {s: {"top1": a[0] / a[3], "top3": a[1] / a[3], "mrr": a[2] / a[3], "n": a[3]}
            for s, a in acc.items()}


def lstm_ranker(model):
    # predict() already skips <bos> and the icon just tapped; ask for the full ranking.
    return lambda prefix: [w for w, _ in model.predict(prefix, len(model.vocab))]


def mean_std(xs):
    m = sum(xs) / len(xs)
    return m, math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="optional path for a JSON copy of the results")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

    corpus = seed_corpus()
    unique = sorted({tuple(s) for s in corpus})
    n_test = round(len(unique) * TEST_FRAC)
    results = {name: [] for name in [*CONFIGS, "bigram", "unigram"]}
    params = {}
    print(f"corpus {len(corpus)} sequences, {len(unique)} distinct, {n_test} held out per fold")

    for f in FOLDS:
        order = list(unique)
        random.Random(100 + f).shuffle(order)
        held_out = set(order[-n_test:])
        train = [s for s in corpus if tuple(s) not in held_out]
        test = [list(s) for s in order[-n_test:]]
        for name, cfg in CONFIGS.items():
            start = time.perf_counter()
            model = NextIconLSTM(ICON_IDS, embed_dim=cfg["embed_dim"], hidden_dim=cfg["hidden_dim"])
            model.train(train, epochs=EPOCHS, lr=LEARNING_RATE,
                        weight_decay=cfg["weight_decay"], verbose=False)
            params[name] = int(sum(v.size for v in model.params.values()))
            results[name].append(evaluate(lstm_ranker(model), test))
            print(f"fold {f} {name}: top-3 {results[name][-1]['all']['top3']:.3f} "
                  f"({time.perf_counter() - start:.0f}s)", flush=True)
        results["bigram"].append(evaluate(_bigram_baseline(train), test))
        results["unigram"].append(evaluate(_unigram_baseline(train), test))
        print(f"fold {f}: train {len(train)}, test {len(test)}, "
              f"positions {results['bigram'][-1]['all']['n']}", flush=True)

    summary = {}
    for name, runs in results.items():
        summary[name] = {}
        for s in SLICES:
            summary[name][s] = {k: mean_std([r[s][k] for r in runs]) for k in ("top1", "top3", "mrr")}
            summary[name][s]["n"] = mean_std([r[s]["n"] for r in runs])[0]

    print("\nparameters:", params)
    print("\n| Model | Top-1 (%) | Top-3 (%) | MRR |")
    print("|---|---|---|---|")
    for name in results:
        a = summary[name]["all"]
        print(f"| {name} | {a['top1'][0] * 100:.1f} ± {a['top1'][1] * 100:.1f} | "
              f"{a['top3'][0] * 100:.1f} ± {a['top3'][1] * 100:.1f} | "
              f"{a['mrr'][0]:.3f} ± {a['mrr'][1]:.3f} |")

    slices = [s for s in SLICES if s != "all"]
    print("\nTop-3 (%) by slice (mean positions per fold):")
    print("| Model | " + " | ".join(f"{s} ({summary['bigram'][s]['n']:.0f})" for s in slices) + " |")
    print("|---|" + "---|" * len(slices))
    for name in results:
        cells = [f"{summary[name][s]['top3'][0] * 100:.1f} ± {summary[name][s]['top3'][1] * 100:.1f}"
                 for s in slices]
        print(f"| {name} | " + " | ".join(cells) + " |")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"params": params, "summary": summary, "runs": results}, fh, indent=1)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
