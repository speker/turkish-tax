# /// script
# requires-python = ">=3.12"
# dependencies = ["huggingface-hub==2.4.0", "numpy==2.5.4"]
# ///
"""Passage bootstrap for the GGUF Belebele accuracy differences, next to the question bootstrap.

Belebele asks one or two questions about each passage, so its 900 questions are not independent draws.
belebele_gguf_ozet.py resamples the questions; this script also resamples the 488 passages with
replacement, keeps every question of each drawn passage, and compares the two 95% percentile intervals.

Run from the repository root:
  uv run python projects/tr-quant/belebele_passage_bootstrap.py \
    --out projects/tr-quant/results/belebele-gguf/passage_bootstrap.csv

Inputs: projects/tr-quant/results/belebele-gguf/<model>/ (<lang>_<variant>.csv with the log-probabilities
of the four answers per question, gold_<lang>.json) and data/tur_Latn.jsonl and data/eng_Latn.jsonl of
facebook/belebele, downloaded anonymously, which give the passage of each question.
One numpy Generator with seed 0 draws 10,000 question resamples first, exactly as belebele_gguf_ozet.py
does, then 10,000 passage resamples. Passages are numbered in order of first appearance in the dataset.
A replicate's statistic is the mean difference over all questions it contains, in percentage points.
Output: one row per model, comparison and text (tr, en, tr_minus_en) with the difference, both intervals,
the ratio of their widths and whether each interval excludes zero. Exit code 1 if a question interval
differs from the model's ozet.json.
"""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download

RESULTS = Path("projects/tr-quant/results/belebele-gguf")
BELEBELE = "facebook/belebele"
REVISION = "7899cdfa4e1e0d733fd77c848e2c273cb1d32be2"
FILES = {"tr": "data/tur_Latn.jsonl", "en": "data/eng_Latn.jsonl"}
LANGS = ("tr", "en")
SEED = 0
N_BOOT = 10_000
NUMPY = "2.5.4"
COLUMNS = (
    "model",
    "comparison",
    "text",
    "delta_pp",
    "question_ci_low",
    "question_ci_high",
    "passage_ci_low",
    "passage_ci_high",
    "width_ratio",
    "question_ci_excludes_zero",
    "passage_ci_excludes_zero",
)


def load_belebele(lang: str) -> tuple[list[dict], str]:
    path = hf_hub_download(BELEBELE, FILES[lang], repo_type="dataset", revision=REVISION, token=False)
    raw = Path(path).read_bytes()
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    return rows, hashlib.sha256(raw).hexdigest()


def passage_index(rows: dict[str, list[dict]]) -> np.ndarray:
    keys = {lang: [(r["link"], int(r["question_number"])) for r in rows[lang]] for lang in LANGS}
    if keys["tr"] != keys["en"] or len(set(keys["tr"])) != len(keys["tr"]):
        raise SystemExit("Turkish and English questions differ in order or are not unique")
    first: dict[str, int] = {}
    index = np.array([first.setdefault(link, len(first)) for link, _ in keys["tr"]])
    for lang in LANGS:
        texts = [r["flores_passage"] for r in rows[lang]]
        if not len(set(zip(index.tolist(), texts, strict=True))) == len(set(texts)) == len(first):
            raise SystemExit(f"{lang}: passages grouped by link and by passage text differ")
    return index


def correct(path: Path, gold: np.ndarray) -> np.ndarray:
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if [int(r["soru"]) for r in rows] != list(range(len(gold))):
        raise SystemExit(f"{path}: rows are not questions 0 to {len(gold) - 1} in order")
    scores = np.array([[float(r[f"p{k}"]) for k in range(4)] for r in rows])
    return scores.argmax(1) == gold


def interval(samples: np.ndarray) -> tuple[float, float]:
    return float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def excludes_zero(lo: float, hi: float) -> bool:
    return lo > 0 or hi < 0


def published(summary: dict, variant: str, base: str, text: str) -> dict:
    if base == "bf16":
        section = summary["bf16_farki"][variant]
    else:
        section = summary["matris_dili"][f"{variant} - {base}"]
    return section["tr_eksi_en" if text == "tr_minus_en" else text]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if np.__version__ != NUMPY:
        raise SystemExit(f"numpy {NUMPY} gives the published resamples; found {np.__version__}")
    if not args.results.is_dir():
        raise SystemExit(f"{args.results} not found; run from the repository root")

    rows, digests = {}, {}
    for lang in LANGS:
        rows[lang], digests[lang] = load_belebele(lang)
        print(f"{BELEBELE}@{REVISION[:7]} {FILES[lang]}: {len(rows[lang])} questions, sha256 {digests[lang]}")
    passage = passage_index(rows)
    n_questions, n_passages = len(passage), int(passage.max()) + 1
    size = np.bincount(passage, minlength=n_passages)
    print(
        f"{n_passages} passages, {size.min()} to {size.max()} questions per passage "
        f"({int((size == 2).sum())} passages with two)"
    )
    gold = {lang: np.array([int(r["correct_answer_num"]) - 1 for r in rows[lang]]) for lang in LANGS}

    rng = np.random.default_rng(SEED)
    question_draws = rng.integers(0, n_questions, (N_BOOT, n_questions))
    passage_draws = rng.integers(0, n_passages, (N_BOOT, n_passages))
    drawn_questions = size[passage_draws].sum(1)

    out, checked, mismatched = [], 0, []
    for model_dir in sorted(p for p in args.results.iterdir() if p.is_dir()):
        for lang in LANGS:
            stored = json.loads((model_dir / f"gold_{lang}.json").read_text(encoding="utf-8"))
            if stored != gold[lang].tolist():
                raise SystemExit(f"{model_dir}/gold_{lang}.json does not match {FILES[lang]}")
        variants = sorted({p.stem.split("_", 1)[1] for p in model_dir.glob("tr_*.csv")})
        variants = [v for v in variants if (model_dir / f"en_{v}.csv").exists()]
        ok = {}
        for v in variants:
            ok[v] = {lang: correct(model_dir / f"{lang}_{v}.csv", gold[lang]) for lang in LANGS}
        pairs = [(v, "bf16") for v in variants if v != "bf16" and "bf16" in ok]
        english = {v: v.replace("-tr", "-en") for v in variants if "-tr" in v}
        pairs += [(v, e) for v, e in english.items() if e in ok]
        summary_path = model_dir / "ozet.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None
        for variant, base in pairs:
            diff = {lang: ok[variant][lang].astype(float) - ok[base][lang].astype(float) for lang in LANGS}
            diff["tr_minus_en"] = diff["tr"] - diff["en"]
            for text, d in diff.items():
                q_lo, q_hi = interval(d[question_draws].mean(1) * 100)
                totals = np.bincount(passage, weights=d, minlength=n_passages)
                p_lo, p_hi = interval(totals[passage_draws].sum(1) / drawn_questions * 100)
                if q_hi == q_lo:
                    raise SystemExit(f"{model_dir.name} {variant} - {base} {text}: zero-width interval")
                delta = float(d.mean() * 100)
                if summary is not None:
                    ref = published(summary, variant, base, text)
                    checked += 1
                    if ref["puan"] != delta or ref["ci95"] != [q_lo, q_hi]:
                        mismatched.append((model_dir.name, variant, base, text, ref, delta, q_lo, q_hi))
                out.append(
                    {
                        "model": model_dir.name,
                        "comparison": f"{variant} - {base}",
                        "text": text,
                        "delta_pp": delta,
                        "question_ci_low": q_lo,
                        "question_ci_high": q_hi,
                        "passage_ci_low": p_lo,
                        "passage_ci_high": p_hi,
                        "width_ratio": (p_hi - p_lo) / (q_hi - q_lo),
                        "question_ci_excludes_zero": excludes_zero(q_lo, q_hi),
                        "passage_ci_excludes_zero": excludes_zero(p_lo, p_hi),
                    }
                )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in out:
            writer.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in row.items()})

    ratios = [r["width_ratio"] for r in out]
    changed = [r for r in out if r["question_ci_excludes_zero"] != r["passage_ci_excludes_zero"]]
    print(f"seed {SEED}, {N_BOOT:,} replicates, numpy {np.__version__}; wrote {args.out}")
    same = checked - len(mismatched)
    print(f"question intervals and differences identical to ozet.json: {same}/{checked}")
    for m in mismatched:
        print("  differs:", m)
    print(
        f"{n_questions} questions, {n_passages} passages, {len(out)} comparisons; passage/question interval "
        f"width {min(ratios):.4f} to {max(ratios):.4f}; zero exclusion changed in {len(changed)} comparisons"
    )
    for r in changed:
        print("  changed:", r)
    return 1 if mismatched else 0


if __name__ == "__main__":
    raise SystemExit(main())
