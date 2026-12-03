"""GGUF model kartı için tablo: boyut (sizes.tsv) ve belge düzeyi KLD (belge-kld/<model>/<dil>_<varyant>.csv);
Türkçe imatrix'li varyantlar, yüklenen dosyaların kalibrasyon örneği (tohum 42).

Ortalama KL = ΣKL / Σtoken, aynı en olası token = Σayni_top1 / Σtoken; 562 FLORES+ belgesi, her belge
baştan sona.

Kullanım: uv run python projects/tr-quant/gguf_card_table.py MODEL_DİZİNİ
"""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).parent / "results"
VARIANTS = ["Q8_0", "Q6_K-tr", "Q5_K_M-tr", "Q4_K_M-tr", "IQ4_XS-tr", "IQ3_M-tr", "Q4_K_M-none"]


def doc_level(path: Path) -> tuple[float, float]:
    kl = top1 = tokens = 0.0
    with path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            kl += float(r["kl_toplam"])
            top1 += float(r["ayni_top1"])
            tokens += float(r["token"])
    return kl / tokens, 100 * top1 / tokens


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    name = sys.argv[1]
    sizes = {}
    for line in (ROOT / name / "sizes.tsv").read_text(encoding="utf-8").splitlines():
        f, size = line.split("\t")
        sizes[f.removesuffix(".gguf")] = int(size) / 1e9
    print("| File | Size (GB) | KLD vs BF16, Turkish | KLD vs BF16, English | Same top token, Turkish |")
    print("|---|---|---|---|---|")
    for v in VARIANTS:
        tr_kld, tr_top = doc_level(ROOT / "belge-kld" / name / f"tr_{v}.csv")
        en_kld, _ = doc_level(ROOT / "belge-kld" / name / f"en_{v}.csv")
        label = (
            f"{v}.gguf" if v != "Q4_K_M-none" else "Q4_K_M, no importance matrix (reference, not uploaded)"
        )
        print(f"| {label} | {sizes[v]:.2f} | {tr_kld:.4f} | {en_kld:.4f} | {tr_top:.1f}% |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
