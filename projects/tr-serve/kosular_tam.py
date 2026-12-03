"""16-17 Kasım takip ölçümlerinin koşu başına özeti, altı oturumun hepsiyle; sütunlar kosular.csv ile aynı.

Kullanım (repo kökünden): uv run python projects/tr-serve/kosular_tam.py --out ÇIKTI.csv
Girdi: projects/tr-serve/results/takip-2026-11-17/kosu/<oturum>/<dizin>/<dil>_c<eşzamanlılık>_r<tekrar>.json
(vllm bench serve çıktısı, istek başına listeler atılmış). kume, ölçüm makinesindeki sonuç kökünün adı
(results-<oturum>). kosular.csv'yi yazan kopyalama adımı yalnız takip, takip-tek ve takip-istemci
oturumlarını almıştı; satır biçimi ve sırası onunla aynı: oturum, dizin, dosya adı.
"""

import argparse
import csv
import json
import re
from pathlib import Path

KOSU = Path("projects/tr-serve/results/takip-2026-11-17/kosu")
OTURUMLAR = ("takip", "takip-tek", "takip-istemci", "takip-ek", "takip-ek2", "takip-ek3")
ALANLAR = (
    "completed",
    "failed",
    "output_throughput",
    "request_throughput",
    "median_ttft_ms",
    "p99_ttft_ms",
    "median_tpot_ms",
    "p99_tpot_ms",
    "total_input_tokens",
    "total_output_tokens",
    "request_rate",
)
KOSU_ADI = re.compile(r"^(.+)_c(\d+)_r(\d+)\.json$")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kosu", type=Path, default=KOSU)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    satirlar, sayim, bos = [], {}, 0
    for oturum in OTURUMLAR:
        kok = a.kosu / oturum
        if not kok.is_dir():
            raise SystemExit(f"{kok} yok; repo kökünden çalıştırın")
        for f in sorted(kok.rglob("*.json"), key=lambda p: p.relative_to(kok).parts):
            if f.name == "ortam.json":
                continue
            m = KOSU_ADI.match(f.name)
            if m is None:
                raise SystemExit(f"koşu dosyası adı tanınmadı: {f}")
            d = json.loads(f.read_text(encoding="utf-8"))
            bos += sum(k not in d for k in ALANLAR)
            satir = [f"results-{oturum}", f.parent.name, m[1], m[2], m[3]]
            satirlar.append(satir + [d.get(k, "") for k in ALANLAR])
            sayim[oturum] = sayim.get(oturum, 0) + 1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["kume", "dizin", "dil", "eszamanli", "tekrar", *ALANLAR])
        w.writerows(satirlar)
    print(f"{len(satirlar)} koşu, boş hücre {bos}: " + ", ".join(f"{k} {v}" for k, v in sayim.items()))
    print(f"yazıldı: {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
