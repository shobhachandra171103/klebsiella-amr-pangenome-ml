#!/usr/bin/env python3
"""
Phase 0/1 Helper: Automated BV-BRC Dataset Downloader
Queries the public BV-BRC Data API for Klebsiella pneumoniae genomes with confirmed
Resistant/Susceptible AST phenotypes for Ciprofloxacin and Meropenem, and downloads
their FASTA assemblies into data/genomes/.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import pandas as pd
import requests

API_BASE = "https://www.bv-brc.org/api"
HEADERS = {"Accept": "application/json"}


def fetch_amr_records(antibiotic: str, phenotype: str, limit: int = 200) -> list[dict]:
    """Fetch genome_id and AST phenotype rows from BV-BRC genome_amr endpoint."""
    query = (
        f"eq(taxon_id,573)&eq(antibiotic,{antibiotic})"
        f"&eq(resistant_phenotype,{phenotype})&limit({limit})"
    )
    url = f"{API_BASE}/genome_amr/?{query}"
    resp = requests.get(url, headers=HEADERS, timeout=60)
    resp.raise_for_status()
    return resp.json()


def download_fasta(genome_id: str, out_dir: Path) -> bool:
    """Download assembled contigs FASTA for a single BV-BRC genome_id."""
    out_file = out_dir / f"{genome_id}.fna"
    if out_file.exists() and out_file.stat().st_size > 100000:
        return True

    url = f"{API_BASE}/genome_sequence/?eq(genome_id,{genome_id})&limit(1000)"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=60)
        resp.raise_for_status()
        contigs = resp.json()
        if not contigs:
            return False

        with open(out_file, "w") as fh:
            for idx, c in enumerate(contigs, start=1):
                seq = c.get("sequence", "").strip()
                if not seq:
                    continue
                acc = c.get("accession") or f"{genome_id}_contig_{idx}"
                fh.write(f">{acc}\n{seq}\n")
        return out_file.exists() and out_file.stat().st_size > 100000
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser(description="Download balanced K. pneumoniae AST dataset from BV-BRC.")
    parser.add_argument("--per-class", type=int, default=120, help="Target genomes per R/S class per antibiotic")
    parser.add_argument("--out-csv", type=Path, default=Path("data/raw_bvbrc_ast.csv"))
    parser.add_argument("--genomes-dir", type=Path, default=Path("data/genomes"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    records = []
    for abx in ["ciprofloxacin", "meropenem"]:
        for pheno in ["Resistant", "Susceptible"]:
            print(f"[INFO] Querying BV-BRC: {abx} ({pheno})...")
            rows = fetch_amr_records(abx, pheno, limit=args.per_class * 2)
            seen = set()
            count = 0
            for r in rows:
                gid = str(r.get("genome_id", "")).strip()
                if gid and gid not in seen:
                    seen.add(gid)
                    records.append({"genome_id": gid, "antibiotic": abx, "phenotype": pheno})
                    count += 1
                    if count >= args.per_class:
                        break

    raw_df = pd.DataFrame(records)
    pivoted = (
        raw_df.pivot_table(index="genome_id", columns="antibiotic", values="phenotype", aggfunc="first")
        .reset_index()
    )
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    pivoted.to_csv(args.out_csv, index=False)
    print(f"[INFO] Saved {len(pivoted)} unique candidate genomes to {args.out_csv}")

    args.genomes_dir.mkdir(parents=True, exist_ok=True)
    gids = pivoted["genome_id"].tolist()
    print(f"[INFO] Downloading FASTA assemblies into {args.genomes_dir} ({args.workers} threads)...")

    ok = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_fasta, gid, args.genomes_dir): gid for gid in gids}
        for i, fut in enumerate(as_completed(futures), start=1):
            if fut.result():
                ok += 1
            if i % 50 == 0 or i == len(gids):
                print(f"  Progress: {i}/{len(gids)} checked ({ok} FASTA downloaded)")

    print(f"[SUCCESS] Finished downloading {ok} assemblies.")


if __name__ == "__main__":
    main()