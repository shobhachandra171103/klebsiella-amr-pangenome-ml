#!/usr/bin/env python3
"""
Phase 1: Assembly Quality Control & AST Phenotype Standardization
Filters Klebsiella pneumoniae genome assemblies (FASTA) and standardizes
binary antimicrobial susceptibility testing (AST) labels (Resistant=1, Susceptible=0).
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from Bio import SeqIO


def compute_assembly_stats(fasta_path: Path) -> dict:
    """Calculate contig count, total length, N50, GC%, and ambiguous N% for a FASTA file."""
    lengths = []
    gc_count = 0
    n_count = 0

    for record in SeqIO.parse(str(fasta_path), "fasta"):
        seq_str = str(record.seq).upper()
        seq_len = len(seq_str)
        if seq_len == 0:
            continue
        lengths.append(seq_len)
        gc_count += seq_str.count("G") + seq_str.count("C")
        n_count += seq_str.count("N")

    if not lengths:
        return {
            "contig_count": 0,
            "genome_length": 0,
            "n50": 0,
            "gc_percent": 0.0,
            "ambiguous_n_percent": 100.0,
        }

    lengths_sorted = sorted(lengths, reverse=True)
    total_len = sum(lengths_sorted)
    half_len = total_len / 2.0

    cum_len = 0
    n50 = 0
    for length in lengths_sorted:
        cum_len += length
        if cum_len >= half_len:
            n50 = length
            break

    return {
        "contig_count": len(lengths_sorted),
        "genome_length": total_len,
        "n50": n50,
        "gc_percent": round((gc_count / total_len) * 100.0, 3),
        "ambiguous_n_percent": round((n_count / total_len) * 100.0, 4),
    }


def standardize_ast_label(val) -> float:
    """Map Resistant -> 1, Susceptible -> 0; drop Intermediate/missing as NaN."""
    if pd.isna(val):
        return np.nan
    s = str(val).strip().lower()
    if s in {"resistant", "r", "1", "1.0", "non-susceptible"}:
        return 1.0
    if s in {"susceptible", "s", "0", "0.0"}:
        return 0.0
    return np.nan


def main():
    parser = argparse.ArgumentParser(description="QC genome assemblies and clean BV-BRC AST metadata.")
    parser.add_argument("--metadata", type=Path, default=Path("data/raw_bvbrc_ast.csv"))
    parser.add_argument("--genomes-dir", type=Path, default=Path("data/genomes"))
    parser.add_argument("--out-csv", type=Path, default=Path("data/metadata_ast.csv"))
    parser.add_argument("--max-contigs", type=int, default=300)
    parser.add_argument("--min-n50", type=int, default=20000)
    parser.add_argument("--min-len", type=int, default=5000000)
    parser.add_argument("--max-len", type=int, default=6200000)
    parser.add_argument("--max-n-pct", type=float, default=1.0)
    args = parser.parse_args()

    if not args.metadata.exists():
        raise FileNotFoundError(f"Input metadata file not found: {args.metadata}")

    df = pd.read_csv(args.metadata, dtype={"genome_id": str})
    print(f"[INFO] Loaded {len(df)} metadata rows from {args.metadata}")

    antibiotics = [col for col in ["ciprofloxacin", "meropenem", "ceftriaxone"] if col in df.columns]
    if not antibiotics:
        raise ValueError("Metadata must contain at least one column: ciprofloxacin, meropenem, or ceftriaxone.")

    for abx in antibiotics:
        df[abx] = df[abx].apply(standardize_ast_label)

    df = df.dropna(subset=antibiotics, how="all").drop_duplicates(subset=["genome_id"]).copy()
    print(f"[INFO] {len(df)} unique genomes have at least one valid R/S phenotype")

    qc_records = []
    for gid in df["genome_id"]:
        candidates = [
            args.genomes_dir / f"{gid}.fna",
            args.genomes_dir / f"{gid}.fasta",
            args.genomes_dir / f"{gid}.fa",
        ]
        fasta_file = next((p for p in candidates if p.exists()), None)
        if fasta_file is None:
            qc_records.append({"genome_id": gid, "fasta_found": False})
            continue

        stats = compute_assembly_stats(fasta_file)
        stats["genome_id"] = gid
        stats["fasta_found"] = True
        stats["fasta_path"] = str(fasta_file)
        qc_records.append(stats)

    qc_df = pd.DataFrame(qc_records)
    merged = df.merge(qc_df, on="genome_id", how="inner")
    merged = merged[merged["fasta_found"]].copy()

    passed = merged[
        (merged["contig_count"] <= args.max_contigs)
        & (merged["n50"] >= args.min_n50)
        & (merged["genome_length"].between(args.min_len, args.max_len))
        & (merged["ambiguous_n_percent"] <= args.max_n_pct)
    ].copy()

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    passed.to_csv(args.out_csv, index=False)

    print(f"[SUCCESS] {len(passed)} / {len(merged)} genomes passed assembly QC -> saved to {args.out_csv}")
    for abx in antibiotics:
        counts = passed[abx].value_counts(dropna=True).to_dict()
        print(f"  - {abx.capitalize()}: Resistant (1) = {int(counts.get(1.0, 0))}, Susceptible (0) = {int(counts.get(0.0, 0))}")


if __name__ == "__main__":
    main()