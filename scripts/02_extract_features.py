#!/usr/bin/env python3
"""
Phase 2: Memory-Efficient Genomic Feature Engineering & Clade Clustering
Builds two complementary feature matrices across QC-passed K. pneumoniae assemblies:
  1. Canonical 31-mer presence/absence matrix (captures chromosomal SNPs + accessory DNA)
  2. Pan-genome ORF protein-family presence/absence matrix (captures accessory gene content)
Also computes pairwise Jaccard genomic distances to assign clonal clade clusters
for leakage-free GroupKFold cross-validation in Phase 3.
"""

import argparse
from array import array
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from Bio import SeqIO
from Bio.Seq import Seq

STOP_CODONS = {"TAA", "TAG", "TGA"}
RC_TABLE = str.maketrans("ACGT", "TGCA")


def revcomp(seq: str) -> str:
    return seq.translate(RC_TABLE)[::-1]


def extract_genome_signatures(row_dict: dict, k: int = 31, min_orf_aa: int = 50) -> dict:
    """Extract compact 64-bit integer arrays of canonical k-mers and translated ORFs."""
    gid = row_dict["genome_id"]
    fasta_path = Path(row_dict["fasta_path"])

    kmer_set = set()
    orf_set = set()

    for record in SeqIO.parse(str(fasta_path), "fasta"):
        seq = str(record.seq).upper()
        n = len(seq)

        # 1. Deterministic 1/32 canonical 31-mer sketch (~165k k-mers/genome, <1.3 MB RAM)
        for i in range(n - k + 1):
            sub = seq[i : i + k]
            if "N" in sub:
                continue
            rc = revcomp(sub)
            canon = sub if sub < rc else rc
            h = int.from_bytes(hashlib.blake2b(canon.encode("ascii"), digest_size=8).digest(), "little")
            if (h & 31) == 0:
                kmer_set.add(h)

        # 2. Six-frame bacterial ORF extraction & protein-family signature hashing
        for strand_seq in (seq, revcomp(seq)):
            slen = len(strand_seq)
            for frame in range(3):
                start_idx = None
                for pos in range(frame, slen - 2, 3):
                    codon = strand_seq[pos : pos + 3]
                    if start_idx is None:
                        if codon == "ATG":
                            start_idx = pos
                    elif codon in STOP_CODONS:
                        nt_orf = strand_seq[start_idx : pos + 3]
                        if len(nt_orf) >= min_orf_aa * 3:
                            aa_seq = str(Seq(nt_orf).translate(table=11, to_stop=True))
                            sig = f"{len(aa_seq)//5}:{aa_seq[:12]}:{aa_seq[-12:]}"
                            oh = int.from_bytes(hashlib.blake2b(sig.encode("ascii"), digest_size=8).digest(), "little")
                            orf_set.add(oh)
                        start_idx = None

    # Pack into C-level uint64 arrays (8 bytes/item vs ~36 bytes/item for Python sets)
    kmer_arr = array("Q", sorted(kmer_set))
    orf_arr = array("Q", sorted(orf_set))
    return {"genome_id": gid, "kmers": kmer_arr, "orfs": orf_arr}


def build_filtered_sparse_matrix(
    genome_ids: list[str],
    feature_arrays: list[array],
    min_freq: float = 0.02,
    max_freq: float = 0.98,
    max_features: int = 25000,
) -> tuple[sparse.csr_matrix, list[str]]:
    """Filter features by population frequency (2% - 98%) and build a binary CSR matrix."""
    n_samples = len(genome_ids)
    min_count = max(3, int(np.ceil(min_freq * n_samples)))
    max_count = int(np.floor(max_freq * n_samples))

    counts = Counter()
    for farr in feature_arrays:
        counts.update(farr)

    valid = [(feat, cnt) for feat, cnt in counts.items() if min_count <= cnt <= max_count]
    valid.sort(key=lambda x: abs(x[1] - (n_samples / 2.0)))
    selected = [feat for feat, _ in valid[:max_features]]
    feat_to_col = {feat: idx for idx, feat in enumerate(selected)}

    rows, cols = [], []
    for r_idx, farr in enumerate(feature_arrays):
        for feat in farr:
            c_idx = feat_to_col.get(feat)
            if c_idx is not None:
                rows.append(r_idx)
                cols.append(c_idx)

    data = np.ones(len(rows), dtype=np.uint8)
    mat = sparse.csr_matrix((data, (rows, cols)), shape=(n_samples, len(selected)), dtype=np.uint8)
    feat_names = [f"feat_{f:016x}" for f in selected]
    return mat, feat_names


def main():
    parser = argparse.ArgumentParser(description="Extract 31-mer, ORF pan-genome, and clade clusters.")
    parser.add_argument("--metadata", type=Path, default=Path("data/metadata_ast.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/features"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--n-clades", type=int, default=25)
    args = parser.parse_args()

    df = pd.read_csv(args.metadata, dtype={"genome_id": str})
    print(f"[INFO] Extracting 31-mers & pan-genome ORFs for {len(df)} QC-passed genomes (workers={args.workers})...")

    records = df[["genome_id", "fasta_path"]].to_dict("records")
    results_map = {}

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(extract_genome_signatures, rec): rec["genome_id"] for rec in records}
        for idx, fut in enumerate(as_completed(futures), start=1):
            res = fut.result()
            results_map[res["genome_id"]] = res
            if idx % 50 == 0 or idx == len(records):
                print(f"  Progress: {idx}/{len(records)} genomes processed")

    ordered_gids = df["genome_id"].tolist()
    kmer_arrays = [results_map[g]["kmers"] for g in ordered_gids]
    orf_arrays = [results_map[g]["orfs"] for g in ordered_gids]

    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("[INFO] Filtering and saving 31-mer matrix...")
    X_kmer, kmer_names = build_filtered_sparse_matrix(ordered_gids, kmer_arrays, max_features=30000)
    sparse.save_npz(args.out_dir / "X_31mer.npz", X_kmer)
    pd.Series(kmer_names).to_csv(args.out_dir / "X_31mer_features.txt", index=False, header=False)
    print(f"  -> X_31mer shape: {X_kmer.shape}")
    del kmer_arrays

    print("[INFO] Filtering and saving ORF pan-genome matrix...")
    X_orf, orf_names = build_filtered_sparse_matrix(ordered_gids, orf_arrays, max_features=20000)
    sparse.save_npz(args.out_dir / "X_orf_pangenome.npz", X_orf)
    pd.Series(orf_names).to_csv(args.out_dir / "X_orf_features.txt", index=False, header=False)
    print(f"  -> X_orf_pangenome shape: {X_orf.shape}")
    del orf_arrays

    print("[INFO] Computing Jaccard genomic distances & phylogenetic clade clusters...")
    dense_orf = X_orf.toarray().astype(bool)
    dist_vec = pdist(dense_orf, metric="jaccard")
    Z = linkage(dist_vec, method="average")
    clades = fcluster(Z, t=args.n_clades, criterion="maxclust")

    clade_df = pd.DataFrame({"genome_id": ordered_gids, "clade_cluster": clades})
    clade_df.to_csv(args.out_dir / "clade_clusters.csv", index=False)
    print(
        f"[SUCCESS] Assigned {len(ordered_gids)} genomes into "
        f"{clade_df['clade_cluster'].nunique()} clade clusters -> {args.out_dir / 'clade_clusters.csv'}"
    )


if __name__ == "__main__":
    main()