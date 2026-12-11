#!/bin/bash
# B0.3: Norman et al. 2019 (GEO GSE133344), the *filtered* cell-barcode matrix.
set -uo pipefail
DEST="$1"
BASE="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE133nnn/GSE133344/suppl"
FILES=(GSE133344_filtered_barcodes.tsv.gz GSE133344_filtered_genes.tsv.gz
        GSE133344_filtered_cell_identities.csv.gz GSE133344_filtered_matrix.mtx.gz)
cd "$DEST" || exit 1
for f in "${FILES[@]}"; do
  echo "[$(date +%H:%M:%S)] $f"
  curl -sS --fail --retry 5 --retry-delay 5 -C - -o "$f" "$BASE/$f" || { echo "FAILED $f"; exit 1; }
done
echo "[$(date +%H:%M:%S)] all downloads finished"
shasum -a 256 "${FILES[@]}" > SHA256SUMS
ls -l
echo "NORMAN-DOWNLOAD-OK"
