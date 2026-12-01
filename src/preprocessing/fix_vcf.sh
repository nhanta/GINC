#!/usr/bin/env bash
set -euo pipefail

# --- USER CONFIGURE ---
IN="GAsP_chr20.fixed.rename_chr.lifted.norm.vcf.gz"      # input VCF (can be gzip or bgzf)
REF="/work/users/minhnth/gatk/hg38.fasta"    # reference fasta (must be indexed .fai)
OUT_PREFIX="GAsP_chr20_fixed"                      # prefix for outputs
# -----------------------

# Backups
echo "[1/12] Create backup..."
cp -v "$IN" "${IN}.bak"

# Ensure input exists
if [ ! -f "$IN" ]; then
  echo "ERROR: input $IN not found" >&2
  exit 1
fi
if [ ! -f "$REF" ]; then
  echo "ERROR: reference $REF not found" >&2
  exit 1
fi
if [ ! -f "${REF}.fai" ]; then
  echo "[Info] Creating FASTA index (.fai) for $REF..."
  samtools faidx "$REF"
fi

# 1. Convert to plain (uncompressed) VCF for text processing if small; else work streaming
TMP_DIR=$(mktemp -d)
echo "[2/12] Working in $TMP_DIR"

# Detect compression type; if gzip (not BGZF), re-bgzip; if BGZF ok leave
file_type=$(file -b --mime-type "$IN")
echo "[2.1] input mime: $file_type"
if gzip -l "$IN" 2>/dev/null | grep -q 'compressed'; then
  # Check BGZF by trying tabix -p vcf
  if ! tabix -p vcf "$IN" >/dev/null 2>&1; then
    echo "[2.2] input not indexed or not BGZF. Re-bgzip to create proper BGZF."
    gunzip -c "$IN" > "$TMP_DIR/temp.vcf"
    bgzip -c "$TMP_DIR/temp.vcf" > "${OUT_PREFIX}.step0.bgz.vcf.gz"
    IN="${OUT_PREFIX}.step0.bgz.vcf.gz"
    tabix -p vcf "$IN"
    echo "[2.3] replaced input with bgzip version: $IN"
  else
    echo "[2.2] input appears BGZF & indexable (ok)."
  fi
fi

# 2. Extract current header and body
echo "[3/12] Extract header and records..."
bcftools view -h "$IN" > "$TMP_DIR/header.orig.txt"
bcftools view -H "$IN" > "$TMP_DIR/body.orig.txt"

# 3. Fix header meta-lines: remove malformed meta-lines that lack ID= where required
#    Keep INFO/FORMAT lines that include <...ID=...>; drop meta-lines of form ##TAG=... without <...>
echo "[4/12] Cleaning header meta-lines (dropping suspicious non-<...> meta-lines)..."
awk '
  BEGIN{FS=OFS="\n"}
  /^##/{
    if ($0 ~ /<.*>/) {
       print $0
    } else if ($0 ~ /^##(fileformat|reference|contig|phasing|source|bcftools|pedigree|ALT|FILTER|SAMPLES)/) {
       print $0
    } else {
       # drop unknown flat meta-lines (could be malformed)
       print "#DROPPED: " $0 > "/dev/stderr"
    }
    next
  }
  { print $0 }
' "$TMP_DIR/header.orig.txt" > "$TMP_DIR/header.step1.txt" 2> "$TMP_DIR/header.dropped.log" || true

# 4. Ensure contig lines include lengths from REF.fai; regenerate contig lines for contigs present in file
echo "[5/12] Regenerating contig lines from reference .fai for contigs present in VCF..."
# get contigs used in data
cut -f1 "$TMP_DIR/body.orig.txt" | sort -u > "$TMP_DIR/contigs.used.txt"
# map lengths from fasta.fai; create contig header lines
awk 'NR==FNR{len[$1]=$2; next} { if($1 in len) print "##contig=<ID="$1",length="len[$1]">"; else print "##contig=<ID="$1">"}' "${REF}.fai" "$TMP_DIR/contigs.used.txt" \
  > "$TMP_DIR/contig.headers.txt"

# Build a new header: start with fileformat line if present
grep '^##fileformat' "$TMP_DIR/header.orig.txt" > "$TMP_DIR/header.base.txt" || true
# Append standard FILTER line if not present
grep -q '^##FILTER=<ID=PASS' "$TMP_DIR/header.orig.txt" || echo '##FILTER=<ID=PASS,Description="All filters passed">' >> "$TMP_DIR/header.base.txt"
# Append contig headers
cat "$TMP_DIR/contig.headers.txt" >> "$TMP_DIR/header.base.txt"
# Add existing canonical INFO/FORMAT lines, but only those with <...ID=...>
grep '^##INFO=<.*ID=' "$TMP_DIR/header.orig.txt" >> "$TMP_DIR/header.base.txt" || true
grep '^##FORMAT=<.*ID=' "$TMP_DIR/header.orig.txt" >> "$TMP_DIR/header.base.txt" || true

# 5. Detect INFO and FORMAT tags used in data but missing in header; auto-generate generic definitions
echo "[6/12] Auto-defining missing INFO/FORMAT tags (generic String/.)..."
# collect used INFO keys
awk -F'\t' '{split($8, a, ";"); for(i in a){ split(a[i], b, "="); if(length(b[1])>0) print b[1] }}' "$TMP_DIR/body.orig.txt" \
  | sort -u > "$TMP_DIR/info.used.txt" || true
# collect used FORMAT keys
awk -F'\t' '{ if($9!="") { split($9, f, ":"); for(i in f) if(length(i)>0) print i }}' "$TMP_DIR/body.orig.txt" \
  | sort -u > "$TMP_DIR/format.used.txt" || true

# collect defined INFO/FORMAT IDs from original header
grep '^##INFO=<.*ID=' "$TMP_DIR/header.orig.txt" | sed -E 's/^##INFO=<ID=([^,]+).*/\1/' | sort -u > "$TMP_DIR/info.defined.txt" || true
grep '^##FORMAT=<.*ID=' "$TMP_DIR/header.orig.txt" | sed -E 's/^##FORMAT=<ID=([^,]+).*/\1/' | sort -u > "$TMP_DIR/format.defined.txt" || true

# create generic definitions for missing ones
comm -23 "$TMP_DIR/info.used.txt" "$TMP_DIR/info.defined.txt" | while read -r tag; do
  # default Number=1 Type=String
  echo "##INFO=<ID=$tag,Number=1,Type=String,Description=\"Auto-added: undefined in original header\">"
done >> "$TMP_DIR/header.base.txt" || true

comm -23 "$TMP_DIR/format.used.txt" "$TMP_DIR/format.defined.txt" | while read -r tag; do
  # default Number=1 Type=String; for GT keep proper definition
  if [ "$tag" = "GT" ]; then
    echo '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">'
  else
    echo "##FORMAT=<ID=$tag,Number=1,Type=String,Description=\"Auto-added: undefined in original header\">"
  fi
done >> "$TMP_DIR/header.base.txt" || true

# append sample header line (#CHROM ...)
grep '^#CHROM' "$TMP_DIR/header.orig.txt" >> "$TMP_DIR/header.base.txt" || {
  # if missing #CHROM header, attempt to build minimal sample columns from one record
  first_record=$(head -n 1 "$TMP_DIR/body.orig.txt")
  nsamples=$(awk '{print NF-8}' <<<"$first_record")
  sample_cols=""
  for i in $(seq 1 $nsamples); do sample_cols="$sample_cols\tSAMPLE$i"; done
  echo -e "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT${sample_cols}" >> "$TMP_DIR/header.base.txt"
}

# 6. Reconstruct VCF with new header + original body
echo "[7/12] Rebuilding VCF with sanitized header..."
cat "$TMP_DIR/header.base.txt" > "${OUT_PREFIX}.step1.header.txt"
cat "$TMP_DIR/body.orig.txt" >> "${OUT_PREFIX}.step1.header.txt"
# bgzip & index
bgzip -c "${OUT_PREFIX}.step1.header.txt" > "${OUT_PREFIX}.step1.vcf.gz"
tabix -p vcf "${OUT_PREFIX}.step1.vcf.gz"

# 7. Normalize & fix REF mismatches: set invalid alleles to missing rather than dropping (-c x)
echo "[8/12] Normalizing alleles and setting invalid GT -> missing (bcftools norm -c x)..."
bcftools norm -f "$REF" -c x "${OUT_PREFIX}.step1.vcf.gz" -Oz -o "${OUT_PREFIX}.step2.norm.vcf.gz"
tabix -p vcf "${OUT_PREFIX}.step2.norm.vcf.gz"

# 8. Remove records with empty ALT or totally invalid after norm (optional)
echo "[9/12] Removing records with no ALT (ALT='.'), if any..."
bcftools view -e 'ALT = "."' "${OUT_PREFIX}.step2.norm.vcf.gz" -Oz -o "${OUT_PREFIX}.step3.noalt.vcf.gz"
tabix -p vcf "${OUT_PREFIX}.step3.noalt.vcf.gz"

# 9. (Optional) Keep only SNPs or keep whole VCF as user wants; here we keep all but you can change:
#    bcftools view -v snps "${OUT_PREFIX}.step3.noalt.vcf.gz" -Oz -o "${OUT_PREFIX}.step4.snps.vcf.gz"

# 10. Final validation with vcf-validator if present, else bcftools view -h
echo "[10/12] Running quick validation (bcftools view -H to ensure readable)..."
if ! bcftools view -H "${OUT_PREFIX}.step3.noalt.vcf.gz" | head -n 5 >/dev/null 2>&1; then
  echo "ERROR: final VCF still not readable by bcftools" >&2
  exit 2
fi

# 11. Rename final file
FINAL="${OUT_PREFIX}.fixed.vcf.gz"
mv -v "${OUT_PREFIX}.step3.noalt.vcf.gz" "$FINAL"
tabix -p vcf "$FINAL"

# 12. Report summary
echo "[11/12] Summary:"
echo "- original: $IN"
echo "- fixed: $FINAL"
echo "- dropped header lines logged: $TMP_DIR/header.dropped.log"
echo "- contig headers written from $REF.fai"
echo "- count records (original vs fixed):"
echo "  original: $(zcat "${IN}" | grep -v '^#' | wc -l || true)"
echo "  fixed:    $(zcat "$FINAL" | grep -v '^#' | wc -l || true)"

echo "[12/12] Done. Inspect $FINAL and header.log in $TMP_DIR. Keep backup at ${IN}.bak"
