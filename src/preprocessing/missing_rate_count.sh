bcftools query -f '[[%GT\t]]\n' ../data/HGDP/preprocessing/sub_target.vcf.gz | awk '
{
    total += NF; 
    for (i=1; i<=NF; i++) if ($i ~ /\./) missing++
} 
END {print "Missing Rate:", missing/total}'
