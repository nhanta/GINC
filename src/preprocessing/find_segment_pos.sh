#!/bin/bash
# ==============================================================================
# Script: find_segment_pos.sh
# Purpose: Xác định vị trí bắt đầu và kết thúc (dựa trên SNP thực tế)
#          của các đoạn dài X kb nằm trong một đoạn gen lớn từ file VCF.
# Requirements: bcftools
# ==============================================================================

if [ "$#" -lt 3 ]; then
    echo "=============================================================================="
    echo " Lỗi: Thiếu tham số!"
    echo " Cách dùng: $0 <input.vcf.gz> <region> <length_kb>"
    echo " Ví dụ    : $0 imputed_data.vcf.gz chr6:25726062-35470781 20"
    echo "=============================================================================="
    exit 1
fi

INPUT_VCF=$1
REGION=$2
LENGTH_KB=$3

# Cắt chuỗi region (Ví dụ: chr6:25726062-35470781)
CHR=$(echo "$REGION" | cut -d: -f1)
COORD=$(echo "$REGION" | cut -d: -f2)
START_POS=$(echo "$COORD" | cut -d- -f1)
END_POS=$(echo "$COORD" | cut -d- -f2)

# Đổi kb -> bp
LENGTH_B=$((LENGTH_KB * 1000))

echo "[INFO] Đang xử lý file: $INPUT_VCF"
echo "       - Vùng gen tổng: $CHR:$START_POS-$END_POS"
echo "       - Kích thước   : $LENGTH_KB kb ($LENGTH_B bp) mỗi đoạn"
echo "--------------------------------------------------------------------------------------"
echo -e "Đoạn\tVùng_Dự_Kiến(Khung)\t\tSNP_Bắt_Đầu\tSNP_Kết_Thúc\tSố_lượng_SNPs"
echo "--------------------------------------------------------------------------------------"

CHUNK_IDX=1
CURR_START=$START_POS

while [ "$CURR_START" -le "$END_POS" ]; do
    CURR_END=$((CURR_START + LENGTH_B - 1))

    # Điểm block cuối cùng không được vượt quá độ dài END_POS ban đầu
    if [ "$CURR_END" -gt "$END_POS" ]; then
        CURR_END=$END_POS
    fi

    # Dùng bcftools truy vấn toàn bộ tọa độ (POS) các SNP rơi vào khoảng cửa sổ này
    # Dùng 2>/dev/null để ẩn các warning nếu VCF không index hoặc báo lỗi lặt vặt
    POSITIONS=$(bcftools query -r "$CHR:$CURR_START-$CURR_END" -f '%POS\n' "$INPUT_VCF" 2>/dev/null)

    if [ -z "$POSITIONS" ]; then
        # Nếu đoạn này không tìm thấy bất kỳ SNP nào
        echo -e "${CHUNK_IDX}\t${CHR}:${CURR_START}-${CURR_END}\tN/A\t\tN/A\t\t0"
    else
        # Nếu có SNP, tính tổng số SNP, SNP đầu tiên (nhỏ nhất) và SNP cuối cùng (lớn nhất)
        NUM_SNPS=$(echo "$POSITIONS" | wc -l)
        ACTUAL_START=$(echo "$POSITIONS" | head -n 1)
        ACTUAL_END=$(echo "$POSITIONS" | tail -n 1)

        echo -e "${CHUNK_IDX}\t${CHR}:${CURR_START}-${CURR_END}\t${ACTUAL_START}\t${ACTUAL_END}\t${NUM_SNPS}"
    fi

    # Nhảy sang đoạn tiếp theo
    CURR_START=$((CURR_END + 1))
    ((CHUNK_IDX++))
done

echo "--------------------------------------------------------------------------------------"
echo "Hoàn thành!"
