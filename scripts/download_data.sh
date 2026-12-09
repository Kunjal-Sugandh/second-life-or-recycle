#!/bin/bash
# Download the NASA battery files B0005, B0006, B0007 and B0018 into data/raw/.
#
# The official NASA PCoE link is:
#   https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip
# In December 2026 it returned "403 Access Denied", so we try it first and
# fall back to a GitHub mirror of the original .mat files (XiuzeZhou/RUL).
# The mirrored files are the original NASA files (MATLAB v5, created Oct 2008).
set -e
cd "$(dirname "$0")/.."
mkdir -p data/raw
BATTERIES="B0005 B0006 B0007 B0018"

NASA_URL="https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip"
MIRROR_URL="https://raw.githubusercontent.com/XiuzeZhou/RUL/master/datasets/NASA"

echo "Trying the official NASA download ..."
if curl -sSfL -o data/raw/nasa_battery.zip "$NASA_URL"; then
    # The NASA zip contains more zips inside, so we unzip twice.
    unzip -o -q data/raw/nasa_battery.zip -d data/raw/nasa_tmp
    for inner in data/raw/nasa_tmp/*/*.zip data/raw/nasa_tmp/*.zip; do
        [ -f "$inner" ] && unzip -o -q "$inner" -d data/raw/nasa_tmp/inner
    done
    for b in $BATTERIES; do
        find data/raw/nasa_tmp -name "$b.mat" -exec cp {} data/raw/ \;
    done
    rm -rf data/raw/nasa_tmp data/raw/nasa_battery.zip
else
    echo "NASA link failed, using the GitHub mirror instead."
    rm -f data/raw/nasa_battery.zip
    for b in $BATTERIES; do
        curl -sSfL -o "data/raw/$b.mat" "$MIRROR_URL/$b.mat"
    done
fi

ls -lh data/raw/*.mat
