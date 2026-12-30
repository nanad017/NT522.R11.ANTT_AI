#!/usr/bin/env bash
# Xuất mọi report/diagrams/*.drawio thành PNG (nhúng XML, sửa lại được trong draw.io).
set -euo pipefail
cd "$(dirname "$0")/../diagrams"
for f in *.drawio; do
  drawio -x -f png -e -s 2 -b 20 -o "${f%.drawio}.drawio.png" "$f" >/dev/null 2>&1 || \
  drawio --disable-gpu -x -f png -e -s 2 -b 20 -o "${f%.drawio}.drawio.png" "$f"
done
ls -1 *.png
