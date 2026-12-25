#!/bin/bash
# IndexNow ping. Usage: scripts/indexnow.sh [--dry-run] <urls-file>   (one https://itohi.com/... URL per line)
# Run by whoever pushes, AFTER the deploy is green and the key file and every URL answer 200.
set -eu
KEY=8263b6c435322c75dbb5d138969856dc
DRY=0; [ "${1:-}" = "--dry-run" ] && { DRY=1; shift; }
F=${1:?usage: indexnow.sh [--dry-run] <urls-file>}
BODY=$(python3 - "$F" "$KEY" <<'PY'
import json,sys
urls=[l.strip() for l in open(sys.argv[1]) if l.strip()]
print(json.dumps({"host":"itohi.com","key":sys.argv[2],"keyLocation":"https://itohi.com/"+sys.argv[2]+".txt","urlList":urls}))
PY
)
if [ $DRY = 1 ]; then echo "$BODY"; exit 0; fi
curl -s -o /dev/null -w "%{http_code}\n" -X POST https://api.indexnow.org/indexnow -H "Content-Type: application/json; charset=utf-8" -d "$BODY"
