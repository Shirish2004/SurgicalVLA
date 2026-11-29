#!/usr/bin/env bash
# RSS 2027 Stage-1 checks on the built PDF: page budget (5 content + 1 references), embedded
# non-Type-3 fonts, no page numbers or draft marks, anonymity strings, no URLs, empty author metadata,
# and every cited key present in refs_verified.csv.
#   bash paper/check_submission.sh paper/build/paper.pdf
set -u
PDF=${1:-paper/build/paper.pdf}
DIR=$(cd "$(dirname "$0")" && pwd)
fail=0
bad() { echo "FAIL: $1"; fail=1; }
ok() { echo "ok:   $1"; }
[ -f "$PDF" ] || { echo "FAIL: $PDF not found"; exit 1; }

pages=$(pdfinfo "$PDF" | awk '/^Pages:/ {print $2}')
[ "$pages" -le 6 ] && ok "$pages pages (<= 6)" || bad "$pages pages (> 6)"

python3 - "$PDF" "$pages" <<'EOF' || fail=1
import re, subprocess, sys
pdf, n = sys.argv[1], int(sys.argv[2])
text = [subprocess.run(["pdftotext", "-layout", "-f", str(p), "-l", str(p), pdf, "-"], capture_output=True, text=True).stdout
        for p in range(1, n + 1)]
ref = next((i + 1 for i, t in enumerate(text) if re.search(r"^\s*R\s*E\s*F\s*E\s*R\s*E\s*N\s*C\s*E\s*S\s*$", t, re.M | re.I)), None)
status = 0
if ref is None:
    print("FAIL: no References heading found"); status = 1
else:
    before = re.split(r"^\s*R\s*E\s*F\s*E\s*R\s*E\s*N\s*C\s*E\s*S\s*$", text[ref - 1], maxsplit=1, flags=re.M | re.I)[0]
    content_last = ref if before.strip() else ref - 1
    if content_last > 5:
        print(f"FAIL: content runs to page {content_last} (> 5)"); status = 1
    else:
        print(f"ok:   content ends on page {content_last}, references start on page {ref}")
    if n - ref + (0 if before.strip() else 1) > 1 and n > content_last + 1:
        print(f"FAIL: references span pages {ref}-{n} beyond one page after the content"); status = 1
for i, t in enumerate(text):
    lines = [l for l in t.splitlines() if l.strip()]
    if lines and re.fullmatch(r"\s*\d{1,2}\s*", lines[-1]):
        print(f"FAIL: page {i + 1} ends with a page number"); status = 1
alltext = "\n".join(text)
for s in ("Shirish", "IISER", "github", "huggingface", "wandb", "building-text", "/media/", "Shirish24", "draft", "PENDING"):
    if s.lower() in alltext.lower():
        print(f"FAIL: forbidden string {s!r} in the text"); status = 1
if re.search(r"https?://|www\.|\b[a-z0-9-]+\.(com|org|io|ai|net)/", alltext, re.I):
    print("FAIL: URL in the text"); status = 1
if not status:
    print("ok:   no page numbers, draft marks, forbidden strings or URLs in the text")
sys.exit(status)
EOF

fonts=$(pdffonts "$PDF" | tail -n +3)
if echo "$fonts" | grep -q "Type 3"; then bad "Type 3 fonts present"; else ok "no Type 3 fonts"; fi
if echo "$fonts" | awk '{ if ($(NF-4) != "yes") exit 1 }'; then ok "all fonts embedded"; else bad "non-embedded fonts"; fi

author=$(pdfinfo "$PDF" | awk -F': *' '/^Author:/ {print $2}')
[ -z "$author" ] && ok "PDF author metadata empty" || bad "PDF author metadata: $author"
if exiftool -a "$PDF" | grep -iqE "Shirish|IISER|huggingface|wandb|/media/"; then bad "identifying metadata (exiftool)"; else ok "metadata clean (exiftool)"; fi
if grep -aqE "/URI *\(" "$PDF"; then bad "link annotation to a URL"; else ok "no URL link annotations"; fi

cited=$(grep -ohE '\\cite[pt]?\*?\{[^}]+\}' "$DIR"/*.tex | sed -E 's/.*\{([^}]+)\}/\1/' | tr ',' '\n' | tr -d ' ' | sort -u)
missing=""
for k in $cited; do grep -q "^$k," "$DIR/refs_verified.csv" || missing="$missing $k"; done
[ -z "$missing" ] && ok "every cited key is in refs_verified.csv" || bad "unverified citations:$missing"

[ "$fail" -eq 0 ] && echo "ALL CHECKS PASSED" || echo "CHECKS FAILED"
exit "$fail"
