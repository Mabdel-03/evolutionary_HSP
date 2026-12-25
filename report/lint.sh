#!/usr/bin/env bash
# Style and integrity checks on the compiled report. Exit 1 on any failure.
set -uo pipefail
cd "$(dirname "$0")"
fail=0
say_fail() { echo "LINT FAIL: $1" >&2; fail=1; }

# 1. No em dashes anywhere: sources, generated files, bibliography output, PDF text.
if grep -rnP '\x{2014}|---|\\textemdash' report.tex sections figures refs.bib generated report.bbl 2>/dev/null | grep -v '^Binary'; then
  say_fail "em dash in source/generated/bbl"
fi
if pdftotext report.pdf - 2>/dev/null | grep -nP '\x{2014}'; then
  say_fail "em dash in PDF text"
fi

# 2. Unresolved references / citations / TeX errors.
if grep -E "Warning: (Reference|Citation) .* undefined|There were undefined|multiply defined|Label\(s\) may have changed" report.log; then
  say_fail "unresolved or duplicate references"
fi
if grep -E "^! " report.log; then
  say_fail "TeX error in log"
fi

# 3. Overfull boxes wider than 15pt.
bad=$(grep -oE "Overfull \\\\hbox \([0-9.]+pt" report.log | grep -oE "[0-9.]+pt" | awk -F'pt' '$1>15{c++} END{print c+0}')
echo "overfull hboxes > 15pt: $bad"
[ "$bad" -eq 0 ] || say_fail "overfull hbox exceeds 15pt"

# 4. Main-text page budget and total page count.
# The budget was 8 to 12 for v1, which covered one sweep. v2 adds the Dale's law sweep
# (spec section 59) as a second pre-registered experiment: a methods subsection, a results
# subsection and one table in the main text, with its remaining tables in the appendix.
# The ceiling was raised to 15 for that, deliberately and once; it is not a knob to turn
# whenever a section grows. Anything past 15 should move to the appendix instead.
MAIN_MIN=8; MAIN_MAX=15
main=$(grep -oE "MAINTEXTPAGES=[0-9]+" report.log | tail -1 | cut -d= -f2)
echo "main-text pages: ${main:-?} (budget ${MAIN_MIN} to ${MAIN_MAX})"
if [ -z "${main:-}" ] || [ "$main" -lt "$MAIN_MIN" ] || [ "$main" -gt "$MAIN_MAX" ]; then
  say_fail "main text must be ${MAIN_MIN} to ${MAIN_MAX} pages (got ${main:-none})"
fi
pdfinfo report.pdf | awk '/^Pages/'

# 5. Results section must carry numbers via macros, not literals.
if grep -nE '[0-9]+\.[0-9]+ ?(pp|\\%|%)' sections/03-results.tex; then
  say_fail "literal numeral in Results (use \\num macros)"
fi

# 6. Informational: pgfplots / font warnings.
grep -E "pgfplots Warning|Missing character|Font shape" report.log | head -20 || true

exit $fail
