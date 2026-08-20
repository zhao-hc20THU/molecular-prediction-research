.PHONY: test-admet check-beta-c check

test-admet:
	cd modules/admet && python3 -m pytest

check-beta-c:
	python3 modules/beta_c/scripts/summarize_results.py --check

check: test-admet check-beta-c
