.PHONY: verify clean

verify:
	./verify.sh

clean:
	rm -rf .venv-audit /tmp/wbb_*.log
