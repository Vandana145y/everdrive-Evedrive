DATA ?= ./data
OUT ?= ./out

.PHONY: run

run:
	python run.py --data "$(DATA)" --out "$(OUT)"