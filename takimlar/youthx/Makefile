CC ?= cc
CFLAGS ?= -O2 -Wall -Wextra -Werror -std=c11

build/camera: src/camera.c
	mkdir -p build
	$(CC) $(CFLAGS) -o $@ $<

.PHONY: camera test
camera: build/camera

test:
	PYTHONPATH=src python3 -m unittest discover -s tests
