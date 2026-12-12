CC ?= gcc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -fPIC
LDFLAGS ?= -shared -lm -pthread

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
	LIB = native/libcoastlabel.dylib
else
	LIB = native/libcoastlabel.so
endif

all: $(LIB)

$(LIB): native/coast_label.c native/coast_label.h
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ native/coast_label.c

test: $(LIB)
	python3 -I tests/test_harbor.py

check: $(LIB)
	PYTHONPATH=$(CURDIR) python3 -m harbor.cli check

benchmark: $(LIB)
	PYTHONPATH=$(CURDIR) python3 -m harbor.cli benchmark

suite: $(LIB)
	PYTHONPATH=$(CURDIR) python3 -m harbor.cli gen-suite out/suite --svg

clean:
	rm -f native/libcoastlabel.so native/libcoastlabel.dylib

.PHONY: all clean test check benchmark suite
