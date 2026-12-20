CC ?= cc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic
CPPFLAGS += -Iinclude
LDLIBS += -lm
ifeq ($(shell uname -s),Darwin)
CPPFLAGS += -DACCELERATE_NEW_LAPACK
LDLIBS += -framework Accelerate
endif
.PHONY: all test clean build verify-build
products = build/test build/bench build/cpu_bench build/allocation.o build/test_allocation build/oracle
all: build/test build/bench build/cpu_bench
verify-build:
	@test ! -L build || exit 2
	@for file in $(products); do test ! -L "$$file" || exit 2; done
build: verify-build
	mkdir -p build
build/test: src/thinmatmul.c tests/test.c include/thinmatmul.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) src/thinmatmul.c tests/test.c $(LDLIBS) -o $@
build/bench: src/thinmatmul.c bench/bench.c include/thinmatmul.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) src/thinmatmul.c bench/bench.c $(LDLIBS) -o $@
build/cpu_bench: src/thinmatmul.c bench/cpu_bench.c include/thinmatmul.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) src/thinmatmul.c bench/cpu_bench.c $(LDLIBS) -o $@
build/test_allocation: src/thinmatmul.c tests/test_allocation.c include/thinmatmul.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) -Dmalloc=tm_test_malloc -c src/thinmatmul.c -o build/allocation.o
	$(CC) $(CPPFLAGS) $(CFLAGS) build/allocation.o tests/test_allocation.c $(LDLIBS) -o $@
build/oracle: bench/mlx_oracle.c | build
	$(CC) $(CFLAGS) -ffp-contract=off -DMLX_ORACLE_SELFTEST $< -lm -o $@
test: build/test build/test_allocation build/oracle
	./build/test
	./build/test_allocation
	./build/oracle
clean: verify-build
	rm -f $(products)
