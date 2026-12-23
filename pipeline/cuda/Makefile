CC ?= cc
NVCC ?= nvcc
TOOLS ?= /usr/local/bin
CPU_ARCH ?= native
ifeq ($(shell uname -m),x86_64)
ARCH_FLAGS = -march=$(CPU_ARCH)
else
ARCH_FLAGS = -mcpu=$(CPU_ARCH)
endif
CFLAGS = -std=c11 -O2 $(ARCH_FLAGS) -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror -pthread -D_GNU_SOURCE
LDLIBS = -lcurl -lz -lm -pthread
CUDA_ARCH ?= native
NVFLAGS = -O2 -fmad=false -prec-div=true -prec-sqrt=true -ftz=false -std=c++17 -arch=$(CUDA_ARCH) -Xcompiler -ffp-contract=off
NVFLAGS_FOLD = -O3 -fmad=false -prec-div=true -prec-sqrt=true -ftz=false -std=c++17 -arch=$(CUDA_ARCH) -Xcompiler -ffp-contract=off

SOURCES = $(filter-out src/gpu_stub.c,$(wildcard src/*.c))
OBJECTS = $(patsubst src/%.c,build/%.o,$(SOURCES))
HAVE_NVCC := $(shell command -v $(NVCC) 2>/dev/null)
ifeq ($(shell uname),Darwin)
LINT_FLAGS = -isysroot $(shell xcrun --show-sdk-path) -I/opt/homebrew/include
endif

ifeq ($(HAVE_NVCC),)
GPU_OBJECTS = build/gpu_stub.o
LINK = $(CC)
GPU_LIBS =
else
CUDA_HOME ?= $(abspath $(dir $(HAVE_NVCC))/..)
GPU_OBJECTS = build/gpu_fold.o build/gpu_whiten.o
LINK = $(CC)
GPU_LIBS = -L$(CUDA_HOME)/lib64 -lcudart -lstdc++ -Wl,-rpath,$(CUDA_HOME)/lib64
endif

all: build/survey build/compare

build/%.o: src/%.c src/*.h | build
	$(CC) $(CFLAGS) -c $< -o $@

build/gpu_fold.o: src/gpu_fold.cu src/*.h | build
	$(NVCC) $(NVFLAGS_FOLD) -c $< -o $@

build/%.o: src/%.cu src/*.h | build
	$(NVCC) $(NVFLAGS) -c $< -o $@

build/survey: $(OBJECTS) $(GPU_OBJECTS)
	$(LINK) $^ -o $@ $(LDLIBS) $(GPU_LIBS)

build/compare: ../../tools/compare.c build/json.o build/kx.o build/npz.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDLIBS)

build:
	mkdir -p build

lint:
	$(TOOLS)/clang-format --dry-run --Werror src/*.c src/*.h src/*.cu
	$(TOOLS)/clang-tidy --quiet src/*.c -- $(CFLAGS) $(LINT_FLAGS)

format:
	$(TOOLS)/clang-format -i src/*.c src/*.h src/*.cu

clean:
	rm -rf build

.PHONY: all lint format clean
