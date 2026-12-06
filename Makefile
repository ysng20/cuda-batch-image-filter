# Build file for batch_filter. Recipe lines start with '>' instead of a tab.
.RECIPEPREFIX := >

NVCC ?= nvcc
NVCC_FLAGS := -O2 --std c++17 -fmad=false -Wno-deprecated-gpu-targets
SRC_DIR := src
BIN_DIR := bin
TARGET := $(BIN_DIR)/batch_filter
SRCS := $(wildcard $(SRC_DIR)/*.cu) $(wildcard $(SRC_DIR)/*.cpp)
HDRS := $(wildcard $(SRC_DIR)/*.h)

.PHONY: all build data run clean

all: build

build: $(TARGET)

$(TARGET): $(SRCS) $(HDRS)
> @mkdir -p $(BIN_DIR)
> $(NVCC) $(NVCC_FLAGS) -I$(SRC_DIR) $(SRCS) -o $@

data:
> python3 scripts/get_data.py

run: build
> ./run.sh

clean:
> rm -rf $(BIN_DIR)
