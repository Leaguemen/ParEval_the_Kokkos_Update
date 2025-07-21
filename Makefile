# Makefile for ParEval auto-compile
# カテゴリ/問題名/番号 で make できるようにし、a.out をそのディレクトリに出力

# ルートディレクトリ
ROOT := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))

# drivers ディレクトリへの相対パス
DRIVERS := $(ROOT)../../../drivers/cpp

# カテゴリと問題名のリストを自動取得
CATEGORIES := dense_la fft geometry graph histogram reduce scan search sort sparse_la stencil transform

# 各カテゴリ/問題名のリストを自動取得（000000, 000001などの番号も対応）
PROBLEMS = $(foreach cat,$(CATEGORIES),$(wildcard $(cat)/*))

# ターゲットパターン
.PHONY: all
all:
	@echo "使い方: make カテゴリ名/問題名"

# コンパイラとフラグ
CC := mpicxx
CXXFLAGS := -std=c++17 -O3 -DDRIVER_PROBLEM_SIZE="(1<<3)"
INCFLAGS := -I$(DRIVERS) -I$(DRIVERS)/models -I$(DRIVERS)/benchmarks -I$(ROOT) -fopenmp
LIBS := -DUSE_MPI

# ワイルドカードパターンルール
.PRECIOUS: %/a.out
%/a.out: %/generated_code.hpp
	@echo "コンパイル: $@"
	$(CC) $(CXXFLAGS) \
		$(INCFLAGS) -I$(DRIVERS)/benchmarks/$(dir $*) -I$(*D) -I$(@D) $(LIBS) \
		$(DRIVERS)/models/mpi-driver.o $(*D)/cpu.cc \
		-o $@

# make カテゴリ/問題名/番号 で a.out をビルド
%: %/a.out
	@echo "$@ build complete." 