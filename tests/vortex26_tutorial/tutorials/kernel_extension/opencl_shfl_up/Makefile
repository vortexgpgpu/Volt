# Tutorial 7.1 (PoCL): copied to <vortex build>/tests/opencl/shfl_up by run.sh and run with ci/blackbox.sh
ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := shfl_up
SRC_DIR := $(CURDIR)
SRCS := $(SRC_DIR)/main.cc
KERNEL_SRCS := kernel.cl

OPTS ?= -n 1024 -l 64 -w 32

include ../common.mk
