HAJIMU ?= ../../../jp/nihongo
CXXFLAGS ?= -O2 -Wall -Wextra -std=c++17
TARGET := hajimu_nn.hjp
ifeq ($(shell uname -s),Darwin)
CXXFLAGS += -DACCELERATE_NEW_LAPACK
LDLIBS += -framework Accelerate
else
LDLIBS += -lopenblas
endif
.PHONY: all test
all: $(TARGET)
$(TARGET): plugin.cpp $(wildcard *.hpp *.h) Makefile
	$(CXX) $(CXXFLAGS) -I. -fPIC -shared plugin.cpp $(LDLIBS) -o $@
test: all
	python3 tests/regression.py "$(HAJIMU)"
