CXX ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -DEIGEN_NO_MALLOC
INCLUDES = -Iinclude -Ithird_party

ifeq ($(OS),Windows_NT)
EXE_EXT := .exe
MKDIR_BUILD := if not exist build mkdir build
WIN_LDFLAGS := -static -specs=build/no_manifest.specs
RM_BIN := cmd /c "del /q build\test_pil_golden.exe build\test_pil_golden_v2.exe build\pil_server.exe 2>nul || exit 0"
RUN_TEST_1 := build\test_pil_golden.exe test/golden_vectors
RUN_TEST_2 := build\test_pil_golden_v2.exe test/golden_vectors_v2
else
EXE_EXT :=
MKDIR_BUILD := mkdir -p build
WIN_LDFLAGS :=
RM_BIN := rm -f build/test_pil_golden build/test_pil_golden_v2 build/pil_server
RUN_TEST_1 := ./build/test_pil_golden test/golden_vectors
RUN_TEST_2 := ./build/test_pil_golden_v2 test/golden_vectors_v2
endif

HEADERS = include/rpo/ekf9.hpp include/rpo/attitude.hpp include/rpo/mekf15.hpp include/rpo/guidance.hpp

all: build/test_pil_golden$(EXE_EXT) build/test_pil_golden_v2$(EXE_EXT) build/pil_server$(EXE_EXT)

build/test_pil_golden$(EXE_EXT): test/test_pil_golden.cpp include/rpo/ekf9.hpp
	@$(MKDIR_BUILD)
	$(CXX) $(CXXFLAGS) $(INCLUDES) test/test_pil_golden.cpp -o $@ $(WIN_LDFLAGS)

build/test_pil_golden_v2$(EXE_EXT): test/test_pil_golden_v2.cpp $(HEADERS)
	@$(MKDIR_BUILD)
	$(CXX) $(CXXFLAGS) $(INCLUDES) test/test_pil_golden_v2.cpp -o $@ $(WIN_LDFLAGS)

build/pil_server$(EXE_EXT): src/pil_server.cpp $(HEADERS)
	@$(MKDIR_BUILD)
	$(CXX) $(CXXFLAGS) $(INCLUDES) src/pil_server.cpp -o $@ $(WIN_LDFLAGS)

test: all
	$(RUN_TEST_1)
	$(RUN_TEST_2)

clean:
	$(RM_BIN)

.PHONY: all test clean
