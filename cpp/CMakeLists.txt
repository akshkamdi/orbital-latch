cmake_minimum_required(VERSION 3.16)
if(WIN32 AND CMAKE_GENERATOR MATCHES "MinGW|Unix|Ninja")
    set(CMAKE_EXE_LINKER_FLAGS_INIT "-static \"-specs=${CMAKE_CURRENT_SOURCE_DIR}/build/no_manifest.specs\"")
endif()
project(rpo_gnc_pil LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(rpo_gnc INTERFACE)
target_include_directories(rpo_gnc INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)

set(RPO_TARGETS test_pil_golden test_pil_golden_v2 pil_server)

add_executable(test_pil_golden test/test_pil_golden.cpp)
add_executable(test_pil_golden_v2 test/test_pil_golden_v2.cpp)
add_executable(pil_server src/pil_server.cpp)

foreach(tgt IN LISTS RPO_TARGETS)
    target_link_libraries(${tgt} PRIVATE rpo_gnc)
    target_compile_definitions(${tgt} PRIVATE EIGEN_NO_MALLOC)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(${tgt} PRIVATE -O2 -Wall -Wextra)
    endif()
    if(MINGW)
        target_link_options(${tgt} PRIVATE -static "-specs=${CMAKE_CURRENT_SOURCE_DIR}/build/no_manifest.specs")
    endif()
endforeach()

enable_testing()
add_test(
    NAME test_pil_golden
    COMMAND test_pil_golden test/golden_vectors
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)
add_test(
    NAME test_pil_golden_v2
    COMMAND test_pil_golden_v2 test/golden_vectors_v2
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)
