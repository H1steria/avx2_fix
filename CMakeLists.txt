cmake_minimum_required(VERSION 3.15)
project(avx2_fix CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Fetch and build Zydis statically for Windows x64
include(FetchContent)
set(ZYDIS_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(ZYDIS_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
add_subdirectory(zydis)

# Build the Windows DLL
add_library(avx2_fix SHARED
    dllmain.cpp
)

# Prevent 'lib' prefix (outputs avx2_fix.dll instead of libavx2_fix.dll)
set_target_properties(avx2_fix PROPERTIES PREFIX "")

# Link Zydis and statically link MinGW C++ runtime so no extra DLLs are needed
target_link_libraries(avx2_fix PRIVATE Zydis)
target_link_options(avx2_fix PRIVATE -static -static-libgcc -static-libstdc++)
