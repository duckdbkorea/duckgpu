cmake_minimum_required(VERSION 3.16)

set(TARGET_NAME duckgpu)
set(EXTENSION_NAME ${TARGET_NAME}_extension)
set(LOADABLE_EXTENSION_NAME ${TARGET_NAME}_loadable_extension)

project(${TARGET_NAME})

# 1. Termux / Linux / macOS 네이티브 Vulkan 탐지 (vcpkg 비의존)
find_package(Vulkan QUIET)
if(Vulkan_FOUND)
    set(DUCKGPU_VULKAN_INCLUDE_DIR ${Vulkan_INCLUDE_DIRS})
    set(DUCKGPU_VULKAN_LIBRARY Vulkan::Vulkan)
else()
    find_path(DUCKGPU_VULKAN_INCLUDE_DIR
        NAMES vulkan/vulkan.h
        HINTS "$ENV{PREFIX}/include" /usr/include /usr/local/include
        REQUIRED
    )
    find_library(DUCKGPU_VULKAN_LIBRARY
        NAMES vulkan
        HINTS "$ENV{PREFIX}/lib" /usr/lib /usr/local/lib
        REQUIRED
    )
endif()

find_package(Threads REQUIRED)
find_package(Python3 COMPONENTS Interpreter REQUIRED)

# 2. 11개 SPIR-V -> src/include/duckgpu_shaders.hpp 자동 임베딩 규칙
set(DUCKGPU_SHADER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
set(DUCKGPU_SHADER_HEADER "${CMAKE_CURRENT_SOURCE_DIR}/src/include/duckgpu_shaders.hpp")
set(DUCKGPU_SPV_FILES
    "${DUCKGPU_SHADER_DIR}/filter_sum_v3.spv"
    "${DUCKGPU_SHADER_DIR}/filter_sum_i32.spv"
    "${DUCKGPU_SHADER_DIR}/filter_sum_i64.spv"
    "${DUCKGPU_SHADER_DIR}/filter_sum_f64.spv"
    "${DUCKGPU_SHADER_DIR}/groupby_hash_v2.spv"
    "${DUCKGPU_SHADER_DIR}/radix_hist_v2.spv"
    "${DUCKGPU_SHADER_DIR}/radix_scan_v2.spv"
    "${DUCKGPU_SHADER_DIR}/radix_scatter_v2.spv"
    "${DUCKGPU_SHADER_DIR}/radix_agg_v4.spv"
    "${DUCKGPU_SHADER_DIR}/join_ht_clear.spv"
    "${DUCKGPU_SHADER_DIR}/join_direct_build.spv"
    "${DUCKGPU_SHADER_DIR}/join_direct_probe.spv"
    "${DUCKGPU_SHADER_DIR}/join_radix_build_v2.spv"
    "${DUCKGPU_SHADER_DIR}/join_radix_probe_v2.spv"
    "${DUCKGPU_SHADER_DIR}/radix_hist_w64.spv"
    "${DUCKGPU_SHADER_DIR}/radix_scan_w64.spv"
    "${DUCKGPU_SHADER_DIR}/radix_scatter_w64.spv"
    "${DUCKGPU_SHADER_DIR}/radix_agg_w64.spv"
    "${DUCKGPU_SHADER_DIR}/join_direct_build_w64.spv"
    "${DUCKGPU_SHADER_DIR}/join_direct_probe_w64.spv"
    "${DUCKGPU_SHADER_DIR}/join_radix_build_w64.spv"
    "${DUCKGPU_SHADER_DIR}/join_radix_probe_w64.spv"
)

add_custom_command(
    OUTPUT "${DUCKGPU_SHADER_HEADER}"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/spv_embed.py"
            --shaders-dir "${DUCKGPU_SHADER_DIR}"
            --output "${DUCKGPU_SHADER_HEADER}"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/spv_embed.py" ${DUCKGPU_SPV_FILES}
    COMMENT "Embedding 11 DuckGPU SPIR-V kernels into duckgpu_shaders.hpp"
    VERBATIM
)

# 3. DuckDB 2.0.1 정적 / 로드 가능 확장 타깃 구성
set(EXTENSION_SOURCES
    src/vulkan_context.cpp
    src/duckgpu_operators.cpp
    src/duckgpu_optimizer.cpp
    src/duckgpu_extension.cpp
    "${DUCKGPU_SHADER_HEADER}"
)

build_static_extension(${TARGET_NAME} ${EXTENSION_SOURCES})
build_loadable_extension(${TARGET_NAME} " " ${EXTENSION_SOURCES})

foreach(TGT ${EXTENSION_NAME} ${LOADABLE_EXTENSION_NAME})
    target_compile_features(${TGT} PRIVATE cxx_std_17)
    target_include_directories(${TGT} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/include"
        "${DUCKGPU_VULKAN_INCLUDE_DIR}"
    )
    target_link_libraries(${TGT} ${DUCKGPU_VULKAN_LIBRARY} Threads::Threads)
endforeach()

# Termux dlopen 시 libvulkan.so 경로 보장
if(DEFINED ENV{PREFIX})
    set_target_properties(${LOADABLE_EXTENSION_NAME} PROPERTIES
        BUILD_RPATH "$ENV{PREFIX}/lib"
        INSTALL_RPATH "$ENV{PREFIX}/lib"
    )
endif()

install(
    TARGETS ${EXTENSION_NAME}
    EXPORT "${DUCKDB_EXPORT_SET}"
    LIBRARY DESTINATION "${INSTALL_LIB_DIR}"
    ARCHIVE DESTINATION "${INSTALL_LIB_DIR}"
)

