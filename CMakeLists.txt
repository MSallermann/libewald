cmake_minimum_required(VERSION 3.18)
project(libewald VERSION 0.1.0 LANGUAGES C CXX)

# Keep the loader's compatibility boundary in sync with the public C records.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/include/libewald/c/api.h")
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/include/libewald/c/api.h"
    LIBEWALD_ABI_DEFINE REGEX "^#define EW_ABI_VERSION [0-9]+u$")
string(REGEX REPLACE ".*EW_ABI_VERSION ([0-9]+)u" "\\1"
    LIBEWALD_ABI_VERSION "${LIBEWALD_ABI_DEFINE}")
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/compiler-includes.txt"
    "${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES}")

option(LIBEWALD_BUILD_PYTHON "Build Python bindings" OFF)
option(LIBEWALD_BUILD_C_API
    "Build the core C ABI shared library" OFF)
option(LIBEWALD_BUILD_C_API_KERNELS
    "Build optional built-in kernel extensions for the C ABI" ON)
option(LIBEWALD_BUILD_C_API_SCALAR "Build Coulomb and Yukawa C API extensions" ON)
option(LIBEWALD_BUILD_C_API_CARTESIAN "Build Cartesian multipole C API extension" OFF)
option(LIBEWALD_BUILD_C_API_SYMMETRIC "Build symmetric Cartesian multipole C API extension" ON)
option(LIBEWALD_BUILD_C_API_TESSERAL "Build tesseral multipole C API extension" ON)
option(LIBEWALD_BUILD_C_API_CPU_FLOAT32
    "Compile float32 implementations for the CPU C API extensions" OFF)
option(LIBEWALD_BUILD_C_API_CPU_FLOAT64
    "Compile float64 implementations for the CPU C API extensions" ON)
option(LIBEWALD_BUILD_C_API_CUDA_FLOAT32
    "Compile float32 implementations for the CUDA C API extensions" ON)
option(LIBEWALD_BUILD_C_API_CUDA_FLOAT64
    "Compile float64 implementations for the CUDA C API extensions" OFF)
option(LIBEWALD_BUILD_DOCS "Build the API documentation" OFF)
option(LIBEWALD_BUILD_BENCHMARKS "Build C++ performance benchmarks" OFF)
option(LIBEWALD_BUILD_SIMD_BENCHMARK
    "Build the optional Highway kernel and interpolation SIMD benchmarks" OFF)
option(LIBEWALD_ENABLE_HIGHWAY "Enable optional Highway SIMD kernels" OFF)
option(LIBEWALD_BUILD_EXAMPLES "Build C++ usage examples" OFF)
option(LIBEWALD_BUILD_HIGH_RANK_TESTS
    "Build the opt-in rank-3 and rank-4 multipole representation tests" OFF)
option(LIBEWALD_ENABLE_OPENMP "Enable the OpenMP execution backend" ON)
option(LIBEWALD_ENABLE_FFTW "Enable the FFTW particle-mesh backend" ON)
option(LIBEWALD_ENABLE_CUDA "Enable CUDA direct and particle-mesh Ewald evaluation" OFF)
option(LIBEWALD_ENABLE_HIP "Enable HIP direct and particle-mesh Ewald evaluation" OFF)
option(LIBEWALD_ENABLE_CUDA_C_API
    "Compile the CUDA built-in kernels for the C and Python APIs (slow to compile)" OFF)
if(LIBEWALD_BUILD_PYTHON AND NOT LIBEWALD_BUILD_C_API)
    message(FATAL_ERROR
        "LIBEWALD_BUILD_PYTHON requires LIBEWALD_BUILD_C_API=ON")
endif()
if(LIBEWALD_ENABLE_CUDA_C_API AND NOT LIBEWALD_BUILD_C_API)
    message(FATAL_ERROR
        "LIBEWALD_ENABLE_CUDA_C_API requires LIBEWALD_BUILD_C_API=ON")
endif()
if(LIBEWALD_ENABLE_CUDA_C_API AND NOT LIBEWALD_ENABLE_CUDA)
    message(FATAL_ERROR
        "LIBEWALD_ENABLE_CUDA_C_API requires LIBEWALD_ENABLE_CUDA=ON")
endif()
set(LIBEWALD_MAX_BUILTIN_MULTIPOLE_ORDER 4 CACHE STRING
    "Maximum source rank compiled into the built-in multipole extensions")
if(NOT LIBEWALD_MAX_BUILTIN_MULTIPOLE_ORDER MATCHES "^[0-9]+$")
    message(FATAL_ERROR "LIBEWALD_MAX_BUILTIN_MULTIPOLE_ORDER must be a nonnegative integer")
endif()
set(LIBEWALD_MAX_BUILTIN_DERIVATIVE_ORDER 1 CACHE STRING
    "Maximum spatial derivative order compiled into the built-in multipole extensions")
if(NOT LIBEWALD_MAX_BUILTIN_DERIVATIVE_ORDER MATCHES "^[0-9]+$")
    message(FATAL_ERROR "LIBEWALD_MAX_BUILTIN_DERIVATIVE_ORDER must be a nonnegative integer")
endif()
if(LIBEWALD_BUILD_C_API AND LIBEWALD_BUILD_C_API_KERNELS AND
   NOT LIBEWALD_BUILD_C_API_CPU_FLOAT32 AND NOT LIBEWALD_BUILD_C_API_CPU_FLOAT64)
    message(FATAL_ERROR "At least one CPU C API precision must be enabled")
endif()
if(LIBEWALD_BUILD_C_API AND LIBEWALD_BUILD_C_API_KERNELS AND LIBEWALD_ENABLE_CUDA_C_API AND
   NOT LIBEWALD_BUILD_C_API_CUDA_FLOAT32 AND NOT LIBEWALD_BUILD_C_API_CUDA_FLOAT64)
    message(FATAL_ERROR "At least one CUDA C API precision must be enabled")
endif()
include(CTest)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

add_library(ewald src/libewald.cpp)
add_library(libewald::ewald ALIAS ewald)
target_compile_features(ewald PUBLIC cxx_std_20)
target_include_directories(ewald PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
set_target_properties(ewald PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(LIBEWALD_ENABLE_HIGHWAY)
    find_package(hwy 1.3 CONFIG QUIET)
    if(NOT hwy_FOUND)
        message(STATUS "Highway >= 1.3 not found; using FetchContent for Highway 1.3.0")
        include(FetchContent)
        # Keep contrib headers and install rules for downstream SIMD consumers.
        set(HWY_ENABLE_CONTRIB ON CACHE BOOL "Include Highway contrib headers")
        set(HWY_ENABLE_INSTALL ON CACHE BOOL "Install Highway")
        set(HWY_ENABLE_TESTS OFF CACHE BOOL "Build Highway tests")
        set(HWY_ENABLE_EXAMPLES OFF CACHE BOOL "Build Highway examples")
        FetchContent_Declare(hwy
            GIT_REPOSITORY https://github.com/google/highway.git
            GIT_TAG 1.3.0
            GIT_SHALLOW TRUE)
        FetchContent_MakeAvailable(hwy)
        # Highway 1.3 only adds its namespace when exporting installed targets.
        if(NOT TARGET hwy::hwy)
            add_library(hwy::hwy ALIAS hwy)
        endif()
    endif()
    add_library(ewald_simd INTERFACE)
    add_library(libewald::simd ALIAS ewald_simd)
    set_target_properties(ewald_simd PROPERTIES EXPORT_NAME simd)
    target_link_libraries(ewald_simd INTERFACE libewald::ewald hwy::hwy)
endif()

if(LIBEWALD_ENABLE_CUDA)
    enable_language(CUDA)
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.0)
        message(FATAL_ERROR "libewald CUDA support requires CUDA 12 or newer for C++20")
    endif()
    find_package(CUDAToolkit 12 REQUIRED)
    add_library(ewald_cuda INTERFACE)
    add_library(libewald::cuda ALIAS ewald_cuda)
    set_target_properties(ewald_cuda PROPERTIES EXPORT_NAME cuda)
    target_link_libraries(ewald_cuda INTERFACE libewald::ewald CUDA::cudart CUDA::cufft)
    target_compile_features(ewald_cuda INTERFACE cuda_std_20)
    # std::array's constexpr indexing/storage API is shared with device code.
    target_compile_options(ewald_cuda INTERFACE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;--extended-lambda;--diag-suppress=186>)
endif()

if(LIBEWALD_ENABLE_HIP)
    if(CMAKE_VERSION VERSION_LESS 3.21)
        message(FATAL_ERROR "libewald HIP support requires CMake 3.21 or newer")
    endif()
    enable_language(HIP)
    find_package(hip CONFIG REQUIRED)
    find_package(hipfft CONFIG REQUIRED)
    find_package(hipcub CONFIG REQUIRED)
    add_library(ewald_hip INTERFACE)
    add_library(libewald::hip ALIAS ewald_hip)
    set_target_properties(ewald_hip PROPERTIES EXPORT_NAME hip)
    target_link_libraries(ewald_hip INTERFACE libewald::ewald hip::host hip::hipfft hip::hipcub)
    if(CMAKE_HIP_COMPILER_ID STREQUAL "NVIDIA")
        if(CMAKE_HIP_COMPILER_VERSION VERSION_LESS 12.0)
            message(FATAL_ERROR "HIP on NVIDIA requires CUDA 12 or newer")
        endif()
        target_compile_options(ewald_hip INTERFACE
            $<$<COMPILE_LANGUAGE:HIP>:--expt-relaxed-constexpr;--extended-lambda;--diag-suppress=186>)
    endif()
    if(CMAKE_VERSION VERSION_LESS 3.30)
        # HIP compile-feature propagation was added only in CMake 3.30.
        target_compile_options(ewald_hip INTERFACE "$<$<COMPILE_LANGUAGE:HIP>:-std=c++20>")
    else()
        target_compile_features(ewald_hip INTERFACE hip_std_20)
    endif()
endif()

if(LIBEWALD_ENABLE_FFTW)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(FFTW3 REQUIRED IMPORTED_TARGET fftw3)
    pkg_check_modules(FFTW3F REQUIRED IMPORTED_TARGET fftw3f)
    if(LIBEWALD_ENABLE_OPENMP)
        find_library(FFTW3_OMP_LIBRARY NAMES fftw3_omp HINTS ${FFTW3_LIBRARY_DIRS})
        find_library(FFTW3F_OMP_LIBRARY NAMES fftw3f_omp HINTS ${FFTW3F_LIBRARY_DIRS})
        if(NOT FFTW3_OMP_LIBRARY OR NOT FFTW3F_OMP_LIBRARY)
            message(FATAL_ERROR
                "OpenMP FFTW requires libfftw3_omp and libfftw3f_omp")
        endif()
        set(LIBEWALD_FFTW_THREAD_LIBRARIES ${FFTW3_OMP_LIBRARY} ${FFTW3F_OMP_LIBRARY})
    else()
        find_package(Threads REQUIRED)
        find_library(FFTW3_THREADS_LIBRARY
            NAMES fftw3_threads
            HINTS ${FFTW3_LIBRARY_DIRS})
        find_library(FFTW3F_THREADS_LIBRARY
            NAMES fftw3f_threads
            HINTS ${FFTW3F_LIBRARY_DIRS})
        if(NOT FFTW3_THREADS_LIBRARY OR NOT FFTW3F_THREADS_LIBRARY)
            message(FATAL_ERROR
                "LIBEWALD_ENABLE_FFTW requires both FFTW pthreads libraries (libfftw3_threads, libfftw3f_threads)")
        endif()
        set(LIBEWALD_FFTW_THREAD_LIBRARIES
            ${FFTW3_THREADS_LIBRARY} ${FFTW3F_THREADS_LIBRARY} Threads::Threads)
    endif()
    target_sources(ewald PRIVATE src/backends/fftw.cpp)
    target_link_libraries(ewald PUBLIC PkgConfig::FFTW3 PkgConfig::FFTW3F
        ${LIBEWALD_FFTW_THREAD_LIBRARIES})
    target_compile_definitions(ewald PUBLIC LIBEWALD_HAS_FFTW=1)
endif()

if(LIBEWALD_ENABLE_OPENMP)
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    target_link_libraries(ewald PUBLIC OpenMP::OpenMP_CXX)
    if(LIBEWALD_ENABLE_HIP)
        # Host-side OpenMP reference workflows may also appear in HIP TUs.
        separate_arguments(LIBEWALD_HIP_OPENMP_FLAGS NATIVE_COMMAND "${OpenMP_CXX_FLAGS}")
        foreach(flag IN LISTS LIBEWALD_HIP_OPENMP_FLAGS)
            if(CMAKE_HIP_COMPILER_ID STREQUAL "NVIDIA")
                target_compile_options(ewald_hip INTERFACE "$<$<COMPILE_LANGUAGE:HIP>:-Xcompiler=${flag}>")
            else()
                target_compile_options(ewald_hip INTERFACE "$<$<COMPILE_LANGUAGE:HIP>:${flag}>")
            endif()
        endforeach()
    endif()
    if(LIBEWALD_ENABLE_CUDA)
        # OpenMP::OpenMP_CXX only supplies flags to C++ translation units.
        # Forward them to nvcc's host compiler as well, so OpenMPExecutor in
        # a .cu caller does not silently select its serial fallback.
        separate_arguments(LIBEWALD_OPENMP_HOST_FLAGS NATIVE_COMMAND "${OpenMP_CXX_FLAGS}")
        foreach(flag IN LISTS LIBEWALD_OPENMP_HOST_FLAGS)
            target_compile_options(ewald_cuda INTERFACE
                "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${flag}>")
        endforeach()
    endif()
endif()

if(LIBEWALD_BUILD_C_API)
    # The C ABI uses the same prepared evaluator as C++ callers.
    add_library(ewald_c SHARED
        src/c_api/api.cpp
        src/c_api/cpu.cpp
    )
    add_library(libewald::c_api ALIAS ewald_c)
    set_target_properties(ewald_c PROPERTIES
        EXPORT_NAME c_api
        POSITION_INDEPENDENT_CODE ON
        VERSION ${LIBEWALD_ABI_VERSION}.${PROJECT_VERSION_MINOR}.${PROJECT_VERSION_PATCH}
        SOVERSION ${LIBEWALD_ABI_VERSION})
    target_link_libraries(ewald_c PRIVATE libewald::ewald)
    target_compile_definitions(ewald_c PRIVATE
        LIBEWALD_MAX_BUILTIN_MULTIPOLE_ORDER=${LIBEWALD_MAX_BUILTIN_MULTIPOLE_ORDER}
        LIBEWALD_MAX_BUILTIN_DERIVATIVE_ORDER=${LIBEWALD_MAX_BUILTIN_DERIVATIVE_ORDER})
    target_include_directories(ewald_c PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
    if(LIBEWALD_ENABLE_CUDA_C_API)
        # Built-in CUDA kernels belong to their optional extension libraries.
        # The core contains only the generic executor, FFT and plan bridge.
        target_sources(ewald_c PRIVATE src/c_api/cuda.cu)
        target_compile_definitions(ewald_c PRIVATE LIBEWALD_C_API_CUDA=1)
        target_link_libraries(ewald_c PRIVATE libewald::cuda)
    endif()

    if(LIBEWALD_BUILD_C_API_KERNELS)
        set(LIBEWALD_C_API_EXTENSION_TARGETS)
        function(add_libewald_c_extension target)
            add_library(${target} SHARED ${ARGN})
            add_library(libewald::${target} ALIAS ${target})
            target_link_libraries(${target} PRIVATE libewald::c_api libewald::ewald)
            target_include_directories(${target} PUBLIC
                $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
            target_compile_definitions(${target} PRIVATE
                LIBEWALD_MAX_BUILTIN_MULTIPOLE_ORDER=${LIBEWALD_MAX_BUILTIN_MULTIPOLE_ORDER}
                LIBEWALD_MAX_BUILTIN_DERIVATIVE_ORDER=${LIBEWALD_MAX_BUILTIN_DERIVATIVE_ORDER}
                LIBEWALD_C_API_CPU_FLOAT32=$<BOOL:${LIBEWALD_BUILD_C_API_CPU_FLOAT32}>
                LIBEWALD_C_API_CPU_FLOAT64=$<BOOL:${LIBEWALD_BUILD_C_API_CPU_FLOAT64}>
                LIBEWALD_C_API_CUDA_FLOAT32=$<BOOL:${LIBEWALD_BUILD_C_API_CUDA_FLOAT32}>
                LIBEWALD_C_API_CUDA_FLOAT64=$<BOOL:${LIBEWALD_BUILD_C_API_CUDA_FLOAT64}>)
            set_target_properties(${target} PROPERTIES
                POSITION_INDEPENDENT_CODE ON
                VERSION ${LIBEWALD_ABI_VERSION}.${PROJECT_VERSION_MINOR}.${PROJECT_VERSION_PATCH}
                SOVERSION ${LIBEWALD_ABI_VERSION}
                INSTALL_RPATH "$ORIGIN")
            if(LIBEWALD_ENABLE_CUDA_C_API)
                target_compile_definitions(${target} PRIVATE LIBEWALD_C_API_CUDA=1)
                target_link_libraries(${target} PRIVATE libewald::cuda)
            endif()
            set(LIBEWALD_C_API_EXTENSION_TARGETS
                ${LIBEWALD_C_API_EXTENSION_TARGETS} ${target} PARENT_SCOPE)
        endfunction()

        if(LIBEWALD_BUILD_C_API_SCALAR)
            add_libewald_c_extension(ewald_kernel_scalar
                src/c_api/kernel_scalar.cpp
                src/c_api/cpu_kernel_scalar.cpp)
            if(LIBEWALD_ENABLE_CUDA_C_API)
                target_sources(ewald_kernel_scalar PRIVATE src/c_api/cuda_kernel_scalar.cu)
            endif()
        endif()
        if(LIBEWALD_BUILD_C_API_CARTESIAN)
            add_libewald_c_extension(ewald_kernel_cartesian
                src/c_api/kernel_cartesian.cpp
                src/c_api/cpu_kernel_cartesian.cpp)
            if(LIBEWALD_ENABLE_CUDA_C_API)
                target_sources(ewald_kernel_cartesian PRIVATE src/c_api/cuda_kernel_cartesian.cu)
            endif()
        endif()
        if(LIBEWALD_BUILD_C_API_SYMMETRIC)
            add_libewald_c_extension(ewald_kernel_symmetric
                src/c_api/kernel_symmetric.cpp
                src/c_api/cpu_kernel_symmetric.cpp)
            if(LIBEWALD_ENABLE_CUDA_C_API)
                target_sources(ewald_kernel_symmetric PRIVATE src/c_api/cuda_kernel_symmetric.cu)
            endif()
        endif()
        if(LIBEWALD_BUILD_C_API_TESSERAL)
            add_libewald_c_extension(ewald_kernel_tesseral
                src/c_api/kernel_tesseral.cpp
                src/c_api/cpu_kernel_tesseral.cpp)
            if(LIBEWALD_ENABLE_CUDA_C_API)
                target_sources(ewald_kernel_tesseral PRIVATE src/c_api/cuda_kernel_tesseral.cu)
            endif()
        endif()
        if(LIBEWALD_BUILD_C_API_CARTESIAN OR LIBEWALD_BUILD_C_API_SYMMETRIC OR
           LIBEWALD_BUILD_C_API_TESSERAL)
            add_libewald_c_extension(ewald_kernel_multipole_support
                src/c_api/kernel_multipole_context.cpp)
        endif()
        function(link_libewald_c_extensions target)
            foreach(extension IN LISTS LIBEWALD_C_API_EXTENSION_TARGETS)
                target_link_libraries(${target} PRIVATE libewald::${extension})
            endforeach()
        endfunction()
    endif()
endif()

if(LIBEWALD_BUILD_DOCS)
    find_package(Doxygen REQUIRED)
    find_package(Python REQUIRED COMPONENTS Interpreter)

    execute_process(
        COMMAND "${Python_EXECUTABLE}" -c "import breathe, sphinx"
        RESULT_VARIABLE LIBEWALD_DOCS_IMPORT_RESULT
        ERROR_QUIET
    )
    if(NOT LIBEWALD_DOCS_IMPORT_RESULT EQUAL 0)
        message(FATAL_ERROR
            "Building documentation requires Sphinx and Breathe. "
            "Install them with: python -m pip install -e '.[docs]'"
        )
    endif()

    set(DOXYGEN_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/doxygen")
    set(DOXYGEN_XML_DIRECTORY "${DOXYGEN_OUTPUT_DIRECTORY}/xml")
    configure_file(docs/Doxyfile.in "${CMAKE_CURRENT_BINARY_DIR}/Doxyfile" @ONLY)
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/docs")
    configure_file(docs/conf.py.in "${CMAKE_CURRENT_BINARY_DIR}/docs/conf.py" @ONLY)

    add_custom_target(doxygen-xml
        COMMAND "${DOXYGEN_EXECUTABLE}" "${CMAKE_CURRENT_BINARY_DIR}/Doxyfile"
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        COMMENT "Generating Doxygen XML"
        VERBATIM
    )

    add_custom_target(docs
        COMMAND "${Python_EXECUTABLE}" -m sphinx
            -W
            --keep-going
            -b html
            -c "${CMAKE_CURRENT_BINARY_DIR}/docs"
            "${CMAKE_CURRENT_SOURCE_DIR}/docs"
            "${CMAKE_CURRENT_BINARY_DIR}/html"
        DEPENDS doxygen-xml
        COMMENT "Generating Sphinx documentation"
        VERBATIM
    )
endif()

if(LIBEWALD_BUILD_PYTHON)
    find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(_core bindings/module.cpp)
    target_compile_features(_core PRIVATE cxx_std_20)
    target_link_libraries(_core PRIVATE libewald::c_api)
    if(LIBEWALD_BUILD_C_API_KERNELS)
        foreach(extension IN LISTS LIBEWALD_C_API_EXTENSION_TARGETS)
            target_link_libraries(_core PRIVATE libewald::${extension})
        endforeach()
    endif()
    foreach(extension_name SCALAR CARTESIAN SYMMETRIC TESSERAL)
        set(extension_enabled 0)
        if(LIBEWALD_BUILD_C_API_KERNELS AND LIBEWALD_BUILD_C_API_${extension_name})
            set(extension_enabled 1)
        endif()
        target_compile_definitions(_core PRIVATE
            LIBEWALD_PYTHON_HAS_${extension_name}=${extension_enabled})
    endforeach()
    # The wheel carries the C library next to the extension.
    set_target_properties(_core PROPERTIES INSTALL_RPATH "$ORIGIN")
    install(TARGETS _core ewald_c ${LIBEWALD_C_API_EXTENSION_TARGETS}
        LIBRARY DESTINATION libewald RUNTIME DESTINATION libewald)
endif()

if(LIBEWALD_BUILD_SIMD_BENCHMARK)
    if(NOT LIBEWALD_ENABLE_HIGHWAY)
        message(FATAL_ERROR "SIMD benchmarks require LIBEWALD_ENABLE_HIGHWAY=ON")
    endif()
    if(LIBEWALD_ENABLE_FFTW)
        add_executable(benchmark_interpolation_pme_simd benchmark/benchmark_interpolation_pme_simd.cpp)
        target_link_libraries(benchmark_interpolation_pme_simd PRIVATE libewald::simd)
        add_executable(benchmark_complete_pme_simd benchmark/benchmark_complete_pme_simd.cpp)
        target_link_libraries(benchmark_complete_pme_simd PRIVATE libewald::simd)
        add_executable(benchmark_charge_pme_simd benchmark/benchmark_charge_pme_simd.cpp)
        target_link_libraries(benchmark_charge_pme_simd PRIVATE libewald::simd)
    endif()
    add_executable(benchmark_interpolation_simd benchmark/benchmark_interpolation_simd.cpp)
    target_link_libraries(benchmark_interpolation_simd PRIVATE libewald::simd)
    add_executable(benchmark_reciprocal_simd benchmark/benchmark_reciprocal_simd.cpp)
    target_link_libraries(benchmark_reciprocal_simd PRIVATE libewald::simd)
    add_executable(benchmark_real_space_simd benchmark/benchmark_real_space_simd.cpp)
    target_link_libraries(benchmark_real_space_simd PRIVATE libewald::simd)
    add_executable(benchmark_real_space_multipoles_simd benchmark/benchmark_real_space_multipoles_simd.cpp)
    target_link_libraries(benchmark_real_space_multipoles_simd PRIVATE libewald::simd)
    foreach(SIMD_RANK RANGE 0 5)
        add_library(benchmark_simd_rank_${SIMD_RANK} OBJECT benchmark/real_space_simd/multipoles_rank.cpp)
        target_compile_definitions(benchmark_simd_rank_${SIMD_RANK} PRIVATE LIBEWALD_SIMD_RANK=${SIMD_RANK})
        target_link_libraries(benchmark_simd_rank_${SIMD_RANK} PRIVATE libewald::simd)
        target_sources(benchmark_real_space_multipoles_simd PRIVATE $<TARGET_OBJECTS:benchmark_simd_rank_${SIMD_RANK}>)
    endforeach()
endif()

if(LIBEWALD_BUILD_BENCHMARKS)
    if(NOT LIBEWALD_ENABLE_FFTW)
        message(FATAL_ERROR "The C++ particle-mesh benchmark requires LIBEWALD_ENABLE_FFTW=ON")
    endif()
    if(LIBEWALD_ENABLE_OPENMP)
        # Compile each source rank separately: rank-five bundles are expensive
        # template instantiations and do not belong in one giant translation unit.
        add_executable(benchmark_pme_scaling benchmark/benchmark_pme_scaling.cpp)
        target_include_directories(benchmark_pme_scaling PRIVATE benchmark)
        target_link_libraries(benchmark_pme_scaling PRIVATE libewald::ewald)
        foreach(PME_RANK RANGE 0 5)
            set(rank_source "${CMAKE_CURRENT_BINARY_DIR}/pme_scaling_rank_${PME_RANK}.cpp")
            configure_file(benchmark/pme_scaling_rank.cpp.in "${rank_source}" @ONLY)
            target_sources(benchmark_pme_scaling PRIVATE "${rank_source}")
            if(LIBEWALD_ENABLE_CUDA)
                set_source_files_properties("${rank_source}" PROPERTIES LANGUAGE CUDA)
            endif()
        endforeach()
        if(LIBEWALD_ENABLE_CUDA)
            set_source_files_properties(benchmark/benchmark_pme_scaling.cpp PROPERTIES LANGUAGE CUDA)
            target_compile_definitions(benchmark_pme_scaling PRIVATE PME_SCALING_CUDA=1)
            target_link_libraries(benchmark_pme_scaling PRIVATE libewald::cuda)
        endif()
    endif()
    add_executable(benchmark_particle_mesh benchmark/benchmark_particle_mesh.cpp)
    target_link_libraries(benchmark_particle_mesh PRIVATE libewald::ewald)
    if(LIBEWALD_ENABLE_CUDA)
        if(NOT LIBEWALD_ENABLE_OPENMP)
            message(FATAL_ERROR "The backend comparison benchmark requires OpenMP")
        endif()
        add_executable(benchmark_backends benchmark/benchmark_backends.cu)
        target_link_libraries(benchmark_backends PRIVATE libewald::cuda)
        add_executable(benchmark_multipole_representations
            benchmark/benchmark_multipole_representations.cu)
        target_link_libraries(benchmark_multipole_representations PRIVATE libewald::cuda)
        target_compile_definitions(benchmark_multipole_representations
            PRIVATE LIBEWALD_MAX_BUILTIN_MULTIPOLE_ORDER=${LIBEWALD_MAX_BUILTIN_MULTIPOLE_ORDER})
    endif()
endif()

if(LIBEWALD_BUILD_EXAMPLES)
    add_executable(example_prepared_plan examples/prepared_plan.cpp)
    target_link_libraries(example_prepared_plan PRIVATE libewald::ewald)
    if(LIBEWALD_ENABLE_CUDA)
        add_executable(example_cuda_ewald examples/cuda_ewald.cu)
        target_link_libraries(example_cuda_ewald PRIVATE libewald::cuda)
        add_executable(example_cuda_particle_mesh examples/cuda_particle_mesh.cu)
        target_link_libraries(example_cuda_particle_mesh PRIVATE libewald::cuda)
    endif()
    if(LIBEWALD_BUILD_C_API)
        if(LIBEWALD_BUILD_C_API_KERNELS AND LIBEWALD_BUILD_C_API_SCALAR)
            add_executable(example_prepared_plan_c examples/prepared_plan.c)
            target_link_libraries(example_prepared_plan_c PRIVATE libewald::c_api)
            link_libewald_c_extensions(example_prepared_plan_c)
            if(UNIX)
                target_link_libraries(example_prepared_plan_c PRIVATE m)
            endif()
        endif()
        if(LIBEWALD_BUILD_C_API_KERNELS AND LIBEWALD_BUILD_C_API_SCALAR AND
           LIBEWALD_BUILD_C_API_CARTESIAN)
            add_executable(example_dipole_observables_c examples/dipole_observables.c)
            target_link_libraries(example_dipole_observables_c PRIVATE libewald::c_api)
            link_libewald_c_extensions(example_dipole_observables_c)
            if(UNIX)
                target_link_libraries(example_dipole_observables_c PRIVATE m)
            endif()
            if(LIBEWALD_ENABLE_FFTW)
                target_compile_definitions(example_dipole_observables_c PRIVATE LIBEWALD_HAS_FFTW=1)
            endif()
        endif()
    endif()
    add_executable(example_dipole_observables examples/dipole_observables.cpp)
    target_link_libraries(example_dipole_observables PRIVATE libewald::ewald)
    add_executable(example_coupled_yukawa examples/coupled_yukawa.cpp)
    target_link_libraries(example_coupled_yukawa PRIVATE libewald::ewald)
endif()

if(BUILD_TESTING AND NOT LIBEWALD_BUILD_EXAMPLES)
    # Compile and run the canonical public C++ workflow even when examples are
    # not otherwise requested. This is intentionally a small smoke test.
    add_executable(example_prepared_plan examples/prepared_plan.cpp)
    target_link_libraries(example_prepared_plan PRIVATE libewald::ewald)
endif()

if(LIBEWALD_BUILD_C_API AND (LIBEWALD_BUILD_EXAMPLES OR BUILD_TESTING))
    # A separate shared module exercises the extension ABI and owns its kernel state.
    add_library(example_custom_kernel SHARED examples/custom_kernel_c.cpp)
    target_link_libraries(example_custom_kernel PRIVATE libewald::c_api libewald::ewald)
    add_executable(example_prepared_fields examples/prepared_fields.c)
    target_link_libraries(example_prepared_fields PRIVATE example_custom_kernel libewald::c_api)
    if(LIBEWALD_ENABLE_FFTW)
        target_compile_definitions(example_prepared_fields PRIVATE LIBEWALD_HAS_FFTW=1)
    endif()
    if(NOT LIBEWALD_BUILD_EXAMPLES AND LIBEWALD_BUILD_C_API_KERNELS AND
       LIBEWALD_BUILD_C_API_SCALAR)
        add_executable(example_prepared_plan_c examples/prepared_plan.c)
        target_link_libraries(example_prepared_plan_c PRIVATE libewald::c_api)
        if(LIBEWALD_BUILD_C_API_KERNELS)
            link_libewald_c_extensions(example_prepared_plan_c)
        endif()
        if(UNIX)
            target_link_libraries(example_prepared_plan_c PRIVATE m)
        endif()
    endif()
endif()

if(NOT SKBUILD)
    if(LIBEWALD_ENABLE_HIP)
        install(TARGETS ewald_hip EXPORT libewaldTargets)
    endif()
    if(LIBEWALD_ENABLE_CUDA)
        install(TARGETS ewald_cuda EXPORT libewaldTargets)
    endif()
    if(LIBEWALD_ENABLE_HIGHWAY)
        install(TARGETS ewald_simd EXPORT libewaldTargets)
    endif()
    install(TARGETS ewald EXPORT libewaldTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    if(LIBEWALD_BUILD_C_API)
        install(TARGETS ewald_c EXPORT libewaldTargets
            ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
            LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
            RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
        if(LIBEWALD_BUILD_C_API_KERNELS)
            install(TARGETS ${LIBEWALD_C_API_EXTENSION_TARGETS} EXPORT libewaldTargets
                ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
                LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
                RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
        endif()
    endif()
    # Keep the supported headers and implementation dependencies as separate
    # install operations. Public templates include detail headers, so the
    # latter must remain installed, but they are not an application interface.
    install(DIRECTORY include/libewald/
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/libewald
        PATTERN detail EXCLUDE)
    install(DIRECTORY include/libewald/detail/
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/libewald/detail)
    install(EXPORT libewaldTargets NAMESPACE libewald::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/libewald)
    configure_package_config_file(cmake/libewaldConfig.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/libewaldConfig.cmake
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/libewald)
    write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/libewaldConfigVersion.cmake
        COMPATIBILITY SameMajorVersion)
    install(FILES ${CMAKE_CURRENT_BINARY_DIR}/libewaldConfig.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/libewaldConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/libewald)
endif()

if(BUILD_TESTING)
    # Compile both sides of the extension boundary in ordinary C++ test builds.
    # Optional C/Python libraries must not hide drift in the core dispatch contract.
    add_library(test_c_bridge_compile OBJECT tests/cpp/test_c_bridge_compile.cpp)
    target_link_libraries(test_c_bridge_compile PRIVATE libewald::ewald)
    target_compile_definitions(test_c_bridge_compile PRIVATE
        LIBEWALD_MAX_BUILTIN_DERIVATIVE_ORDER=0)
    if(LIBEWALD_BUILD_PYTHON)
        set_target_properties(_core PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/python/libewald")
        file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/python/libewald")
        configure_file(python/libewald/__init__.py python/libewald/__init__.py COPYONLY)
        if(LIBEWALD_BUILD_C_API_KERNELS AND LIBEWALD_BUILD_C_API_SCALAR AND
           LIBEWALD_BUILD_C_API_CPU_FLOAT64)
            add_test(NAME libewald_python_public_api
                COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/examples/prepared_plan.py")
            set_tests_properties(libewald_python_public_api PROPERTIES
                ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}/python")
        endif()
    endif()
    add_test(NAME libewald_public_api COMMAND example_prepared_plan)
    find_package(Catch2 3 CONFIG QUIET)
    if(NOT Catch2_FOUND)
        include(FetchContent)
        FetchContent_Declare(Catch2
            GIT_REPOSITORY https://github.com/catchorg/Catch2.git
            GIT_TAG v3.8.1
            GIT_SHALLOW TRUE)
        FetchContent_MakeAvailable(Catch2)
    endif()
    if(LIBEWALD_BUILD_C_API)
        add_library(test_reciprocal_kernels SHARED tests/cpp/c_api_reciprocal_kernels.cpp)
        target_link_libraries(test_reciprocal_kernels PRIVATE libewald::c_api libewald::ewald)
        # These tests need only the selected ordinary and strain kernels.
        target_compile_definitions(test_reciprocal_kernels PRIVATE
            LIBEWALD_MAX_BUILTIN_DERIVATIVE_ORDER=0)
        if(LIBEWALD_BUILD_C_API_KERNELS AND LIBEWALD_BUILD_C_API_SCALAR)
            add_test(NAME libewald_c_public_api COMMAND example_prepared_plan_c)
            add_executable(test_evaluation_allocations tests/cpp/test_evaluation_allocations.cpp)
            target_link_libraries(test_evaluation_allocations PRIVATE libewald::c_api libewald::ewald)
            link_libewald_c_extensions(test_evaluation_allocations)
            add_test(NAME libewald_evaluation_allocations COMMAND test_evaluation_allocations)
        endif()
        if(LIBEWALD_BUILD_C_API_KERNELS AND LIBEWALD_BUILD_C_API_SCALAR AND
           LIBEWALD_BUILD_C_API_CARTESIAN AND LIBEWALD_BUILD_C_API_SYMMETRIC AND
           LIBEWALD_BUILD_C_API_TESSERAL)
            add_executable(test_c_api tests/c/test_api.c)
            target_link_libraries(test_c_api PRIVATE libewald::c_api)
            link_libewald_c_extensions(test_c_api)
            add_test(NAME libewald_c_api COMMAND test_c_api)
            target_compile_definitions(test_c_api PRIVATE
                LIBEWALD_MAX_BUILTIN_MULTIPOLE_ORDER=${LIBEWALD_MAX_BUILTIN_MULTIPOLE_ORDER}
                LIBEWALD_MAX_BUILTIN_DERIVATIVE_ORDER=${LIBEWALD_MAX_BUILTIN_DERIVATIVE_ORDER})
            if(LIBEWALD_ENABLE_FFTW)
                target_compile_definitions(test_c_api PRIVATE LIBEWALD_HAS_FFTW=1)
            endif()
        endif()
        add_test(NAME libewald_custom_c_kernel COMMAND example_prepared_fields)
    endif()
    add_executable(test_ewald
        tests/cpp/test_coulomb_kernel.cpp
        tests/cpp/test_coulomb_field_kernel.cpp
        tests/cpp/test_dipole_dipole_kernel.cpp
        tests/cpp/test_direct.cpp
        tests/cpp/test_evaluation.cpp
        tests/cpp/test_reciprocal_accumulator.cpp
        tests/cpp/test_execution.cpp
        tests/cpp/test_field_convergence.cpp
        tests/cpp/test_fft.cpp
        tests/cpp/test_fused_real_space.cpp
        tests/cpp/test_kernel.cpp
        tests/cpp/test_kernel_contraction.cpp
        tests/cpp/test_lattice_vectors.cpp
        tests/cpp/test_mesh_interpolation.cpp
        tests/cpp/test_mesh_differential.cpp
        tests/cpp/test_mesh_weight_evaluation.cpp
        tests/cpp/test_neighbor_list.cpp
        tests/cpp/test_multipole_representations.cpp
        tests/cpp/test_multipole_potential.cpp
        tests/cpp/test_precision.cpp
        tests/cpp/test_periodic_cell.cpp
        tests/cpp/test_strain.cpp
        tests/cpp/test_quadrupole_quadrupole_kernel.cpp
        tests/cpp/test_real_space_sum.cpp
        tests/cpp/test_reciprocal_space_sum.cpp
        tests/cpp/test_self_correction.cpp
        tests/cpp/test_tensor.cpp
        tests/cpp/test_tensor_contraction.cpp
        tests/cpp/test_tensor_field.cpp
        tests/cpp/test_yukawa_kernel.cpp
        tests/cpp/test_zero_mode.cpp
    )
    if(NOT LIBEWALD_ENABLE_FFTW)
        set_source_files_properties(
            tests/cpp/test_fft.cpp
            PROPERTIES HEADER_FILE_ONLY TRUE)
    endif()
    target_link_libraries(test_ewald PRIVATE libewald::ewald Catch2::Catch2WithMain)
    add_dependencies(test_ewald test_c_bridge_compile)
    if(LIBEWALD_ENABLE_HIGHWAY)
        target_sources(test_ewald PRIVATE tests/cpp/test_mesh_simd.cpp tests/cpp/test_multipole_simd.cpp)
        target_link_libraries(test_ewald PRIVATE libewald::simd)
    endif()
    add_test(NAME libewald_cpp COMMAND test_ewald)
    if(LIBEWALD_BUILD_HIGH_RANK_TESTS)
        add_executable(test_multipole_high_rank
            tests/cpp/test_high_rank_multipole_representations.cpp)
        target_link_libraries(test_multipole_high_rank
            PRIVATE libewald::ewald Catch2::Catch2WithMain)
        add_test(NAME libewald_cpp_high_rank COMMAND test_multipole_high_rank)
    endif()
    if(LIBEWALD_ENABLE_CUDA)
        if(LIBEWALD_ENABLE_FFTW)
            add_executable(test_cuda_kernel_api tests/cuda/test_kernel_api.cu)
            target_compile_options(test_cuda_kernel_api PRIVATE
                "$<$<COMPILE_LANGUAGE:CUDA>:--diag-error=20011;--diag-error=20014>")
            target_link_libraries(test_cuda_kernel_api PRIVATE libewald::cuda)
            add_test(NAME libewald_cuda_kernel_api COMMAND test_cuda_kernel_api)
            set_tests_properties(libewald_cuda_kernel_api PROPERTIES SKIP_RETURN_CODE 77)
        endif()
        add_executable(test_cuda_kernel_output tests/cuda/test_kernel_output.cu)
        add_executable(test_cuda_gpu_execution tests/cuda/test_gpu_execution.cu)
        target_link_libraries(test_cuda_gpu_execution PRIVATE libewald::cuda)
        add_test(NAME libewald_cuda_gpu_execution COMMAND test_cuda_gpu_execution)
        set_tests_properties(libewald_cuda_gpu_execution PROPERTIES SKIP_RETURN_CODE 77)
        target_compile_options(test_cuda_kernel_output PRIVATE
            "$<$<COMPILE_LANGUAGE:CUDA>:--diag-error=20011;--diag-error=20014>")
        target_link_libraries(test_cuda_kernel_output PRIVATE libewald::cuda)
        add_test(NAME libewald_cuda_kernel_output COMMAND test_cuda_kernel_output)
        set_tests_properties(libewald_cuda_kernel_output PROPERTIES SKIP_RETURN_CODE 77)
        add_executable(test_cuda_multipole_potential tests/cuda/test_multipole_potential.cu)
        target_compile_options(test_cuda_multipole_potential PRIVATE
            "$<$<COMPILE_LANGUAGE:CUDA>:--diag-error=20011;--diag-error=20014>")
        target_link_libraries(test_cuda_multipole_potential PRIVATE libewald::cuda)
        add_test(NAME libewald_cuda_multipole_potential COMMAND test_cuda_multipole_potential)
        set_tests_properties(libewald_cuda_multipole_potential PROPERTIES SKIP_RETURN_CODE 77)
    endif()
    if(LIBEWALD_ENABLE_CUDA_C_API AND LIBEWALD_BUILD_C_API_KERNELS AND
       LIBEWALD_BUILD_C_API_CARTESIAN)
        add_executable(test_cuda_c_api tests/cuda/test_c_api.cu)
        target_compile_options(test_cuda_c_api PRIVATE
            "$<$<COMPILE_LANGUAGE:CUDA>:--diag-error=20011;--diag-error=20014>")
        target_link_libraries(test_cuda_c_api PRIVATE libewald::c_api libewald::cuda)
        if(LIBEWALD_BUILD_C_API_KERNELS)
            link_libewald_c_extensions(test_cuda_c_api)
        endif()
        add_test(NAME libewald_cuda_c_api COMMAND test_cuda_c_api)
        set_tests_properties(libewald_cuda_c_api PROPERTIES SKIP_RETURN_CODE 77)
    endif()
    if(LIBEWALD_ENABLE_HIP)
        # Compile exactly the CUDA numerical tests through the HIP adapter.
        # Generated wrappers keep source language properties target-specific,
        # allowing both backends in one build without duplicating test bodies.
        set(LIBEWALD_HIP_TESTS kernel_output multipole_potential gpu_execution)
        if(LIBEWALD_ENABLE_FFTW)
            list(APPEND LIBEWALD_HIP_TESTS kernel_api)
        endif()
        foreach(test IN LISTS LIBEWALD_HIP_TESTS)
            set(LIBEWALD_GPU_TEST_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda/test_${test}.cu")
            set(wrapper "${CMAKE_CURRENT_BINARY_DIR}/test_hip_${test}.hip")
            configure_file(tests/common/hip_test.hip.in "${wrapper}" @ONLY)
            set_source_files_properties("${wrapper}" PROPERTIES LANGUAGE HIP)
            add_executable(test_hip_${test} "${wrapper}")
            target_compile_definitions(test_hip_${test} PRIVATE LIBEWALD_TEST_HIP=1)
            target_link_libraries(test_hip_${test} PRIVATE libewald::hip)
            add_test(NAME libewald_hip_${test} COMMAND test_hip_${test})
            set_tests_properties(libewald_hip_${test} PROPERTIES SKIP_RETURN_CODE 77)
        endforeach()
    endif()
endif()
