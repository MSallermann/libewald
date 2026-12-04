cmake_minimum_required(VERSION 3.18)
project(libewald VERSION 0.1.0 LANGUAGES CXX)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/compiler-includes.txt"
    "${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES}")

option(LIBEWALD_BUILD_PYTHON "Build Python bindings" OFF)
option(LIBEWALD_BUILD_DOCS "Build the API documentation" OFF)
option(LIBEWALD_BUILD_BENCHMARKS "Build C++ performance benchmarks" OFF)
option(LIBEWALD_BUILD_EXAMPLES "Build C++ usage examples" OFF)
option(LIBEWALD_ENABLE_OPENMP "Enable the OpenMP execution backend" ON)
option(LIBEWALD_ENABLE_FFTW "Enable the FFTW particle-mesh backend" ON)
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

if(LIBEWALD_ENABLE_FFTW)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(FFTW3 REQUIRED IMPORTED_TARGET fftw3)
    pkg_check_modules(FFTW3F REQUIRED IMPORTED_TARGET fftw3f)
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
    target_sources(ewald PRIVATE src/backends/fftw.cpp)
    target_link_libraries(ewald PUBLIC PkgConfig::FFTW3 PkgConfig::FFTW3F
        ${FFTW3_THREADS_LIBRARY} ${FFTW3F_THREADS_LIBRARY} Threads::Threads)
    target_compile_definitions(ewald PUBLIC LIBEWALD_HAS_FFTW=1)
endif()

if(LIBEWALD_ENABLE_OPENMP)
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    target_link_libraries(ewald PUBLIC OpenMP::OpenMP_CXX)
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
    target_link_libraries(_core PRIVATE libewald::ewald)
    install(TARGETS _core LIBRARY DESTINATION libewald RUNTIME DESTINATION libewald)
endif()

if(LIBEWALD_BUILD_BENCHMARKS)
    if(NOT LIBEWALD_ENABLE_FFTW)
        message(FATAL_ERROR "The C++ particle-mesh benchmark requires LIBEWALD_ENABLE_FFTW=ON")
    endif()
    add_executable(benchmark_particle_mesh benchmark/benchmark_particle_mesh.cpp)
    target_link_libraries(benchmark_particle_mesh PRIVATE libewald::ewald)
endif()

if(LIBEWALD_BUILD_EXAMPLES)
    add_executable(example_dipole_observables examples/dipole_observables.cpp)
    target_link_libraries(example_dipole_observables PRIVATE libewald::ewald)
    add_executable(example_coupled_yukawa examples/coupled_yukawa.cpp)
    target_link_libraries(example_coupled_yukawa PRIVATE libewald::ewald)
endif()

if(NOT SKBUILD)
    install(TARGETS ewald EXPORT libewaldTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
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
    find_package(Catch2 3 CONFIG QUIET)
    if(NOT Catch2_FOUND)
        include(FetchContent)
        FetchContent_Declare(Catch2
            GIT_REPOSITORY https://github.com/catchorg/Catch2.git
            GIT_TAG v3.8.1
            GIT_SHALLOW TRUE)
        FetchContent_MakeAvailable(Catch2)
    endif()
    add_executable(test_ewald
        tests/cpp/test_coulomb_kernel.cpp
        tests/cpp/test_coulomb_field_kernel.cpp
        tests/cpp/test_dipole_dipole_kernel.cpp
        tests/cpp/test_direct.cpp
        tests/cpp/test_execution.cpp
        tests/cpp/test_field_convergence.cpp
        tests/cpp/test_fft.cpp
        tests/cpp/test_kernel.cpp
        tests/cpp/test_kernel_contraction.cpp
        tests/cpp/test_lattice_vectors.cpp
        tests/cpp/test_mesh_interpolation.cpp
        tests/cpp/test_neighbor_list.cpp
        tests/cpp/test_multipole_observables.cpp
        tests/cpp/test_precision.cpp
        tests/cpp/test_periodic_cell.cpp
        tests/cpp/test_strain.cpp
        tests/cpp/test_particle_mesh.cpp
        tests/cpp/test_particle_mesh_convergence.cpp
        tests/cpp/test_mesh_reciprocal.cpp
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
            tests/cpp/test_particle_mesh.cpp
            tests/cpp/test_particle_mesh_convergence.cpp
            tests/cpp/test_mesh_reciprocal.cpp
            PROPERTIES HEADER_FILE_ONLY TRUE)
    endif()
    target_link_libraries(test_ewald PRIVATE libewald::ewald Catch2::Catch2WithMain)
    add_test(NAME libewald_cpp COMMAND test_ewald)
endif()
