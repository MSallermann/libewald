#include <pybind11/pybind11.h>

#include <libewald/ewald.hpp>

PYBIND11_MODULE(_core, module)
{
    module.doc() = "C++ core of libewald.";
    module.def("hello", &libewald::hello, "Print a greeting and return 42.");
}
