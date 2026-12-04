libewald
========

libewald is a C++20 library with Python bindings for Ewald summation of
long-range, tensor-valued functions using analytical kernels.

.. toctree::
   :maxdepth: 2
   :caption: Contents

   workflow
   c_api
   precision
   cuda
   ewald_sum
   field_convergence
   particle_mesh_convergence
   performance
   python
   tensors
   periodic_cells
   lattice_vectors
   real_space_sum
   neighbor_list
   reciprocal_space_sum
   mesh_interpolation
   particle_mesh_sum
   self_correction
   observables
   strain
   zero_mode
   kernels
   api

Building the documentation
--------------------------

Install the documentation dependencies and build the CMake ``docs`` target:

.. code-block:: console

   python -m pip install -e '.[docs]'
   cmake -S . -B build/docs -DLIBEWALD_BUILD_DOCS=ON -DBUILD_TESTING=OFF
   cmake --build build/docs --target docs

The HTML entry point is ``build/docs/html/index.html``.

Documentation conventions
-------------------------

Public declarations are documented in their headers using Doxygen comments.
User guides live in ``docs/`` as reStructuredText. New public types and
functions should document their template parameters, function parameters,
return values, lifetime requirements, and relevant preconditions.
