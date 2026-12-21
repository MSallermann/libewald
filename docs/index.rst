libewald
========

libewald evaluates long-range interactions in three-dimensional periodic cells
using direct Ewald or particle-mesh Ewald (PME). Built-in kernels include Coulomb,
Yukawa, and multipole fields. C++ applications can supply custom analytical
kernels; C and Python interfaces expose the compiled evaluator.

Start with :doc:`installation`, then :doc:`getting_started`. The latter explains
a complete calculation, its inputs, and what the returned field means.

.. toctree::
   :maxdepth: 1
   :caption: Start here

   installation
   getting_started
   workflow
   python
   c_api
   cuda
   hip

.. toctree::
   :maxdepth: 1
   :caption: Representing a physical system

   periodic_cells
   multipoles
   tensors
   precision
   kernels
   observables
   strain

.. toctree::
   :maxdepth: 1
   :caption: Numerical methods and performance

   ewald_sum
   real_space_sum
   reciprocal_space_sum
   particle_mesh_sum
   mesh_interpolation
   self_correction
   zero_mode
   lattice_vectors
   field_convergence
   neighbor_list
   performance

.. toctree::
   :maxdepth: 1
   :caption: API reference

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
