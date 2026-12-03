C++ API reference
=================

Complete Ewald sum
------------------

See :doc:`workflow` for the canonical prepared evaluation interface.

The ``evaluate_into`` entry point is documented in
``include/libewald/direct.hpp`` and in :doc:`performance`.

Prepared evaluation
-------------------

.. doxygenstruct:: libewald::EwaldCutoffs
   :members:

.. doxygenclass:: libewald::EwaldPlan
   :members:

.. doxygenclass:: libewald::EwaldWorkspace
   :members:

.. doxygenclass:: libewald::SerialExecutor
   :members:

.. doxygenclass:: libewald::OpenMPExecutor
   :members:

.. doxygenconcept:: libewald::ExecutionPolicy

The Python ``PreparedEwald`` wrapper exposes the same prepared plan and
workspace path through a caller-owned output buffer.

PeriodicCell
------------

.. doxygenclass:: libewald::PeriodicCell
   :members:

Lattice-vector generation
-------------------------

.. doxygenfunction:: libewald::for_each_real_space_vector

.. doxygenfunction:: libewald::real_space_vectors

.. doxygenfunction:: libewald::reciprocal_space_vectors

Real-space summation
--------------------

The ``real_space_sum`` entry point is documented in
``include/libewald/summation/real_space.hpp`` and in :doc:`real_space_sum`.

.. doxygenconcept:: libewald::RealSpaceNeighborList

.. doxygenclass:: libewald::AllPairsNeighborList
   :members:

.. doxygenclass:: libewald::VerletNeighborList
   :members:

Reciprocal-space summation
--------------------------

.. doxygenfunction:: libewald::reciprocal_space_sum

FFT particle-mesh summation
----------------------------

.. doxygenstruct:: libewald::GridShape
   :members:

.. doxygenenum:: libewald::FftDirection

.. doxygenconcept:: libewald::HostComplexBuffer

.. doxygenconcept:: libewald::HostFftPlan

.. doxygenconcept:: libewald::HostFftBackend

.. doxygenstruct:: libewald::GridFrequency
   :members:

.. doxygenconcept:: libewald::MeshBuffer

.. doxygenconcept:: libewald::MeshInterpolation

.. doxygenclass:: libewald::TrilinearMeshInterpolation
   :members:

.. doxygenclass:: libewald::BSplineMeshInterpolation
   :members:

.. doxygentypedef:: libewald::CubicBSplineMeshInterpolation

.. doxygenfunction:: libewald::scatter_to_mesh

.. doxygenfunction:: libewald::gather_from_mesh

.. doxygenclass:: libewald::FftwBackend
   :members:

.. doxygenstruct:: libewald::ParticleMeshParameters
   :members:

.. doxygenclass:: libewald::ParticleMeshPlan
   :members:

.. doxygenclass:: libewald::ParticleMeshWorkspace
   :members:

.. doxygenclass:: libewald::ReciprocalFieldPlan
   :members:

.. doxygenclass:: libewald::ReciprocalFieldWorkspace
   :members:

.. doxygenclass:: libewald::ParticleMeshFieldPlan
   :members:

.. doxygenclass:: libewald::ParticleMeshFieldWorkspace
   :members:


.. doxygenfunction:: libewald::particle_mesh_reciprocal_sum_into

.. doxygenfunction:: libewald::reciprocal_space_sum_into


.. doxygenfunction:: libewald::particle_mesh_reciprocal_field_sum_into


The ``evaluate_into`` entry point is documented in
``include/libewald/particle_mesh.hpp`` and in :doc:`particle_mesh_sum`.

Self correction
---------------

.. doxygenfunction:: libewald::self_correction_into

Zero mode
---------

.. doxygenfunction:: libewald::zero_mode_into

Cell-deformation derivatives
----------------------------

See :doc:`strain` for the prepared-plan workflow and field output conventions.

.. doxygenconcept:: libewald::StrainKernel

.. doxygenclass:: libewald::StrainDerivativeKernel
   :members:

Kernel concept
--------------

.. doxygenconcept:: libewald::EwaldKernel

.. doxygenstruct:: libewald::SplitComplexOperator
   :members:

Coulomb potential kernel
------------------------

.. doxygenclass:: libewald::CoulombPotentialKernel
   :members:

Multipole kernel
----------------

Charge, dipole, and quadrupole fields use the same template, with source rank
and field derivative order specified explicitly. See :doc:`kernels` for the
specializations and sign conventions.

.. doxygenclass:: libewald::MultipoleKernel
   :members:

.. doxygenenum:: libewald::MultipoleKernelConvention

.. doxygenstruct:: libewald::MultipoleZeroModeContext
   :members:

Yukawa charge kernel
---------------------

.. doxygenclass:: libewald::YukawaChargeKernel
   :members:

TensorView
----------

.. doxygenclass:: libewald::TensorView
   :members:

AlignedTensor
-------------

.. doxygenclass:: libewald::AlignedTensor
   :members:

Tensor
------

.. doxygentypedef:: libewald::Tensor

TensorFieldView
---------------

.. doxygenclass:: libewald::TensorFieldView
   :members:

TensorField
-----------

.. doxygenclass:: libewald::TensorField
   :members:

Tensor contraction
------------------

.. doxygenfunction:: libewald::contract
