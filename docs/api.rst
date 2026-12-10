C++ API reference
=================

Complete Ewald sum
------------------

See :doc:`workflow` for the canonical prepared evaluation interface.

The ``evaluate_into`` entry point is documented in
``include/libewald/ewald/direct.hpp`` and in :doc:`performance`.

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

.. doxygenconcept:: libewald::SumReductionTask

.. doxygenconcept:: libewald::SumExecutionPolicy

.. doxygenconcept:: libewald::HostExecutionPolicy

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

.. doxygenclass:: libewald::RealSpacePlan
   :members:

.. doxygenconcept:: libewald::RealSpaceNeighborList

.. doxygenclass:: libewald::AllPairsNeighborList
   :members:

.. doxygenclass:: libewald::VerletNeighborList
   :members:

Reciprocal-space summation
--------------------------

.. doxygenclass:: libewald::ReciprocalSpacePlan
   :members:

FFT particle-mesh summation
----------------------------

.. doxygenstruct:: libewald::GridShape
   :members:

.. doxygenenum:: libewald::FftDirection

.. doxygenclass:: libewald::ComplexView
   :members:

.. doxygenconcept:: libewald::ComplexBuffer

.. doxygenconcept:: libewald::FftBackendFor

.. doxygenconcept:: libewald::FftBackend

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


.. doxygenfunction:: libewald::particle_mesh_reciprocal_sum_into





The ``evaluate_into`` entry point is documented in
``include/libewald/ewald/particle_mesh.hpp`` and in :doc:`particle_mesh_sum`.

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

Spatial derivative bundles
--------------------------

.. doxygenclass:: libewald::SpatialDerivativeBundle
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

.. doxygenclass:: libewald::CartesianMultipoleKernel
   :members:

.. doxygenclass:: libewald::SymmetricMultipoleKernel
   :members:

.. doxygenclass:: libewald::TesseralMultipoleKernel
   :members:

.. doxygennamespace:: libewald::multipole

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

Runtime-sized field evaluation
------------------------------

.. doxygenclass:: libewald::PreparedPlan
   :members:

.. doxygenclass:: libewald::FieldKernel
   :members:

.. doxygenclass:: libewald::FieldView
   :members:

.. doxygenclass:: libewald::ContextView
   :members:

.. doxygenstruct:: libewald::FieldOutput
   :members:

C interface
-----------

See :doc:`c_api` for the workflow and extension ABI.

.. doxygenfile:: c/api.h

.. doxygenfile:: c/export.hpp
