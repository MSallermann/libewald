C++ API reference
=================

Complete Ewald sum
------------------

See :doc:`workflow` for the canonical prepared evaluation interface.

The ``PreparedPlan::evaluate_into`` entry point is documented in
``include/libewald/ewald/evaluation/plan.hpp`` and in :doc:`performance`.

Prepared evaluation
-------------------

.. doxygenstruct:: libewald::EwaldCutoffs
   :members:

.. doxygenclass:: libewald::PreparedPlan
   :members:

.. doxygenclass:: libewald::FieldKernel
   :members:

.. doxygenclass:: libewald::FieldView
   :members:

.. doxygenstruct:: libewald::FieldOutput
   :members:

.. doxygenclass:: libewald::ContextView
   :members:

.. doxygenclass:: libewald::execution::SerialExecutor
   :members:

.. doxygenclass:: libewald::execution::OpenMPExecutor
   :members:

.. doxygenconcept:: libewald::execution::ExecutionPolicy

.. doxygenconcept:: libewald::execution::SumReductionTask

.. doxygenconcept:: libewald::execution::SumExecutionPolicy

.. doxygenconcept:: libewald::execution::HostExecutionPolicy

PeriodicCell
------------

.. doxygenclass:: libewald::PeriodicCell
   :members:

.. doxygenfile:: core/tensor_operations.hpp

Lattice-vector generation
-------------------------

.. doxygenfunction:: libewald::for_each_real_space_vector

.. doxygenfunction:: libewald::real_space_vectors

.. doxygenfunction:: libewald::reciprocal_space_vectors

Real-space summation
--------------------

.. doxygenconcept:: libewald::RealSpaceNeighborList

.. doxygenclass:: libewald::AllPairsNeighborList
   :members:

.. doxygenclass:: libewald::VerletNeighborList
   :members:

Reciprocal-space summation
--------------------------

FFT particle-mesh summation
----------------------------

.. doxygenstruct:: libewald::mesh::GridShape
   :members:

.. doxygenenum:: libewald::mesh::FftDirection

.. doxygenclass:: libewald::mesh::ComplexView
   :members:

.. doxygenconcept:: libewald::mesh::ComplexBuffer

.. doxygenconcept:: libewald::mesh::FftBackendFor

.. doxygenconcept:: libewald::mesh::FftBackend

.. doxygenstruct:: libewald::mesh::GridFrequency
   :members:

.. doxygenconcept:: libewald::mesh::MeshBuffer

.. doxygenconcept:: libewald::mesh::MeshInterpolation

.. doxygenclass:: libewald::mesh::TrilinearMeshInterpolation
   :members:

.. doxygenclass:: libewald::mesh::BSplineMeshInterpolation
   :members:

.. doxygentypedef:: libewald::mesh::CubicBSplineMeshInterpolation

.. doxygenfunction:: libewald::mesh::scatter_to_mesh

.. doxygenfunction:: libewald::mesh::gather_from_mesh

.. doxygenclass:: libewald::backends::FftwBackend
   :members:

.. doxygenstruct:: libewald::ParticleMeshParameters
   :members:

The particle-mesh path uses ``PreparedPlan`` with
``ParticleMeshParameters``, an FFT backend, and an interpolation policy. See
:doc:`particle_mesh_sum`.

Self correction
---------------

.. doxygenfunction:: libewald::self_correction_into

Zero mode
---------

.. doxygenfunction:: libewald::zero_mode_into(const Kernel&, const typename Kernel::zero_mode_context_type&, Positions, libewald::detail::field_view_for_tensor_t<typename Kernel::result_type>, const Executor&)

Cell-deformation derivatives
----------------------------

See :doc:`strain` for the prepared-plan workflow and field output conventions.

.. doxygenconcept:: libewald::StrainKernel

.. doxygenclass:: libewald::StrainDerivativeKernel
   :members:

Spatial derivative bundles
--------------------------

.. doxygenconcept:: libewald::SpatialDerivativeProvider

.. doxygenstruct:: libewald::SpatialDerivativeIndex
   :members:

.. doxygenstruct:: libewald::SpatialDerivativeLayout
   :members:

.. doxygenclass:: libewald::SpatialDerivativeBundle
   :members:

Kernel concept
--------------

.. doxygenconcept:: libewald::EwaldKernel

.. doxygenstruct:: libewald::SplitComplexOperator
   :members:

Coulomb potential kernel
------------------------

.. doxygenclass:: libewald::kernels::CoulombPotentialKernel
   :members:

Multipole kernel
----------------

Charge, dipole, and quadrupole fields use the same template, with source rank
and field derivative order specified explicitly. See :doc:`kernels` for the
specializations and sign conventions.

.. doxygenclass:: libewald::kernels::CartesianMultipoleKernel
   :members:

.. doxygenclass:: libewald::kernels::SymmetricMultipoleKernel
   :members:

.. doxygenclass:: libewald::kernels::TesseralMultipoleKernel
   :members:

.. doxygenenum:: libewald::kernels::MultipoleKernelConvention

.. doxygenenum:: libewald::kernels::MultipoleResultConvention

.. doxygenstruct:: libewald::kernels::MultipoleOptions
   :members:

.. doxygenstruct:: libewald::kernels::MultipoleZeroModeContext
   :members:

Yukawa charge kernel
---------------------

.. doxygenclass:: libewald::kernels::YukawaChargeKernel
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

Cartesian tensor types
----------------------

``CartesianTensor<Rank, T>`` is an owning tensor with ``Rank`` axes of extent
three. ``CartesianTensorView<Rank, T>`` is its non-owning strided view. The
corresponding ``CartesianTensorField`` and ``CartesianTensorFieldView`` aliases
describe runtime collections of these values. Rank zero uses the scalar tensor
specialization.

Packed symmetric Cartesian values use one storage axis of independent
components. ``SymmetricCartesianTensor<Rank, T>`` and
``SymmetricCartesianTensorView<Rank, T>`` provide owning and non-owning values;
``SymmetricCartesianTensorField`` and ``SymmetricCartesianTensorFieldView``
provide their field forms. Map physical index counts to packed storage with
``SymmetricCartesianLayout<Rank>::component_for(x, y, z)``.

Tensor contraction
------------------

.. doxygenfunction:: libewald::contract(const Operator &, const Source &)

.. doxygenfunction:: libewald::contract(const Operator &, const Source &, const TensorContractionLayout<Operator, Source> &)

Symmetric Cartesian layouts
---------------------------

.. doxygentypedef:: libewald::SymmetricCartesianLayout

.. doxygenstruct:: libewald::SymmetricDerivativeLayout
   :members:

C interface
-----------

See :doc:`c_api` for the workflow and extension ABI.

.. doxygenfile:: api.h

.. doxygenfunction:: libewald::c_api::export_kernel

.. doxygenfunction:: libewald::c_api::export_context
