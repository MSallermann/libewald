C++ API reference
=================

Complete Ewald sum
------------------

.. doxygenfunction:: libewald::ewald_sum

.. doxygenfunction:: libewald::ewald_sum_into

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

.. doxygenfunction:: libewald::real_space_sum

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

.. doxygenclass:: libewald::FftwBackend
   :members:

.. doxygenstruct:: libewald::ParticleMeshParameters
   :members:

.. doxygenclass:: libewald::ParticleMeshPlan
   :members:

.. doxygenclass:: libewald::ParticleMeshWorkspace
   :members:

.. doxygenfunction:: libewald::particle_mesh_reciprocal_sum

.. doxygenfunction:: libewald::particle_mesh_reciprocal_sum_into

Self correction
---------------

.. doxygenfunction:: libewald::self_correction

Zero mode
---------

.. doxygenfunction:: libewald::zero_mode

Kernel concept
--------------

.. doxygenconcept:: libewald::EwaldKernel

.. doxygenstruct:: libewald::SplitComplexOperator
   :members:

Coulomb charge kernel
---------------------

.. doxygenclass:: libewald::CoulombChargeKernel
   :members:

Dipole--dipole kernel
---------------------

.. doxygenclass:: libewald::DipoleDipoleKernel
   :members:

Dipole field derivatives
------------------------

.. doxygenclass:: libewald::DipoleFieldKernel
   :members:

.. doxygentypedef:: libewald::DipoleFieldGradientKernel

.. doxygenstruct:: libewald::DipoleZeroModeContext
   :members:

Quadrupole--quadrupole kernel
-----------------------------

.. doxygenclass:: libewald::QuadrupoleQuadrupoleKernel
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

Basic binding function
----------------------

.. doxygenfunction:: libewald::hello
