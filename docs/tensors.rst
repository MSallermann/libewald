Tensors and tensor views
========================

libewald separates owning tensor values from non-owning views. Both have shapes
known at compile time. A view adds runtime strides so it can describe padded,
transposed, interleaved, and reversed storage.

Owning tensors
--------------

``libewald::Tensor`` stores its components inline in row-major order. Components
are value-initialized, so arithmetic tensors initially contain zero.

.. code-block:: cpp

   #include <libewald/core/tensor.hpp>

   libewald::Tensor<double, 3> dipole;
   dipole(0) = 1.0;

   libewald::Tensor<double, 3, 3> quadrupole;
   quadrupole(0, 1) = 2.0;

   auto copy = quadrupole;  // Independent owning copy.

The first template argument is the component type. The remaining arguments are
the axis lengths. A tensor with no extents represents a scalar and is accessed
with ``operator()()``.

Use ``libewald::AlignedTensor`` when each tensor object needs explicit alignment:

.. code-block:: cpp

   libewald::AlignedTensor<double, 32, 3> dipoles[2];
   dipoles[1](2) = 1.0;

Alignment can add padding after each tensor object. Logical components remain
contiguous and row-major inside the object; individual rows are not padded.

Borrowed views
--------------

Calling ``view()`` borrows an owner's components without copying them. The owner
must remain alive while the view is used.

.. code-block:: cpp

   libewald::Tensor<double, 3, 3> moment;
   auto view = moment.view();
   view(0, 1) = 4.0;  // Changes moment(0, 1).

   libewald::TensorView<const double, 3, 3> read_only = view;
   double value = read_only(0, 1);

Use ``TensorView<const T, ...>`` for read-only access. Making the view object
itself ``const`` does not make its elements read-only, matching ``std::span``
semantics.

Views can also borrow external storage. Strides are signed element offsets rather
than byte offsets:

.. code-block:: cpp

   double storage[8]{};

   // Two rows of three values, with one padding value after each row.
   libewald::TensorView<double, 2, 3> rows(storage, {4, 1});
   rows(1, 2) = 7.0;  // Writes storage[6].

   // A transposed view of the same logical components.
   libewald::TensorView<double, 3, 2> transposed(storage, {1, 4});
   double same_value = transposed(2, 1);

The caller is responsible for ensuring every logical index maps to a live
element of the external storage. Bounds are asserted in debug builds.

Tensor fields
-------------

``TensorField`` stores a runtime-sized collection of tensors with one common
compile-time component shape. Its logical shape is ``(N, Extents...)``: the
outer field length ``N`` is dynamic, while every component extent remains part
of the type.

.. code-block:: cpp

   #include <libewald/core/tensor_field.hpp>

   libewald::TensorField<double, 3> positions(100);
   positions(7, 2) = 4.0;        // Component 2 of particle 7.
   auto position = positions[7]; // TensorView<double, 3>.

``TensorFieldView`` borrows external field storage. Its first stride moves
between tensors, followed by one stride for every tensor axis. For example, a
structure-of-arrays layout containing two three-component vectors can be viewed
as follows:

.. code-block:: cpp

   // Storage order: x0, x1, y0, y1, z0, z1.
   double storage[6]{};
   libewald::TensorFieldView<double, 3> positions(storage, 2, {1, 2});
   positions(1, 2) = 5.0;  // Writes z1, which is storage[5].
   auto z = positions.component(2); // std::span<double> over z0, z1.

``component(indices...)`` borrows one tensor component across all field entries.
It requires a field-axis stride of one and throws ``std::invalid_argument``
otherwise. Component blocks may have padding between them. The returned span
has ``size()`` elements and preserves the element type's constness; for scalar
fields, use ``component()`` without indices. This host-only accessor performs no
copy and guarantees no alignment beyond that of the scalar type. Empty fields
with unit field stride return an empty span.

Indexing a field view with ``operator[]`` produces a ``TensorView`` that keeps
the component strides. Consequently, tensor algorithms such as ``contract`` can
operate directly on one element of a strided field. Use
``TensorFieldView<const T, ...>`` for read-only access.

Operator contraction
--------------------

``libewald::contract`` applies a tensor operator to a tensor-valued source. All
source axes contract with the trailing operator axes. The leading operator axes
form the result shape. Either argument can be an owning tensor or a strided
tensor view; the result is always an owning tensor.

The inputs are read-only for the duration of the operation and may overlap each
other. Contiguous inputs use direct row-major access. For strided views, storage
offsets are calculated once before the contraction loop.

.. code-block:: cpp

   #include <libewald/core/tensor_contraction.hpp>

   libewald::Tensor<double, 3, 3> tensor_operator;
   libewald::Tensor<double, 3> source;
   // Fill tensor_operator and source.

   libewald::Tensor<double, 3> result =
       libewald::contract(tensor_operator, source);

Scalar tensors have no axes, so scalar--scalar contraction is multiplication.
The operator and source may have different element types; the multiplication
result determines the output element type.

See the :doc:`api` for the complete interface.
