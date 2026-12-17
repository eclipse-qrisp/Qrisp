.. _BlockEncoding.from_array-one_sparse:

``from_array(method="one_sparse")``
===================================

.. currentmodule:: qrisp.block_encodings

.. seealso:: For the general entry point and other available methods, see :meth:`BlockEncoding.from_array`.

.. autodispatchmethod:: qrisp.block_encodings.constructors.from_array.one_sparse.build_from_one_sparse
   :name: BlockEncoding.from_array
   :method: one_sparse

1-sparse decomposition tools
----------------------------

The classical preprocessing behind :ref:`from_array(method="one_sparse") <BlockEncoding.from_array-one_sparse>` is available on its own,
e.g. to study the subnormalisation or the qubit count of a matrix without building a circuit.

.. autofunction:: decompose_one_sparse

.. autoclass:: OneSparseDecomposition
   :members: S, s, alpha, is_complex, offsets, unique_values, nnz, layer, to_sparse

.. autofunction:: one_sparse_layout

.. autoclass:: OneSparseLayout
   :members: n_rot, num_ancillas, n_total

.. autofunction:: rcm_reorder

.. autofunction:: qrisp.block_encodings.constructors.from_array.one_sparse_decomposition.digitise_values

.. autofunction:: qrisp.block_encodings.constructors.from_array.one_sparse_decomposition.bin_values
