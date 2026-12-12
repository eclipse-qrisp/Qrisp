.. _BlockEncoding.from_one_sparse:

BlockEncoding.from_one_sparse
=============================

.. currentmodule:: qrisp.block_encodings

.. automethod:: BlockEncoding.from_one_sparse

1-sparse decomposition tools
----------------------------

The classical preprocessing behind :meth:`BlockEncoding.from_one_sparse` is available on its own,
e.g. to study the subnormalisation or the qubit count of a matrix without building a circuit.

.. autofunction:: decompose_one_sparse

.. autoclass:: OneSparseDecomposition
   :members: S, s, alpha, is_complex, offsets, unique_values, nnz, layer, to_sparse

.. autofunction:: one_sparse_layout

.. autoclass:: OneSparseLayout
   :members: n_rot, num_ancillas, n_total

.. autofunction:: rcm_reorder

.. autofunction:: qrisp.block_encodings.constructors.one_sparse_decomposition.digitise_values

.. autofunction:: qrisp.block_encodings.constructors.one_sparse_decomposition.bin_values
