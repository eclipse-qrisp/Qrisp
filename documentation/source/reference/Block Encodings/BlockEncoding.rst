.. _BlockEncoding:

BlockEncoding
=============

.. currentmodule:: qrisp.block_encodings
.. autoclass:: BlockEncoding

.. autoclass:: LinearCombinationBlockEncoding

.. autoclass:: ProductBlockEncoding

Constructors
------------

.. list-table::
   :header-rows: 0
   :widths: 30 70

   * - :func:`~qrisp.block_encodings.BlockEncoding.from_array`
     - Constructs a BlockEncoding from a 2-D array.
   * - :func:`~qrisp.block_encodings.BlockEncoding.from_eye`
     - Constructs a BlockEncoding of a 2-D array with ones on the diagonal and zeros elsewhere.
   * - :func:`~qrisp.block_encodings.BlockEncoding.from_lcu`
     - Constructs a BlockEncoding from a sequence of unitaries using the Linear Combination of Unitaries (LCU) protocol.
   * - :func:`~qrisp.block_encodings.BlockEncoding.from_operator`
     - Constructs a BlockEncoding from an operator.
   * - :func:`~qrisp.block_encodings.BlockEncoding.from_foqcs_lcu_operator`
     - Constructs a BlockEncoding from an operator using the Fast One-Qubit-Controlled Select Linear Combination of Unitaries (FOQCS-LCU) protocol.
   * - :func:`~qrisp.block_encodings.BlockEncoding.from_foqcs_lcu_prep`
     - Constructs a BlockEncoding using the Fast One-Qubit-Controlled Select Linear Combination of Unitaries (FOQCS-LCU) protocol.
   * - :func:`~qrisp.block_encodings.BlockEncoding.from_eye`
     - Constructs a BlockEncoding of a 2-D array with ones on the diagonal and zeros elsewhere.
   * - :func:`~qrisp.block_encodings.BlockEncoding.from_projector`
     - Constructs a BlockEncoding of a projector.
   * - :func:`~qrisp.block_encodings.BlockEncoding.linear_combination`
     - Constructs a BlockEncoding from a sequence of block encodings using the Linear Combination of Unitaries (LCU) protocol.

.. toctree:: 
   :hidden:

   methods/from_array
   methods/from_eye
   methods/from_lcu
   methods/from_operator
   methods/from_foqcs_lcu_operator
   methods/from_foqcs_lcu_prep
   methods/from_projector
   methods/linear_combination

Utilities
---------

.. list-table::
   :header-rows: 0
   :widths: 30 70

   * - :func:`~qrisp.block_encodings.BlockEncoding.apply`
     - Applies the BlockEncoding unitary to the given operands.
   * - :func:`~qrisp.block_encodings.BlockEncoding.apply_rus`
     - Applies the BlockEncoding using :ref:`RUS`.
   * - :func:`~qrisp.block_encodings.BlockEncoding.chebyshev`
     - Returns a BlockEncoding representing $k$-th Chebyshev polynomial of the first kind applied to the operator.
   * - :func:`~qrisp.block_encodings.BlockEncoding.create_ancillas`
     - Returns a list of ancilla QuantumVariables for the BlockEncoding.
   * - :func:`~qrisp.block_encodings.BlockEncoding.dagger`
     - Returns a BlockEncoding representing the Hermitian conjugate of the operator.
   * - :func:`~qrisp.block_encodings.BlockEncoding.expectation_value`
     - Measures the expectation value of the operator using the Hadamard test protocol.
   * - :func:`~qrisp.block_encodings.BlockEncoding.qubitization`
     - Returns a BlockEncoding representing the qubitization walk operator.
   * - :func:`~qrisp.block_encodings.BlockEncoding.resources`
     - Estimate the quantum resources required for the BlockEncoding.

.. toctree::
   :hidden:

   methods/apply
   methods/apply_rus
   methods/chebyshev
   methods/create_ancillas
   methods/dagger
   methods/expectation_value
   methods/qubitization
   methods/resources

Arithmetic
----------

.. list-table::
   :header-rows: 0
   :widths: 30 70

   * - :func:`~qrisp.block_encodings.BlockEncoding.__add__`
     - Returns a BlockEncoding of the sum of two operators.
   * - :func:`~qrisp.block_encodings.BlockEncoding.__matmul__`
     - Returns a BlockEncoding of the product of two operators.
   * - :func:`~qrisp.block_encodings.BlockEncoding.__mul__`
     - Returns a BlockEncoding of the scaled operator.
   * - :func:`~qrisp.block_encodings.BlockEncoding.__neg__`
     - Returns a BlockEncoding of the negated operator.
   * - :func:`~qrisp.block_encodings.BlockEncoding.__sub__`
     - Returns a BlockEncoding of the difference between two operators.
   * - :func:`~qrisp.block_encodings.BlockEncoding.kron`
     - Returns a BlockEncoding of the Kronecker product (tensor product) of two operators.

.. toctree::
   :hidden:

   methods/add
   methods/matmul
   methods/mul
   methods/neg
   methods/sub
   methods/kron

Algorithms & Applications
-------------------------

.. list-table::
   :header-rows: 0
   :widths: 30 70

   * - :func:`~qrisp.block_encodings.BlockEncoding.inv`
     - Returns a BlockEncoding approximating the matrix inversion of the operator.
   * - :func:`~qrisp.block_encodings.BlockEncoding.mv_poly`
     - Returns a BlockEncoding of a non-commuting multivariate polynomial of several operators.
   * - :func:`~qrisp.block_encodings.BlockEncoding.poly`
     - Returns a BlockEncoding representing a polynomial transformation of the operator.
   * - :func:`~qrisp.block_encodings.BlockEncoding.pseudo_inv`
     - Returns a BlockEncoding approximating the threshold matrix pseudoinverse of the operator.
   * - :func:`~qrisp.block_encodings.BlockEncoding.sim`
     - Returns a BlockEncoding approximating Hamiltonian simulation of the operator.
   * - :func:`~qrisp.block_encodings.BlockEncoding.svt`
     - Returns a BlockEncoding representing a singular value transformation of the operator.

.. toctree::
   :hidden:

   methods/inv
   methods/mv_poly
   methods/poly
   methods/pseudo_inv
   methods/sim
   methods/svt
