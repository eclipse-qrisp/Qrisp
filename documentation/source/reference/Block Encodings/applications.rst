.. _block_encodigns_applications:

Algorithms & Applications
=========================

.. currentmodule:: qrisp.block_encodings

Utilizing block-encodings as programming abstraction -- in principle -- enables the realization of a vast array of fundamental tasks in quantum computation :cite:p:`martyn2021grand`.
Through (Generalized) Quantum Signal Processing (QSP) :cite:p:`motlagh2024generalized` and its derivatives Quantum Eigenvalue Transform (QET) and Quantum Singular Value Transformation (QSVT) :cite:p:`gilyen2019quantum`, :cite:p:`sunderhauf2023generalized`,
diverse algorithms -- ranging from Hamiltonian simulation to linear systems solvers -- can be expressed as polynomial transformations of a block-encoded matrix.

While it serves as a powerful toolbox for designing algorithms with rigorous performance bounds, its practical viability depends heavily on the specific application and the underlying hardware constraints. 
In many scenarios, established alternatives remain highly competitive: for example, Trotter-Suzuki decompositions are often more straightforward for near-term Hamiltonian simulation, 
variational methods may be better suited for noisy hardware, and traditional Quantum Phase Estimation (QPE) remains a standard for Shor's algorithm. 
Ultimately, block-encodings should be viewed as a modular and expressive language that complements, rather than replaces, the existing suite of quantum algorithmic strategies.

Key applications of block-encodings are:

- **Matrix Inversion:** Solves the Quantum Linear Systems Problem (QLSP) by applying a polynomial transformation approximating :math:`1/x` to the eigenvalues of an encoded matrix :cite:p:`childs2017quantum`.
  See :func:`~qrisp.block_encodings.BlockEncoding.inv`.

- **Threshold Matrix Pseudoinverse:** : Approximates the pseudoinverse of a matrix by ignoring singular values below a specified threshold.
  In ill-conditioned linear systems, tiny singular values amplify noise and cause large numerical errors; discarding them trades a small amount of exact accuracy for a significantly more stable solution.
  In Quantum Machine Learning (QML), this thresholding acts as a powerful regularizer that prevents models from overfitting to noisy data. :cite:p:`martyn2021grand`
  See :func:`~qrisp.block_encodings.BlockEncoding.pseudo_inv`.

- **Ground State Preparation:** Efficiently prepares eigenstates using eigenstate filtering -- applying a polynomial that acts as a band-pass filter on the spectrum of the Hamiltonian.
  See :func:`~qrisp.block_encodings.BlockEncoding.poly`.

- **Hamiltonian Simulation:** Implements time-evolution :math:`e^{-iHt}` by approximating the exponential function with a low-degree polynomial :cite:p:`low2019hamiltonian`.
  See :func:`~qrisp.block_encodings.BlockEncoding.sim`.


.. list-table::
   :header-rows: 0
   :widths: 30 70

   * - :func:`~qrisp.block_encodings.BlockEncoding.inv`
     - Returns a BlockEncoding approximating the matrix inversion of the operator.
   * - :func:`~qrisp.block_encodings.BlockEncoding.poly`
     - Returns a BlockEncoding representing a polynomial transformation of the operator.
   * - :func:`~qrisp.block_encodings.BlockEncoding.pseudo_inv`
     - Returns a BlockEncoding approximating the threshold matrix pseudoinverse of the operator.
   * - :func:`~qrisp.block_encodings.BlockEncoding.sim`
     - Returns a BlockEncoding approximating Hamiltonian simulation of the operator.
   * - :func:`~qrisp.block_encodings.BlockEncoding.svt`
     - Returns a BlockEncoding representing a singular value transformation of the operator.

**References**

To understand the theoretical framework underpinning these algorithms, refer to the following seminal works:

.. bibliography::
   :filter: docname in docnames

