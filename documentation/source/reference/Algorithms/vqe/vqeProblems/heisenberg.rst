.. _VQEHeisenberg:

VQE Heisenberg model
====================

.. currentmodule:: qrisp.vqe.problems.heisenberg

We provide an implementation of the Variational Quantum Eigensolver for Heisenberg models following :cite:t:`bosse2022probing` and :cite:t:`kattemolle2022variational`.

Heisenberg problem
------------------

.. autofunction:: heisenberg_problem

Hamiltonian
-----------

.. autofunction:: create_heisenberg_hamiltonian

Ansatz
------

.. autofunction:: create_heisenberg_ansatz

.. autofunction:: create_heisenberg_init_function

**References**

.. bibliography::
   :filter: docname in docnames
