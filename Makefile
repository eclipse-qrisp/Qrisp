release-notes:
	python3 tools/prepare-release-changelog.py

# --ignore skips a file entirely (import-time failures).
# PennyLane/Catalyst modules fail at import: the converter imports PennyLane,
# and the two JAX modules call Catalyst's qjit.
CATALYST_IGNORES := \
	--ignore=tests/interface_tests/test_converter_qrisp_to_qml.py \
	--ignore=tests/jax_tests/test_catalyst_interface.py \
	--ignore=tests/jax_tests/test_qubit_array_fusion.py

# --deselect removes one collected test (lazy imports).
# PySCF is unavailable on Windows.
PYSCF_DESELECT := \
	--deselect=tests/operators_tests/test_pyscf_interface.py::test_pyscf_interface \
	--deselect=tests/operators_tests/test_fermionic_to_qubit.py::test_hamiltonian_H2 \
	--deselect=tests/operators_tests/test_VQE_electronic_structure.py::test_vqe_electronic_structure_H2 \
	--deselect=tests/operators_tests/test_VQE_electronic_structure.py::test_jasp_vqe_electronic_structure_H2 \
	--deselect=tests/jax_tests/test_jasp_hamiltonian_simulation.py::test_jasp_hamiltonian_simulation_H2

test-macos-intel:
	pytest tests/ $(CATALYST_IGNORES)

test-windows:
	pytest tests/ $(CATALYST_IGNORES) $(PYSCF_DESELECT)

.PHONY: release-notes test-macos-intel test-windows
