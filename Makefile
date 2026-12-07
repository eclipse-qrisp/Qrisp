release-notes:
	python3 tools/prepare-release-changelog.py

# Tests that cannot run without PennyLane/Catalyst: the converter imports
# PennyLane, and the two JAX modules call Catalyst's qjit.
CATALYST_IGNORES := \
	--ignore=tests/interface_tests/test_converter_qrisp_to_qml.py \
	--ignore=tests/jax_tests/test_catalyst_interface.py \
	--ignore=tests/jax_tests/test_qubit_array_fusion.py

test-macos-intel:
	pytest tests/ $(CATALYST_IGNORES)

test-windows:
	pytest tests/ $(CATALYST_IGNORES)

.PHONY: release-notes test-macos-intel test-windows
