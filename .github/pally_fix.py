import pathlib

p = pathlib.Path("tests/jax_tests/test_dynamic_mcx.py")
t = p.read_text(encoding="utf-8")
old = "\n\n\n\ndef test_jasp_string_ctrl_state_for_mcx"
if t.count(old) != 1:
    raise SystemExit(f"expected 1 match, found {t.count(old)}")
p.write_text(t.replace(old, "\n\n\ndef test_jasp_string_ctrl_state_for_mcx"), encoding="utf-8")
print("fixed blank lines")
