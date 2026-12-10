import importlib.util
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# expose examples/evaluate.py to the tests as `examples_eval`
spec = importlib.util.spec_from_file_location("examples_eval", ROOT / "examples" / "evaluate.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sys.modules["examples_eval"] = mod
