"""Load CPU components even when graph and CLI dependencies are unavailable."""

import ast
from importlib.util import find_spec
from pathlib import Path
import sys
import types


def load_source(repo, name, relative_path, omit=(), **namespace):
    """Execute actual repository code, dropping only unused external imports."""
    path = repo / relative_path
    source = ast.parse(path.read_text(), filename=str(path))
    source.body = [
        node for node in source.body
        if not (
            isinstance(node, ast.ImportFrom) and node.module in omit
            or isinstance(node, ast.Import) and any(alias.name in omit for alias in node.names)
        )
    ]
    module = types.ModuleType(name)
    module.__file__ = str(path)
    module.__dict__.update(namespace)
    sys.modules[name] = module
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def load_components(repo):
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / "env" / "SE3Transformer"))
    from rfdiffusion.inference import __path__ as inference_path

    assert Path(inference_path[0]).resolve() == repo / "rfdiffusion" / "inference"
    graph_and_cli = ("dgl", "e3nn", "opt_einsum", "hydra", "omegaconf", "pyrsistent")
    missing = [name for name in graph_and_cli if find_spec(name) is None]
    if not missing:
        from rfdiffusion.inference import model_runners, utils
        return model_runners, utils, "normal imports"

    # Graph construction and Hydra entry points are outside the component tests.
    # All tested computation, including all-atom coordinates and diffusion, is
    # sourced from the checkout. Install the normal RFdiffusion stack for the
    # optional full-inference test.
    import torch

    load_source(
        repo, "rfdiffusion.util_module", "rfdiffusion/util_module.py",
        omit=("dgl", "opt_einsum"), einsum=torch.einsum,
    )
    load_source(
        repo, "rfdiffusion.inference.symmetry", "rfdiffusion/inference/symmetry.py",
        omit=("pyrsistent",),
    )
    utils = load_source(
        repo, "rfdiffusion.inference.utils", "rfdiffusion/inference/utils.py",
        omit=("omegaconf", "rfdiffusion.inference"), DictConfig=object,
    )
    model_runners = load_source(
        repo, "rfdiffusion.inference.model_runners", "rfdiffusion/inference/model_runners.py",
        omit=("omegaconf", "hydra.core.hydra_config", "rfdiffusion.RoseTTAFoldModel"),
        DictConfig=object,
    )
    utils.model_runners = model_runners
    return model_runners, utils, f"CPU source imports (unavailable: {', '.join(missing)})"
