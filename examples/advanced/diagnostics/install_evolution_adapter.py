"""Materialize the sole adapter change inside a new H155 working copy."""
import hashlib
from pathlib import Path

SOURCE = '10084992600a12c4e4f49df038c7a07eacbea078d966d5b3cc6580eb8df27f68'


def create(stage):
    stage = stage.resolve()
    if (stage/'STARTED').exists() or (stage/'manifest.json').exists():
        raise RuntimeError('Expected a new unfrozen stage')
    source = (stage/'preflight/original-adapter.py').read_bytes()
    assert hashlib.sha256(source).hexdigest() == SOURCE
    text = source.decode('utf8')
    anchor = '    if _as_bool(config.framework_params.get("_quantile_logit", False)):'
    addition = '''    if "_h106_evidence" in config.framework_params:
        from examples.advanced.diagnostics.evolution_h106 import install as install_h106
        install_h106(config.framework_params["_h106_evidence"],
                     _as_bool(config.framework_params["_evolution_h106"]))
'''
    assert text.count(anchor) == 1
    dest = stage/'harness/frameworks/FEDOT/exec.py'
    assert dest.resolve().is_relative_to(stage)
    with dest.open('xb') as f:
        f.write(text.replace(anchor, addition+anchor).encode('utf8'))
    return hashlib.sha256(dest.read_bytes()).hexdigest()


if __name__ == '__main__':
    print(create(Path.cwd()))
