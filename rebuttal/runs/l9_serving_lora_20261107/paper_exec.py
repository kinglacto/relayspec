"""Execute an UNCHANGED paper module with module-level names rebound between two of its own statements.

The paper's serving scripts compute their directory once at import (`R=Path(__file__).resolve().parent`) and read and
write everything below it (setup inputs, validation/, measurements/, results/). Running them in place on the node would
write into the paper's experiment directory. The e2a/L1 pattern (rebind module-level names before main()) cannot be
used for server.py, whose module body itself reads R/'setup/router' and builds the app.

run_module() therefore:
  1. parses the original file (path and sha256 pinned in common_l9.PAPER_FILES),
  2. executes the module body up to and including the LAST top-level statement that assigns one of `after`
     (e.g. 'R' and 'ROOT' in server.py, which are assigned on one line: R=...;ROOT=R.parents[1];MODE=...),
  3. rebinds the requested names (only names that already exist; values are logged in the cell's provenance),
  4. executes the remaining statements unchanged, with __name__ as requested (so `if __name__=='__main__':` runs).
The code objects are compiled from the original AST with filename = the original path. Nothing is added, removed or
reordered: split_points() + test_cpu.py T1 prove head + tail == the original module body for every file used.
"""
import ast
import sys
from pathlib import Path


def split_index(tree, after):
    idx = [i for i, node in enumerate(tree.body)
           if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in after for t in node.targets)]
    found = {t.id for i in idx for t in tree.body[i].targets if isinstance(t, ast.Name)}
    missing = set(after) - found
    if missing:
        raise RuntimeError(f'Names {sorted(missing)} are never assigned at module level')
    return max(idx)


def split_points(path, after):
    """Return (original AST, head Module, tail Module); head.body + tail.body is the original body, unchanged."""
    source = Path(path).read_text()
    tree = ast.parse(source, filename=str(path))
    i = split_index(tree, after)
    head = ast.Module(body=tree.body[:i + 1], type_ignores=[])
    tail = ast.Module(body=tree.body[i + 1:], type_ignores=[])
    return tree, head, tail


def run_module(path, rebind, after=('R',), name='__main__', argv=None):
    path = Path(path)
    _, head, tail = split_points(path, after)
    ns = {'__name__': name, '__file__': str(path), '__builtins__': __builtins__, '__package__': None}
    old_argv = sys.argv
    if argv is not None:
        sys.argv = [str(path)] + list(argv)
    try:
        exec(compile(head, str(path), 'exec'), ns)
        for key, value in rebind.items():
            if key not in ns:
                raise RuntimeError(f'{path.name}: cannot rebind {key!r}; it is not defined before the split point')
            ns[key] = value
        exec(compile(tail, str(path), 'exec'), ns)
    finally:
        sys.argv = old_argv
    return ns
