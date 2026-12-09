"""Static check (no Modal, no model): every local module that the 27B functions reach is shipped in their image.

Reads modal_steer.py's AST: the image27 definition's add_local_python_source names, and the imports inside the
functions that run on image27 (x0_fn, smoke27_fn, _engine27). Then follows imports recursively through local modules
(experiments/steer, experiments/atlas, experiments/valley-pilot), counting imports at any depth (inside functions too),
and asserts each local module reached is in the shipped list.

    python test_image.py
"""
import ast, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DIRS = [HERE, os.path.join(HERE, "..", "atlas"), os.path.join(HERE, "..", "valley-pilot")]
tree = ast.parse(open(os.path.join(HERE, "modal_steer.py"), encoding="utf-8").read())


def local(name):
    for d in DIRS:
        p = os.path.join(d, name + ".py")
        if os.path.exists(p):
            return p
    return None


def imports_of(node):
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Import):
            out |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
            out.add(n.module.split(".")[0])
    return out


shipped, roots, listed = None, set(), {}
for n in tree.body:  # module-level lists of names (X0_MODULES), for add_local_python_source(*X0_MODULES)
    if isinstance(n, ast.Assign) and isinstance(n.value, ast.List):
        for t in n.targets:
            if isinstance(t, ast.Name):
                listed[t.id] = [e.value for e in n.value.elts if isinstance(e, ast.Constant)]
for n in tree.body:
    if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "image27" for t in n.targets):
        for c in ast.walk(n.value):
            if isinstance(c, ast.Call) and getattr(c.func, "attr", None) == "add_local_python_source":
                shipped = {a.value for a in c.args if isinstance(a, ast.Constant)}
                for a in c.args:
                    if isinstance(a, ast.Starred) and isinstance(a.value, ast.Name):
                        shipped |= set(listed.get(a.value.id, []))
    if isinstance(n, ast.FunctionDef):
        uses27 = any(isinstance(d, ast.Call) and any(k.arg == "image" and getattr(k.value, "id", None) == "image27"
                                                     for k in d.keywords) for d in n.decorator_list)
        if (uses27 and n.name != "import_check_fn") or n.name == "_engine27":
            roots |= imports_of(n)
assert shipped, "image27's add_local_python_source not found"
seen, todo = set(), [m for m in roots if local(m)]
while todo:
    m = todo.pop()
    if m in seen:
        continue
    seen.add(m)
    for dep in imports_of(ast.parse(open(local(m), encoding="utf-8").read())):
        if local(dep) and dep not in seen:
            todo.append(dep)
missing = sorted(seen - shipped)
print("27B functions' local modules:", sorted(seen))
print("shipped in image27:", sorted(shipped))
print(("FAIL missing from image27: " + ", ".join(missing)) if missing else "PASS every reached local module is shipped")
sys.exit(1 if missing else 0)
