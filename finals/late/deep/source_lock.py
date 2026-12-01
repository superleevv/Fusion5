"""Check the pinned NineToothed compiler package using the original Git blob identities."""
import hashlib
import json
from pathlib import Path


def verify(root):
    lock = json.loads(Path(__file__).with_name("nt-source.json").read_text())
    package = root / "src/ninetoothed"
    files = {p.relative_to(root).as_posix(): p for p in package.rglob("*")
             if p.is_file() and "__pycache__" not in p.parts}
    if files.keys() != lock["blobs"].keys():
        raise ValueError("offline NineToothed source inventory differs from pinned package")
    for name, file in files.items():
        data = file.read_bytes().replace(b"\r\n", b"\n")
        blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
        if file.is_symlink() or blob != lock["blobs"][name]:
            raise ValueError(f"offline NineToothed source content differs: {name}")
    return lock["commit"]
