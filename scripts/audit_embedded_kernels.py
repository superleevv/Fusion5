"""Audit embedded Fusion5 device objects without a GPU."""

import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INDEXED = ROOT / (
    "InfiniLM/csrc/models/minimax_h3/"
    "indexed_objects.hpp"
)

R31 = ROOT / (
    "InfiniCore/src/infinicore/ops/"
    "multi_head_attention/hygon/r31_adapter.hpp"
)

MROPE = ROOT / (
    "InfiniCore/src/infiniop/ops/"
    "mrope/finals_v3/mrope_v3_object.hpp"
)

EXPECTED = {
    INDEXED: {
        "Indexed AdaLN W2":
            "4aaba7746474e4ddcd06aca3d81cbf42c899f22f088ce1c8bf910f893b258f49",
        "Gated Residual W2":
            "f1742df66367cbbbad576629182384c5ec95bd9115044a95d528eb31f3caec49",
    },
    R31: {
        "R31 Scale-Softmax W8":
            "dba275848eaca4c7120481ff0a936e01201f900fbaea3427d6d50bab33ed3068",
    },
}


def extract_objects(header):
    source = header.read_text()

    for match in re.finditer(r"\{([^{}]*)\}", source):
        body = match.group(1).strip()

        if not re.match(r"(127|0[xX]7[fF])\s*,", body):
            continue

        try:
            data = bytes(
                int(item.strip(), 0)
                for item in body.rstrip(",").split(",")
                if item.strip()
            )
        except ValueError:
            continue

        if data.startswith(b"\x7fELF"):
            yield data


def inventory(header):
    if not header.is_file():
        raise FileNotFoundError(header)

    objects = list(extract_objects(header))

    if not objects:
        raise RuntimeError(
            f"No numeric ELF arrays found: {header}"
        )

    print("\nHEADER:", header.relative_to(ROOT))

    hashes = set()

    for index, data in enumerate(objects):
        digest = hashlib.sha256(data).hexdigest()
        hashes.add(digest)

        print(
            "OBJECT:", index,
            "BYTES:", len(data),
            "SHA256:", digest
        )

    return hashes


def main():
    for header, expected in EXPECTED.items():
        hashes = inventory(header)

        for name, digest in expected.items():
            if digest not in hashes:
                raise RuntimeError(
                    f"Expected device object missing: {name}\n"
                    f"Expected SHA256: {digest}"
                )

            print("[MATCH]", name)

    if MROPE.is_file():
        inventory(MROPE)
        print("[FOUND] Generated MRoPE device object")
    else:
        print(
            "\n[EXPECTED] MRoPE W1 will be generated "
            "by prepare_mrope.sh on the DCU platform"
        )

    print("\nEMBEDDED_KERNEL_INVENTORY_PASS")


if __name__ == "__main__":
    main()
