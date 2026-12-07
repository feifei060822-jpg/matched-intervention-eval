"""Normalize the externally obtained 2003-04-10 Abilene topology for replay."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = "https://www.cs.utexas.edu/~yzhang/research/AbileneTM/topo-2003-04-10.txt"
EXPECTED = "333d9723f8bc2195d66fe0bd20b76393148283056c76bd392a38549302ca8bb3"


def make(raw):
    links = False
    directed = {}
    for line in raw.splitlines():
        line = line.strip()
        if line == "link":
            links = True
            continue
        if not links or not line or line.startswith("#"):
            continue
        a, b, _capacity, weight = line.split()
        a, b = ("ATLAM5" if v == "ATLA-M5" else v for v in (a, b))
        if (a, b) in directed or a == b:
            raise ValueError("Duplicate edge or self-loop in topology")
        directed[a, b] = int(weight)
    if len(directed) != 30 or any(w <= 0 or directed.get((b, a)) != w for (a, b), w in directed.items()):
        raise ValueError("Incorrect size, weight, or symmetry in topology")
    edges = [json.dumps([a, b, w]) for (a, b), w in sorted(directed.items()) if a < b]
    text = ("{\n" + f'  "source": "{SOURCE}",\n' + '  "description": "Archival symmetric OSPF cost graph. '
            'ATLA-M5 is renamed ATLAM5 to match SNDlib. These values are costs, not link capacities.",\n'
            '  "undirected_costs": [\n' + ',\n'.join('    ' + ', '.join(edges[i:i+3])
                                                     for i in range(0, len(edges), 3)) + '\n  ]\n}\n')
    encoded = text.encode("utf-8")
    if hashlib.sha256(encoded).hexdigest() != EXPECTED:
        raise ValueError("Normalized graph does not match the experiment receipt")
    return encoded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("topology", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "revision_20261127/abilene_graph.json")
    args = parser.parse_args()
    result = make(args.topology.read_text(encoding="utf-8-sig"))
    with args.out.open("xb") as out:
        out.write(result)
    print(f"{args.out.name} SHA-256 {EXPECTED}")


if __name__ == "__main__":
    main()
