"""Trace possible self-attention dependencies in the FastWAM LIBERO configurations.

An independent block-level model of the masks by The FastWAM Authors (MIT, 2026).
A path follows reads from a query to an input. This tool never loads a network.
"""

import argparse
from collections import deque
import json

VARIANTS = ("fastwam", "optional-first", "optional-idm")
STAGES = ("train", "infer")
TOKENS = {"C": 98, "F": 196, "N0": 98, "N+": 196, "T0": 98, "T+": 196, "G": 196, "A": 32}


def read_graph(variant, stage, open_current=False):
    """Return query -> readable groups, in sequence order for one sample."""
    if variant not in VARIANTS or stage not in STAGES:
        raise ValueError("Unknown variant or stage")
    if open_current and (stage != "train" or variant == "optional-idm"):
        raise ValueError("--open-current needs a first-frame training path")
    graph = {}

    def video(current, future, expose=False):
        graph[current] = (current, future) if expose else (current,)
        graph[future] = (current, future)

    if stage == "train" and variant != "fastwam":
        # The noisy video target and teacher conditioning are distinct token streams.
        video("N0", "N+")
        video("T0", "T+", open_current)
        graph["A"] = ("T0", "T+", "A") if variant == "optional-idm" else ("T0", "A")
    elif stage == "train":
        video("C", "F", open_current)
        graph["A"] = ("C", "A")
    elif variant == "optional-idm":
        # Only the second stage, after generating the future latents.
        video("C", "G")
        graph["A"] = ("C", "G", "A")
    else:
        graph.update(C=("C",), A=("C", "A"))
    return graph


def paths(graph, layers, query="A"):
    """Find shortest read paths within a depth budget, allowing residual carry."""
    if layers < 0:
        raise ValueError("Layer count must be non-negative")
    found = {query: [query]}
    queue = deque([query])
    while queue:
        node = queue.popleft()
        path = found[node]
        if len(path) - 1 >= layers:
            continue
        for source in graph[node]:
            if source not in found:
                found[source] = path + [source]
                queue.append(source)
    return found


def describe(variant, stage, layers=30, open_current=False):
    graph = read_graph(variant, stage, open_current)
    groups = list(graph)
    return {
        "variant": variant,
        "stage": stage,
        "layers": layers,
        "counterfactual": open_current,
        "groups": groups,
        "tokens": [TOKENS[group] for group in groups],
        "one_layer_mask": [[int(k in graph[q]) for k in groups] for q in groups],
        "action_read_paths": paths(graph, layers),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, default="fastwam")
    parser.add_argument("--stage", choices=STAGES, default="train")
    parser.add_argument("--layers", type=int, default=30, help="Residual block depth (default 30)")
    parser.add_argument("--open-current", action="store_true",
                        help="Counterfactual training change: let the conditioning first frame read future tokens")
    parser.add_argument("--json", action="store_true", help="Print the block matrix and shortest action read paths")
    args = parser.parse_args(argv)
    try:
        result = describe(args.variant, args.stage, args.layers, args.open_current)
    except ValueError as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, indent=2))
        return
    note = " [counterfactual]" if args.open_current else ""
    print(f"{args.variant} / {args.stage}{note} | {sum(result['tokens'])} tokens | symbolic dependencies")
    print("One layer, query rows read key columns (1 = allowed)")
    print("  Q " + "".join(f"{group:>4}" for group in result["groups"]))
    for group, row in zip(result["groups"], result["one_layer_mask"]):
        print(f"{group:>3} " + "".join(f"{v:>4}" for v in row))
    print(f"Shortest read paths from A within {args.layers} layers")
    for group in result["groups"]:
        path = result["action_read_paths"].get(group)
        print(f"  {group:>2}  " + (" reads ".join(path) if path else "unreachable"))


if __name__ == "__main__":
    main()
