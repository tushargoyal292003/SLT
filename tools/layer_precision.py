#!/usr/bin/env python3
"""Verification paragraph of the final report: precision of every layer of the built pose engine.

Reads the --exportLayerInfo JSON that trtexec writes for an engine built with
--profilingVerbosity=detailed (results/m2/layerprec/build.log has the exact command) and counts the
layers whose every input and output tensor is FP16 ("Half"), by layer type. Layers that mix types are
listed by name; for the deployed engine they are the precision conversions at the network boundary.

  python3 tools/layer_precision.py results/m2/layerprec/layerinfo_rebuilt.json
"""
import json, sys
from collections import Counter

layers = json.load(open(sys.argv[1]))["Layers"]
fp16, mixed = Counter(), []
for l in layers:
    types = {t["Format/Datatype"].split()[0] for t in l.get("Inputs", []) + l.get("Outputs", [])}
    if types == {"Half"}:
        fp16[l["LayerType"]] += 1
    else:
        mixed.append((l["LayerType"], l["Name"], sorted(types)))
print(f"{len(layers)} layers, {sum(fp16.values())} entirely FP16")
for t, n in fp16.most_common():
    print(f"  {t:12s} {n}")
print(f"{len(mixed)} not entirely FP16:")
for t, name, types in mixed:
    print(f"  {t:12s} {types}  {name}")
