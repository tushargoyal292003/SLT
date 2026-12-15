#!/usr/bin/env python3
"""Table I of the final report: parameters and MACs of the pose network and the translator.

  pose     python3 tools/count_params_macs.py pose --onnx models/rtmw/rtmw-l-m_256x192.onnx
           (needs the `onnx` and `onnxruntime` packages). Conv MACs = output elements x (C_in / groups) x kH x kW;
           MatMul/Gemm MACs = output elements x the reduced dimension. Batch 1, 3x256x192 input.
  model    python3 tools/count_params_macs.py model --ckpt weights/openasl_pose_only_slt.pth \
               --mt5 weights/mt5-base
           python3 tools/count_params_macs.py model --ckpt weights/openasl_pose_only_slt_pruned_traindev.pth \
               --mt5 weights/mt5-base-openasl-pruned-26025
           Parameters are the loaded model's unique parameters (the shared hand encoder counted once).
           MACs count linear layers only. Encoder: per input position. Decoder: per generated token,
           self-attention q/k/v/o, cross-attention q/o (cross k/v are computed once per sentence over
           the encoder output, not per token), the gated FFN, and the output projection.
"""
import argparse, os, sys


def pose_macs(onnx_path):
    import onnx
    from onnx import shape_inference, numpy_helper
    m = onnx.load(onnx_path)
    # fix a dynamic batch dimension to 1 before inference of shapes
    for inp in m.graph.input:
        d = inp.type.tensor_type.shape.dim
        if d and not d[0].dim_value:
            d[0].dim_value = 1
    m = shape_inference.infer_shapes(m, data_prop=True)
    shapes = {}
    for vi in list(m.graph.value_info) + list(m.graph.output) + list(m.graph.input):
        shapes[vi.name] = [x.dim_value for x in vi.type.tensor_type.shape.dim]
    inits = {i.name: list(i.dims) for i in m.graph.initializer}
    shapes.update(inits)
    params = sum(int(__import__("numpy").prod(d)) for d in inits.values())

    def numel(s):
        n = 1
        for x in s:
            n *= x
        return n

    # A few MatMuls in the SimCC head follow a Reshape whose target shape is computed at run time,
    # so static inference leaves them unknown. Run the graph once with onnxruntime and read those
    # tensors' shapes. Only shapes are read; the input is all zeros because this network's shapes
    # do not depend on pixel values, and no output value is used.
    missing = [t for n in m.graph.node if n.op_type in ("MatMul", "Gemm")
               for t in (n.input[0], n.output[0]) if not shapes.get(t) or 0 in shapes[t]]
    if missing:
        import numpy as np, onnxruntime as ort
        probe = onnx.ModelProto(); probe.CopyFrom(m)
        known = {o.name for o in probe.graph.output}
        for t in dict.fromkeys(missing):
            if t not in known:
                probe.graph.output.append(onnx.helper.make_empty_tensor_value_info(t))
        sess = ort.InferenceSession(probe.SerializeToString(), providers=["CPUExecutionProvider"])
        names = [o.name for o in sess.get_outputs()]
        vals = sess.run(None, {sess.get_inputs()[0].name: np.zeros((1, 3, 256, 192), np.float32)})
        for nme, v in zip(names, vals):
            shapes[nme] = list(v.shape)

    conv = mm = 0
    for node in m.graph.node:
        if node.op_type == "Conv":
            w = shapes[node.input[1]]           # [C_out, C_in/groups, kH, kW]
            out = shapes.get(node.output[0])
            if not out or 0 in out:
                sys.exit(f"no shape for {node.output[0]}")
            conv += numel(out) * w[1] * w[2] * w[3]
        elif node.op_type in ("MatMul", "Gemm"):
            a = shapes.get(node.input[0])
            out = shapes.get(node.output[0])
            if not a or not out or 0 in out:
                sys.exit(f"no shape for {node.name}")
            k = a[-1]
            if node.op_type == "Gemm":
                for at in node.attribute:
                    if at.name == "transA" and at.i:
                        k = a[0]
            mm += numel(out) * k
    print(f"pose network {os.path.basename(onnx_path)}: {params/1e6:.1f} M params, "
          f"{(conv+mm)/1e9:.2f} GMACs/frame ({conv/1e9:.2f} conv, {mm/1e9:.2f} matmul)")


def model_stats(ckpt, mt5):
    import torch
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from unisign.model import load_model
    out = load_model(ckpt, mt5, device="cpu", dtype=torch.float32)
    model = out[0] if isinstance(out, tuple) else out
    params = sum(p.numel() for p in model.parameters())   # parameters() yields shared tensors once
    t5 = model.mt5_model if hasattr(model, "mt5_model") else model.mt5
    c = t5.config
    d, f, inner = c.d_model, c.d_ff, c.num_heads * c.d_kv
    ffn = (2 if c.is_gated_act else 1) * d * f + f * d
    enc = c.num_layers * (4 * d * inner + ffn)
    dec_layers = c.num_decoder_layers * (4 * d * inner + 2 * d * inner + ffn)
    head = t5.lm_head.weight.shape[0] * t5.lm_head.weight.shape[1]
    print(f"translator {os.path.basename(ckpt)} + {os.path.basename(mt5.rstrip('/'))}: "
          f"{params/1e6:.1f} M params, vocabulary {t5.lm_head.weight.shape[0]:,}")
    print(f"  encoder {enc/1e6:.1f} M MACs per input position")
    print(f"  decoder {(dec_layers+head)/1e6:.1f} M MACs per generated token, "
          f"of which output projection {head/1e6:.1f} M")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("pose"); p.add_argument("--onnx", required=True)
    q = sub.add_parser("model"); q.add_argument("--ckpt", required=True); q.add_argument("--mt5", required=True)
    a = ap.parse_args()
    if a.what == "pose":
        pose_macs(a.onnx)
    else:
        model_stats(a.ckpt, a.mt5)
