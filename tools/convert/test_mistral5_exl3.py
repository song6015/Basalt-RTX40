"""CLI and byte parity for gateless Mistral 5 EXL3 packs."""
import json
import subprocess
import sys

import unittest

import numpy as np

try:
    import pytest
except ImportError:  # convert_tests discovers these with unittest in an environment without the pytest test group
    raise unittest.SkipTest("pytest-only module; the lint job's pytest run covers it")

import test_checkpoint_mistral5 as fixture
import exl3 as X
import mistral5_exl3 as A
from checkpoint_mistral5 import Geometry, Plan
from model_file import ModelFile


def checkpoint(root, uniform=False, mx=False):
    rng = np.random.default_rng(579)
    p = fixture.params()
    p["moe"].update(num_experts=5, expert_latent_dim=256)
    g = Geometry(p)
    rec = fixture.Recorder(p)
    Plan(rec, g, False)
    ts, matrices = {}, {}

    def add(stem, rows, cols, k):
        t = rng.integers(65536, size=(cols//16, rows//16, 8*k), dtype="<u2")
        u, v = (rng.normal(size=n).astype("<f2") for n in (cols, rows))
        matrices[stem] = (t, u, v)
        for part, dt, data in zip(("trellis", "suh", "svh", "mul1"), ("I16", "F16", "F16", "I32"),
                                  (t, u, v, np.array(X.MUL1_MULT, "<u4"))):
            ts[stem + "." + part] = dt, data

    for key, (types, shape) in rec.asked.items():
        if "qscale" in key:
            continue
        if key == "mtp_linear.weight":
            add("mtp.fc", *shape, 6)
            continue
        if key.startswith("layers."):
            key = "model.language_model." + key
        ts[key] = types[0], np.zeros(shape, "<u2" if types[0] == "BF16" else "<f4")
    for layer, prefix in enumerate(("model.language_model.layers.1", "model.layers.3", "mtp.layers.0")):
        for e in range(5):
            for j, shape in enumerate(((128, 256), (256, 128))):
                role = (("up_proj", "down_proj") if e % 2 else ("w1", "w2"))[j]
                stem = f"{prefix}.ffn.experts.{e}.{role}"
                if mx and layer == 2:
                    for part, div in (("weight", 2), ("weight_scale", 32)):
                        ts[stem + "." + part] = "U8", np.zeros((shape[0], shape[1]//div), "u1")
                else:
                    rate = 3 + layer if uniform else 4 + (e + j*(e == 0))
                    add(stem, *shape, rate)
    (root / "config.json").write_text(json.dumps(dict(model_type="nemochonk", text_config=p,
                                                      quantization_config=dict(quant_method="exl3"))))
    (root / "tekken.json").write_text(json.dumps(fixture.tekken()))
    fixture.write_safetensors(root / "model.safetensors", ts)
    return ts, matrices


def convert(root, *extra):
    out = root / "test.basalt"
    result = subprocess.run([sys.executable, str(fixture.HERE / "convert.py"), "--exl3", str(root),
                             "--workers", "2", "--out", str(out), *extra], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    pack = ModelFile(str(out))
    assert all(pack.verify(k) for k in pack.names())
    return pack


@pytest.mark.parametrize("uniform,mx", [(False, False), (True, True)])
def test_pack(tmp_path, uniform, mx):
    _, matrices = checkpoint(tmp_path, uniform, mx)
    pack = convert(tmp_path)
    data = pack.read("experts")
    meta = json.loads(pack.read("meta"))
    assert meta["exl3_codebook"] == "mul1" and sum(meta["expert_rate_counts"].values()) == 15
    # The EXL3 adapter forces the 5-draft MTP geometry ({"n_layers": 1, "depth": 5}) whenever MTP tensors are present.
    assert meta["gguf_kv"]["mistral5.nextn_depth"] == 5
    proj = meta["tensors"]["mtp.eh_proj"]
    # Since the native-EXL3-dense change, qualifying matrices ship as EXL3 dense slices (trellis strip | suh | svh)
    # that the runtime dequantizes on device, not as MXFP8 matrices.
    assert proj["type"] == "EXL3_K6"
    t, u, v = matrices["mtp.fc"]
    want = np.ascontiguousarray(t.transpose(1, 0, 2)).tobytes() + u.tobytes() + v.tobytes()
    assert pack.read("gguf")[proj["offset"]:proj["offset"]+proj["bytes"]] == want
    lines = iter(pack.read("experts.layout").decode().splitlines())
    assert next(lines) == (f"# experts v8: layer gu_type d_type offset slot_bytes up_type (n_expert 5, total {len(data)}; "
                           "blob [up | down | suh_u svh_u suh_d svh_d], gateless EXL3 mul1)")
    pos = 0
    refs = iter(m for k, m in matrices.items() if ".experts." in k)
    for layer in range(3):
        li, gu, d, offset, slot, up = map(int, next(lines).split())
        assert (li, offset, up) == (layer, pos, gu)
        if mx and layer == 2:
            assert (gu, d, slot) == (39, 39, 34816)
            pos += 5 * slot
            continue
        sizes = []
        for e in range(5):
            if uniform:
                u, down, size = gu, d, slot
            else:
                tag, *fields = next(lines).split()
                l, idx, u, down, ut, size = map(int, fields)
                assert (tag, l, idx, ut) == ("e", layer, e, u)
            assert size == 2048 * (u + down - 320) + 1536
            sizes.append(size)
            start = pos
            tiles = []
            for typ, n, k in ((u, 128, 256), (down, 256, 128)):
                count = n*k*(typ-160)//32
                tiles.append(np.frombuffer(data, "<u2", count, pos).reshape(n//16, k//16, -1).transpose(1, 0, 2))
                pos += 2*count
            for t in tiles:
                k, n = t.shape[0]*16, t.shape[1]*16
                a = np.frombuffer(data, "<f2", k, pos)
                b = np.frombuffer(data, "<f2", n, pos+2*k)
                pos += 2*(k+n)
                ref = next(refs)
                np.testing.assert_array_equal(t, ref[0])
                np.testing.assert_array_equal(X.weight(t, a, b), X.weight(*ref))
            assert pos == start + size
        assert max(sizes) == slot
    assert pos == len(data) and not list(lines)


@pytest.mark.parametrize("part", ["mul1", "suh", "svh"])
def test_invalid(tmp_path, part):
    ts, _ = checkpoint(tmp_path)
    key = next(k for k in ts if ".experts." in k and k.endswith("." + part))
    ts[key][1].flat[0] = 0 if part == "mul1" else np.inf
    fixture.write_safetensors(tmp_path / "model.safetensors", ts)
    with pytest.raises(A.S.ConvertError, match="mul1" if part == "mul1" else "non-finite"):
        ck = A.Checkpoint(tmp_path)
        A.job(next(A.Experts(ck, Geometry(ck.params)).jobs()))


def test_contract_sizes():
    for k2, expected in enumerate((601088, 797696, 994304, 1190912, 1387520, 1584128), 3):
        assert A.blob_bytes(768, 2048, 160+k2, 160+k2) == expected


def test_base_and_packed_mtp(tmp_path):
    ts, _ = checkpoint(tmp_path, mx=True)
    pack = convert(tmp_path)
    base = tmp_path / "test.basalt"
    dest = tmp_path / "other"
    dest.mkdir()
    (dest / "config.json").write_bytes((tmp_path / "config.json").read_bytes())
    for j in (1, 2):
        for suffix, part in (("weight", "weight"), ("weight_scale", "scale")):
            arrays = []
            for e in range(5):
                role = ("up_proj" if j == 1 else "down_proj") if e % 2 else f"w{j}"
                arrays.append(ts.pop(f"mtp.layers.0.ffn.experts.{e}.{role}.{suffix}")[1])
            ts[f"mtp_layers.0.ffn.experts_w{j}_{part}"] = "U8", np.stack(arrays)
    fixture.write_safetensors(dest / "model.safetensors", ts)
    other = convert(dest, "--base", str(base))
    for section in pack.names():
        if section != "meta":
            assert pack.read(section) == other.read(section)
    assert json.loads(pack.read("meta"))["gguf_kv"] == json.loads(other.read("meta"))["gguf_kv"]


def test_embedding_and_compact_names(tmp_path):
    ts, _ = checkpoint(tmp_path)
    del ts["tok_embeddings.weight"]
    rows = np.zeros((8, 33), "<u2")
    rows[:, 0] = 0x3c00
    signs = np.ones((1, 256), "<f2")
    ts["model.embed_tokens.trellis"] = "I16", rows
    ts["model.embed_tokens.signs"] = "F16", signs
    fixture.write_safetensors(tmp_path / "model.safetensors", ts)
    ck = A.Checkpoint(tmp_path)
    ck.need("tok_embeddings.weight", "BF16", [8, 256])
    assert ck.raw("tok_embeddings.weight") == A.bf16(X.embedding_rows(rows, signs))
    p = fixture.params()
    p["hybrid_layer_pattern"] = "M-*EME"
    g = Geometry(p)
    for src, dst in (("0.ffn.w1.trellis", "1.ffn.ffn.w1.trellis"),
                     ("1.mixer.indexer_wq_b.weight", "2.attention.indexer.wq_b.weight"),
                     ("2.ffn.shared_w2.trellis", "4.shared_experts.w2.trellis"),
                     ("2.ffn.experts.1.up_proj.trellis", "4.experts.1.w1.trellis")):
        assert A.canonical("model.layers." + src, g, True) == "layers." + dst


def test_index_overlay_avoids_duplicate_and_ambiguous(tmp_path):
    ts, _ = checkpoint(tmp_path)
    # Place an overlay shard holding a BF16/F32 override of mtp.norm.weight while the base shard
    # keeps an older copy under the same key (unreferenced once weight_map points to the overlay).
    norm_vals = np.full(ts["mtp_norm.weight"][1].shape, 2.5, "<f4")
    overlay_ts = {"mtp.norm.weight": ("F32", norm_vals)}
    fixture.write_safetensors(tmp_path / "mtp-s125-bf16-overlay.safetensors", overlay_ts)
    weight_map = {k: "model.safetensors" for k in ts if k != "mtp_norm.weight"}
    weight_map["mtp.norm.weight"] = "mtp-s125-bf16-overlay.safetensors"
    ts_with_extra = dict(ts)
    ts_with_extra["mtp.norm.weight"] = ("F32", np.zeros_like(norm_vals))
    fixture.write_safetensors(tmp_path / "model.safetensors", ts_with_extra)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    ck = A.Checkpoint(tmp_path)
    np.testing.assert_array_equal(ck.values("mtp_norm.weight"), norm_vals)
    assert "mtp_linear.weight" not in ck.t
    assert "mtp.fc.trellis" not in ck.t
    assert "mtp_linear.trellis" in ck.t


def test_exl3_vision(tmp_path):
    rng = np.random.default_rng(583)
    ts, matrices = checkpoint(tmp_path)
    p = json.loads((tmp_path / "config.json").read_text())["text_config"]
    ve = p["vision_encoder"]
    W, F, ps, m = ve["hidden_size"], ve["intermediate_size"], ve["patch_size"], ve["spatial_merge_size"]
    text_cfg = {k: v for k, v in p.items() if k != "vision_encoder"}
    vision_cfg = {k: v for k, v in ve.items() if k not in ("spatial_merge_size", "image_token_id", "image_break_token_id", "image_end_token_id", "max_image_size")}
    vision_cfg["image_size"] = ve["max_image_size"]
    (tmp_path / "config.json").write_text(json.dumps(dict(
        model_type="nemochonk", text_config=text_cfg, vision_config=vision_cfg,
        spatial_merge_size=ve["spatial_merge_size"], image_token_id=ve["image_token_id"],
        image_break_token_id=ve["image_break_token_id"], image_end_token_id=ve["image_end_token_id"],
        quantization_config=dict(quant_method="exl3"))))

    def add6(stem, rows, cols):
        t = rng.integers(65536, size=(cols // 16, rows // 16, 96), dtype="<u2")
        u, v = (rng.normal(scale=0.05, size=n).astype("<f2") for n in (cols, rows))
        matrices[stem] = (t, u, v)
        for part, dt, data in zip(("trellis", "suh", "svh", "mul1"), ("I16", "F16", "F16", "I32"),
                                  (t, u, v, np.array(X.MUL1_MULT, "<u4"))):
            ts[stem + "." + part] = dt, data

    patch = rng.normal(scale=0.05, size=(W, 3, ps, ps)).astype("<f2")
    merger = rng.normal(scale=0.05, size=(W, W * m * m)).astype("<f2")
    ts["model.vision_tower.patch_conv.weight"] = "F16", patch
    ts["model.vision_tower.ln_pre.weight"] = "BF16", np.full((W,), 0x3F80, "<u2")
    ts["model.multi_modal_projector.pre_mm_projector_norm.weight"] = "BF16", np.full((W,), 0x3F80, "<u2")
    ts["model.multi_modal_projector.patch_merger.weight"] = "F16", merger
    for l in range(ve["num_hidden_layers"]):
        pfx = f"model.vision_tower.layers.{l}"
        ts[f"{pfx}.attention_norm.weight"] = "BF16", np.full((W,), 0x3F80, "<u2")
        ts[f"{pfx}.ffn_norm.weight"] = "BF16", np.full((W,), 0x3F80, "<u2")
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            add6(f"{pfx}.attention.{proj}", W, W)
        add6(f"{pfx}.feed_forward.w1", F, W)
        add6(f"{pfx}.feed_forward.w3", F, W)
        add6(f"{pfx}.feed_forward.w2", W, F)
    add6("model.multi_modal_projector.w_in", p["dim"], W)
    add6("model.multi_modal_projector.w_out", p["dim"], p["dim"])
    fixture.write_safetensors(tmp_path / "model.safetensors", ts)

    pack = convert(tmp_path)
    meta = json.loads(pack.read("meta"))
    kv, tens, gguf = meta["gguf_kv"], meta["tensors"], pack.read("gguf")
    assert kv["mistral5.vision.block_count"] == ve["num_hidden_layers"]
    assert kv["mistral5.vision.image_size"] == ve["max_image_size"]
    assert tens["v.blk.0.attn_qkv"]["type"] == "BF16" and tens["v.blk.0.attn_qkv"]["how"] == "exl3_bf16"
    assert tens["v.adapter_in"]["how"] == "exl3_bf16" and tens["v.patch_embd"]["how"] == "bf16"
    pe = tens["v.patch_embd"]
    assert gguf[pe["offset"]:pe["offset"] + pe["bytes"]] == A.bf16(patch.astype(np.float32))
    qkv = tens["v.blk.0.attn_qkv"]
    want_qkv = b"".join(A.bf16(X.weight(*matrices[f"model.vision_tower.layers.0.attention.{q}"]).T)
                        for q in ("q_proj", "k_proj", "v_proj"))
    assert gguf[qkv["offset"]:qkv["offset"] + qkv["bytes"]] == want_qkv
