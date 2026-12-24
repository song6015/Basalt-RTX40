"""NemoChonk EXL3 input adapter for the Mistral 5 pack writer."""
from collections import Counter
import json
import mmap
import os
from pathlib import Path
import re

import numpy as np

import checkpoint_mistral5 as M
import exl3 as X
import exl3_checkpoint as E
import model_sections as S
from model_file import ModelFile


def hf_params(c, root=None):
    """Expand HF's flattened text config into the consolidated geometry."""
    p = dict(c)
    if "moe" not in p:
        for group in ("gdp", "dsa", "moe"):
            p[group] = {k.removeprefix(group + "_"): v for k, v in c.items() if k.startswith(group + "_")}
        p["moe"].update(shortcut_moe_pos1=c["moe_shortcut_pos1"], renorm_strategy="NORMALIZED_SIGMOID")
        p["gdp"].update(output_gate="mamba2", decay=dict(activation="softplus", lower_bound=c.get("gdp_decay_lower_bound")))
        p.update(dim=c["hidden_size"], hidden_dim=c["intermediate_size"], norm_eps=c["rms_norm_eps"],
                 n_heads=c["num_attention_heads"], n_kv_heads=c["num_key_value_heads"],
                 n_layers=len(c["hybrid_layer_pattern"]), layer_naming_convention="megatron", nope="nope",
                 residual=dict(wide_residual=dict(num_residuals=c["wide_residual_num_streams"],
                                                  retention=dict(max_forget=c["wide_residual_max_forget"]))))
    if "vision_encoder" not in p and isinstance(root, dict) and root.get("vision_config"):
        ve = dict(root["vision_config"])
        ve.setdefault("max_image_size", ve.get("image_size", 1540))
        for k in ("spatial_merge_size", "image_token_id", "image_break_token_id", "image_end_token_id"):
            if k not in ve and k in root:
                ve[k] = root[k]
        p["vision_encoder"] = ve
    return p


def canonical(key, g, compact):
    key = key.removeprefix("model.").removeprefix("language_model.").replace("mtp.layers.", "mtp_layers.")
    roots = {
        "embed_tokens": "tok_embeddings",
        "lm_head": "output",
        "mtp.fc": "mtp_linear",
        "mtp.eh_proj": "mtp_linear",
        "mtp.pre_fc_norm_embedding": "mtp_norm_e",
        "mtp.pre_fc_norm_hidden": "mtp_norm_h",
        "mtp.norm": "mtp_norm",
        "vision_tower.patch_conv": "vision_encoder.patch_conv",
        "vision_tower.ln_pre": "vision_encoder.ln_pre",
        "multi_modal_projector.pre_mm_projector_norm": "pre_mm_projector_norm",
        "multi_modal_projector.patch_merger": "patch_merger.merging_layer",
        "multi_modal_projector.w_in": "vision_language_adapter.w_in",
        "multi_modal_projector.w_out": "vision_language_adapter.w_out",
    }
    for src, dst in roots.items():
        if key.startswith(src + "."):
            return dst + key[len(src):]
    if key.startswith("vision_tower.layers."):
        key = "vision_encoder.transformer.layers." + key[len("vision_tower.layers."):]
        for src, dst in ((".attention.q_proj.", ".attention.wq."), (".attention.k_proj.", ".attention.wk."),
                         (".attention.v_proj.", ".attention.wv."), (".attention.o_proj.", ".attention.wo.")):
            key = key.replace(src, dst)
        return key
    match = re.fullmatch(r"(mtp_layers|layers)\.(\d+)\.(.*)", key)
    if not match:
        return key
    group, idx, tail = match.groups()
    i = int(idx)
    if compact and group == "layers":
        i = g.mixers[i]
        if g.pattern[i+1:i+2] == "-" and tail.startswith("ffn"):
            i += 1
    if tail.startswith("mixer."):
        _, role, *rest = tail.split(".")
        role = {"q_proj": "wq", "k_proj": "wk", "v_proj": "wv", "o_proj": "wo", "o_gate_proj": "wo_gate",
                "decay_proj": "w_decay", "beta_proj": "w_beta", "A_log": "decay.A_log",
                "dt_bias": "decay.dt_bias"}.get(role, role)
        if role.startswith("indexer_"):
            role = "indexer." + role[8:]
        tail = ".".join(["attention", role, *rest])
    if tail.startswith("ffn."):
        if group == "layers" and g.kinds.get(i) == "mlp":
            if not tail.startswith("ffn.ffn."):
                tail = "ffn." + tail
        else:
            tail = tail[4:]
    tail = tail.replace("writer.retention_logit", "writer.discount.retention_logit")
    tail = tail.replace("shared_w", "shared_experts.w").replace(".up_proj.", ".w1.").replace(".down_proj.", ".w2.")
    return f"{group}.{i}.{tail}"


def matrix(ck, stem, rows, cols):
    t = ck.need(stem + ".trellis", ("I16", "U16"))
    shape = t[3]
    if rows % 128 or cols % 128 or len(shape) != 3 or shape[:2] != [cols // 16, rows // 16]:
        raise S.ConvertError(f"{stem}: invalid trellis {shape} for {rows} x {cols}")
    try:
        rate = X.k2_of_words(shape[2])
    except X.Exl3Error as err:
        raise S.ConvertError(f"{stem}: {err}") from None
    ck.need(stem + ".mul1", "I32", [])
    return E.TYPE_BASE + rate, (t, ck.need(stem + ".suh", "F16", [cols]), ck.need(stem + ".svh", "F16", [rows]))


def array(spec, dtype):
    path, off, _, shape, size = spec
    return np.frombuffer(M._pread(path, off, size), dtype).reshape(shape)


def finite(v):
    if not np.isfinite(v).all():
        raise S.ConvertError("non-finite EXL3 scale or weight")
    return v


def dense(spec, start, end):
    if len(spec) == 3:
        return finite(E._exl3_rows(spec, start, end - start))
    path, off, dt, (_, cols), _ = spec
    size = E.ITEMSIZE[dt]
    raw = M._pread(path, off + start * cols * size, (end - start) * cols * size)
    if dt == "BF16":
        return M.bf16_to_f32(raw, (end - start, cols))
    return np.frombuffer(raw, "<f2" if dt == "F16" else "<f4").reshape(-1, cols)


def bf16(x):
    bits = np.ascontiguousarray(finite(x), dtype="<f4").view("<u4")
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype("<u2").tobytes()


class Checkpoint(M.Checkpoint):
    def __init__(self, directory, base=None):
        self.dir = Path(directory)
        cfg = json.loads((self.dir / "config.json").read_text())
        if (cfg.get("quantization_config") or {}).get("quant_method") != "exl3":
            raise S.ConvertError("expected quant_method exl3")
        self.base = None
        src = Path(base) if base else self.dir
        if src.is_file():
            self.base = ModelFile(str(src))
            meta = json.loads(self.base.read("meta"))
            if meta["arch"] != M.ARCH:
                raise S.ConvertError("expected a mistral5 base pack")
            self.params, self.kv = meta["params"], meta["gguf_kv"]
        elif (src / "params.json").is_file():
            self.params = json.loads((src / "params.json").read_text())
        else:
            self.params = hf_params(cfg.get("text_config", cfg), cfg)
        if not self.base and not (self.dir / "tekken.json").is_file():
            self.dir = src
            if not (src / "tekken.json").is_file():
                raise S.ConvertError("missing tekken.json, supply --tokenizer-from")
        index_path = Path(directory) / "model.safetensors.index.json"
        self.t = {}
        if index_path.is_file():
            weight_map = json.loads(index_path.read_text()).get("weight_map") or {}
            if not weight_map:
                raise S.ConvertError("empty weight_map in model.safetensors.index.json")
            self.files = self.shards = sorted({Path(directory) / rel for rel in weight_map.values()})
            headers = {path: S.read_safetensors_header(path) for path in self.files}
            for k, rel in weight_map.items():
                path = Path(directory) / rel
                header, off = headers[path]
                if k not in header:
                    raise S.ConvertError(f"model.safetensors.index.json maps {k} to {rel}, missing in shard")
                v = header[k]
                a, b = v["data_offsets"]
                self.t[k] = (path, off + a, v["dtype"], v["shape"], b - a)
        else:
            self.files = self.shards = sorted(Path(directory).glob("*.safetensors"))
            for path in self.files:
                header, off = S.read_safetensors_header(path)
                for k, v in header.items():
                    if k == "__metadata__":
                        continue
                    if k in self.t:
                        raise S.ConvertError(f"duplicate tensor {k}")
                    a, b = v["data_offsets"]
                    self.t[k] = (path, off + a, v["dtype"], v["shape"], b - a)
        E.Exl3Checkpoint._check_extents(self)
        E.Exl3Checkpoint._check_markers(self)
        self.params["mtp"] = {"n_layers": 1, "depth": 5} if any(
            "mtp.layers.0." in k or "mtp_layers.0." in k for k in self.t) else {}
        g = M.Geometry(self.params)
        compact = any(".mixer." in k for k in self.t)
        original, self.t = self.t, {}
        for k, spec in original.items():
            name = canonical(k, g, compact)
            packed = re.fullmatch(r"mtp_layers\.0\.experts_(w[12])_(weight|scale)", name)
            if packed:
                path, offset, dt, shape, size = spec
                if dt != "U8" or len(shape) != 3 or shape[0] != g.n_expert:
                    raise S.ConvertError(f"invalid packed MTP tensor {name}")
                stride = size // g.n_expert
                suffix = "weight" if packed[2] == "weight" else "weight_scale"
                for e in range(g.n_expert):
                    dest = f"mtp_layers.0.experts.{e}.{packed[1]}.{suffix}"
                    if dest in self.t:
                        raise S.ConvertError(f"duplicate alias {dest}")
                    self.t[dest] = (path, offset + e * stride, dt, shape[1:], stride)
                continue
            if name in self.t:
                raise S.ConvertError(f"duplicate alias {name}")
            self.t[name] = spec
        self.linear = {}

    def need(self, name, dtype, shape=None):
        if dtype == "BF16" and name.endswith(".weight"):
            stem = name[:-7]
            if stem + ".trellis" in self.t:
                if name in self.t:
                    raise S.ConvertError(f"ambiguous {name}")
                if stem == "tok_embeddings" and stem + ".signs" in self.t:
                    tr = super().need(stem + ".trellis", ("I16", "U16"))
                    signs = super().need(stem + ".signs", "F16", [shape[1] // 256, 256])
                    if len(tr[3]) != 2 or tr[3][0] != shape[0] or shape[1] % 256:
                        raise S.ConvertError("invalid embedding geometry")
                    try:
                        X.ring_bits(tr[3][1], signs[3][0])
                    except X.Exl3Error as err:
                        raise S.ConvertError(str(err)) from None
                    self.linear[name] = (tr, signs)
                else:
                    self.linear[name] = matrix(self, stem, *shape)[1]
                return self.linear[name]
            dtype = ("BF16", "F32")
        if dtype == ("BF16", "F32"):
            dtype += ("F16",)
        return super().need(name, dtype, shape)

    def values(self, name, rows=None):
        if self.t[name][2] == "F16":
            return array(self.t[name], "<f2").astype(np.float32)
        return super().values(name, rows)

    def raw(self, name):
        if name not in self.linear:
            return super().raw(name) if self.t[name][2] == "BF16" else bf16(self.values(name))
        parts = self.linear[name]
        if len(parts) == 2:
            tr, signs = array(parts[0], "<u2"), array(parts[1], "<f2")
            return b"".join(bf16(X.embedding_rows(tr[i:i+256], signs)) for i in range(0, len(tr), 256))
        return b"".join(bf16(dense(parts, i, min(i+256, parts[2][3][0]))) for i in range(0, parts[2][3][0], 256))


class Plan(M.Plan):
    _USE_EXL3_DENSE = os.environ.get("BASALT_EXL3_DENSE", "1") != "0"

    def bf16(self, name, src, shape):
        if len(shape) == 2:
            return self.bf16_cat(name, [src], [shape[0]], shape[1])
        super().bf16(name, src, shape)

    def bf16_cat(self, name, srcs, rows, cols, pad_to=0):
        for s, r in zip(srcs, rows):
            self.ck.need(s, "BF16", [r, cols])
        if not any(s in self.ck.linear and len(self.ck.linear[s]) == 3 for s in srcs):
            return super().bf16_cat(name, srcs, rows, cols, pad_to=pad_to)
        total = sum(rows)
        padded = (total + pad_to - 1) // pad_to * pad_to if pad_to else total
        self.add(name, "BF16", [padded, cols], ("exl3_bf16", srcs, rows, cols, padded - total), "exl3_bf16")

    def mx(self, name, srcs, rows, cols, own=False):
        if self._USE_EXL3_DENSE and len(srcs) <= 4 and cols % 128 == 0 and all(r % 128 == 0 for r in rows):
            specs = [self.ck.need(s, "BF16", [r, cols]) if s.endswith(".weight") and (s[:-7] + ".trellis") in self.ck.t else None
                     for s, r in zip(srcs, rows)]
            if all(sp is not None and len(sp) == 3 for sp in specs):
                rates = [X.k2_of_words(sp[0][3][2]) for sp in specs]
                if all(k2 <= 14 for k2 in rates):
                    if len(srcs) == 1:
                        r, k2 = rows[0], rates[0]
                        self.add(name, f"EXL3_K{k2}", [r, cols], ("exl3_dense", specs[0], r, cols), f"exl3_k{k2}")
                    else:
                        for idx, (sp, r, k2) in enumerate(zip(specs, rows, rates)):
                            self.add(f"{name}.{idx}", f"EXL3_K{k2}", [r, cols],
                                     ("exl3_dense", sp, r, cols), f"exl3_k{k2}")
                    return
        super().mx(name, srcs, rows, cols, own=True)

    def mx_jobs(self, spec):
        if spec[0] == "exl3_dense":
            _, (t_spec, suh_spec, svh_spec), _, _ = spec
            ot_total = t_spec[3][1]
            for ot0 in range(0, ot_total, 1024):
                yield "exl3_strip", t_spec, ot0, min(ot_total, ot0 + 1024)
            yield "exl3_vecs", suh_spec, svh_spec
            return
        if spec[0] == "exl3_bf16":
            _, srcs, rows, cols, pad_rows = spec
            for s, n in zip(srcs, rows):
                for i in range(0, n, 256):
                    yield "bf16", self.ck.linear.get(s, self.ck.t.get(s)), i, min(n, i + 256)
            if pad_rows:
                yield "zeros", 2 * cols * pad_rows
            return
        _, srcs, rows, _, _ = spec
        for s, n in zip(srcs, rows):
            for i in range(0, n, 256):
                yield "dense", self.ck.linear.get(s, self.ck.t.get(s)), i, min(n, i + 256)

    def conv(self, name, srcs, rows, k):
        fused = srcs[0].replace("q_conv1d", "conv1d")
        if fused not in self.ck.t:
            return super().conv(name, srcs, rows, k)
        if self.ck.need(fused, ("BF16", "F32"))[3] not in ([sum(rows), 1, k], [sum(rows), k]):
            raise S.ConvertError(f"bad shape for {fused}")
        self.add(name, "F32", [sum(rows), k], lambda: M._f32(self.ck, fused), "f32")


def job(args):
    if args[0] == "experts":
        return M._job(args)
    if args[0] == "exl3_strip":
        _, t_spec, ot0, ot1 = args
        path, off, _, shape, _ = t_spec
        it, ot, words = shape
        if ot0 == 0 and ot1 == ot:
            return np.ascontiguousarray(array(t_spec, "<u2").transpose(1, 0, 2)).tobytes()
        with open(path, "rb") as f:
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                arr = np.frombuffer(mm, dtype="<u2", count=it * ot * words, offset=off).reshape(it, ot, words)
                out = np.ascontiguousarray(arr[:, ot0:ot1, :].transpose(1, 0, 2)).tobytes()
                del arr
        return out
    if args[0] == "exl3_vecs":
        _, suh_spec, svh_spec = args
        return finite(array(suh_spec, "<f2")).tobytes() + finite(array(svh_spec, "<f2")).tobytes()
    if args[0] == "dense":
        return M.mxfp8_scaled(dense(*args[1:]), None)
    if args[0] == "bf16":
        return bf16(dense(*args[1:]))
    if args[0] == "zeros":
        return bytes(args[1])
    tiles, vectors = [], []
    for t, u, v in args[1]:
        tiles.append(array(t, "<u2").transpose(1, 0, 2).tobytes())
        vectors.extend(finite(array(s, "<f2")).tobytes() for s in (u, v))
    return b"".join(tiles + vectors)


def blob_bytes(latent, ff, u, d):
    return latent * ff * (u + d - 2 * E.TYPE_BASE) // 16 + 4 * (latent + ff)


class Experts:
    def __init__(self, ck, g):
        self.ck, self.g = ck, g
        self.lines, self.tasks, self.counts = [], [], Counter()
        self.total = 0
        if g.latent % 128 or g.ff_exp % 128:
            raise S.ConvertError("EXL3 expert dimensions must be multiples of 128")
        prefixes = [f"layers.{i}." for i in g.moe] + (["mtp_layers.0."] if g.mtp else [])
        for layer, p in enumerate(prefixes):
            entries = []
            offset = self.total
            if p.startswith("mtp") and p + "experts.0.w1.weight" in ck.t:
                for e in range(g.n_expert):
                    for role, rows, cols in (("w1", g.ff_exp, g.latent), ("w2", g.latent, g.ff_exp)):
                        stem = f"{p}experts.{e}.{role}."
                        ck.need(stem + "weight", "U8", [rows, cols // 2])
                        ck.need(stem + "weight_scale", "U8", [rows, cols // 32])
                        if stem + "trellis" in ck.t:
                            raise S.ConvertError(f"ambiguous MTP expert {stem}")
                self.prefixes = [p]
                self.tasks.extend(M.Experts.jobs(self))
                entries = [(39, 39, g.latent * g.ff_exp * 34 // 32)] * g.n_expert
            else:
                for e in range(g.n_expert):
                    stem = f"{p}experts.{e}."
                    u, up = matrix(ck, stem + "w1", g.ff_exp, g.latent)
                    d, down = matrix(ck, stem + "w2", g.latent, g.ff_exp)
                    self.tasks.append(("exl3", (up, down)))
                    size = blob_bytes(g.latent, g.ff_exp, u, d)
                    entries.append((u, d, size))
            u, d, slot = max(entries, key=lambda x: x[2])
            self.lines.append(f"{layer} {u} {d} {offset} {slot} {u}")
            mixed = len(set(entries)) > 1
            for e, (u, d, size) in enumerate(entries):
                self.total += size
                self.counts[f"{u}/{d}"] += 1
                if mixed:
                    self.lines.append(f"e {layer} {e} {u} {d} {u} {size}")

    def jobs(self):
        return iter(self.tasks)

    def layout_text(self):
        head = (f"# experts v8: layer gu_type d_type offset slot_bytes up_type (n_expert {self.g.n_expert}, total {self.total}; "
                "blob [up | down | suh_u svh_u suh_d svh_d], gateless EXL3 mul1)")
        return ("\n".join([head, *self.lines]) + "\n").encode()
