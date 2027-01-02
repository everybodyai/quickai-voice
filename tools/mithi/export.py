"""Makes Mithi v2 Flash's four computation graphs (ONNX) out of its makers' program and weights.

The graphs hold no weights: each weight is read, as its makers publish it (16-bit brain floats), from their
safetensors files, by its place in them. So the files have to be those of the pinned commit.

    python export.py <the folder with run.py and the weights> <where the graphs go>
"""
import importlib.util, json, math, os, struct, sys
import numpy as np, onnx, torch, torch.nn as nn, torch.nn.functional as F
from onnx import TensorProto, helper, numpy_helper

SRC, OUT = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("mithi_run", os.path.join(SRC, "run.py"))
run = importlib.util.module_from_spec(spec); sys.modules["mithi_run"] = run; spec.loader.exec_module(run)
from mithi_tts import prosody as P
M = run.Mithi(model_dir=SRC, device="cpu")
CFG = json.load(open(os.path.join(SRC, "indic_encoder/config.json")))


class Words(nn.Module):
    """ids [1,N] of word pieces -> the vector of each piece [N,768] (ALBERT, one layer used over and over)"""
    def __init__(self, bert):
        super().__init__(); self.bert = bert
        self.n, self.h = CFG["num_hidden_layers"], CFG["num_attention_heads"]

    def forward(self, ids):
        b, e = self.bert, self.bert.embeddings
        n = ids.shape[1]
        x = e.word_embeddings(ids) + e.position_embeddings(torch.arange(n)[None]) + e.token_type_embeddings(torch.zeros_like(ids))
        x = b.encoder.embedding_hidden_mapping_in(e.LayerNorm(x))
        l = b.encoder.albert_layer_groups[0].albert_layers[0]; a = l.attention
        split = lambda t: t.view(1, -1, self.h, t.shape[-1] // self.h).transpose(1, 2)
        for _ in range(self.n):
            q, k, v = split(a.query(x)), split(a.key(x)), split(a.value(x))
            w = (q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])).softmax(-1) @ v
            x = a.LayerNorm(x + a.dense(w.transpose(1, 2).reshape(1, -1, x.shape[-1])))
            x = l.full_layer_layer_norm(l.ffn_output(l.activation(l.ffn(x))) + x)
        return x[0]


def heads(t, h):
    return t.view(1, -1, h, t.shape[-1] // h).transpose(1, 2)


def attention(m, q, k, v, h):
    w = (q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])).softmax(-1) @ v
    return m.out_proj(w.transpose(1, 2).reshape(1, -1, q.shape[-1] * h))


def qkv(m, x, which, d):
    return F.linear(x, m.in_proj_weight[which * d:(which + 1) * d], m.in_proj_bias[which * d:(which + 1) * d])


class Read(nn.Module):
    """the sentence: tokens, their words' vectors, who speaks, which language -> what the writer looks at"""
    def __init__(self, w):
        super().__init__(); self.w = w; self.h = 6

    def forward(self, ids, word_vec, has_word, voice, language):
        w, d = self.w, self.w.d
        x = w.tok(ids) + torch.where(has_word[..., None], w.word(word_vec), w.no_word) + (w.spk(voice) + w.lang(language))[:, None]
        x = x + w.enc_pos(x.transpose(1, 2)).transpose(1, 2)
        for l in w.enc.layers:
            n = l.norm1(x); a = l.self_attn
            x = x + attention(a, *(heads(qkv(a, n, i, d), self.h) for i in range(3)), self.h)
            x = x + l.linear2(F.relu(l.linear1(l.norm2(x))))
        H = w.enc_norm(x)
        k = torch.stack([heads(qkv(l.multihead_attn, H, 1, d), self.h) for l in w.dec.layers])
        v = torch.stack([heads(qkv(l.multihead_attn, H, 2, d), self.h) for l in w.dec.layers])
        return H, k, v


class Write(nn.Module):
    """one token more: how long, voiced or not, its melody and loudness. `chance`: 13 numbers from 0 to 1."""
    def __init__(self, w):
        super().__init__(); self.w = w; self.h = 6; self.temp = M.settings["writer_temp"]
        assert M.settings["writer_top_p"] == 1.0 and M.settings["voicing_temp"] == 0.0

    def draw(self, logits, chance):
        c = (logits / self.temp).softmax(-1).cumsum(-1)
        return (c < chance * c[-1]).sum().clamp(max=logits.shape[-1] - 1)

    def forward(self, H, ck, cv, token, at, first, last_row, prev_pitch, prev_energy, may_breathe, chance, k, v):
        w, d = self.w, self.w.d
        e = sum(emb(last_row[i]) for i, emb in enumerate(w.code_emb))
        x = (H[0, at] + w.tok(token) + torch.where(first, w.start, e)).view(1, 1, d)
        ks, vs = [], []
        for i, l in enumerate(w.dec.layers):
            n = l.norm1(x); a = l.self_attn
            q, k1, v1 = (heads(qkv(a, n, j, d), self.h) for j in range(3))
            k1, v1 = torch.cat([k[i], k1], 2), torch.cat([v[i], v1], 2)
            ks.append(k1); vs.append(v1)
            x = x + attention(a, q, k1, v1, self.h)
            c = l.multihead_attn
            x = x + attention(c, heads(qkv(c, l.norm2(x), 0, d), self.h), ck[i], cv[i], self.h)
            x = x + l.linear2(F.relu(l.linear1(l.norm3(x))))
        acc = w.dec_norm(x)[0, 0]
        row = []
        none, zero = torch.tensor(P.PITCH_NONE), torch.tensor(0)
        for j, head in enumerate(w.depth):
            logits = head(acc)
            a = logits.argmax(-1) if j == P.VOICED else self.draw(logits, chance[j])
            if j == 4: a = (prev_pitch + a - P.D_P).clamp(0, P.N_ST - 1)
            elif 5 <= j <= 8: a = (row[j - 1] + a - P.D_P).clamp(0, P.N_ST - 1)
            elif j == 9: a = (prev_energy + a - P.D_E).clamp(0, P.N_E - 1)
            elif j in (10, 11): a = (row[j - 1] + a - P.D_E).clamp(0, P.N_E - 1)
            if 2 <= j <= 8: a = torch.where(row[P.VOICED] == 0, none if j >= 4 else zero, a)
            if j == P.BREATH_NEXT: a = torch.where(may_breathe, a, zero)
            row.append(a)
            acc = acc + w.code_emb[j](a)
        return torch.stack(row), torch.stack(ks), torch.stack(vs)


class Speak(nn.Module):
    """tokens, which token each 25 ms is of, pitch and loudness of each 12.5 ms, the voice's style -> sound, 24 kHz"""
    def __init__(self, k):
        super().__init__(); self.k = k
        g = k.decoder.generator
        g.stft = custom_stft(g)
        g.m_source.l_sin_gen._f02sine = lambda f: sine(g.m_source.l_sin_gen, f)

    def forward(self, ids, of, pitch, energy, style):
        t = self.k.text_encoder
        x = t.embedding(ids).transpose(1, 2)
        for c in t.cnn: x = c(x)
        x, _ = t.lstm(x.transpose(1, 2))
        h = x.transpose(1, 2)[:, :, of]
        return self.k.decoder(h, pitch, energy, style)[0].reshape(-1)


def custom_stft(g):
    from mithi_tts.kokoro.custom_stft import CustomSTFT
    c = M.cfg["kokoro"]["istftnet"]
    s = CustomSTFT(filter_length=c["gen_istft_n_fft"], hop_length=c["gen_istft_hop_size"], win_length=c["gen_istft_n_fft"])
    def transform(wave):
        pad = s.n_fft // 2
        x = F.pad(wave[:, None] if wave.dim() == 2 else wave, (pad, pad), mode=s.pad_mode)
        r = F.conv1d(x, s.weight_forward_real, stride=s.hop_length); i = F.conv1d(x, s.weight_forward_imag, stride=s.hop_length)
        p = torch.atan2(i, r)
        return torch.sqrt(r ** 2 + i ** 2 + 1e-14), torch.where((i == 0) & (r < 0), torch.tensor(math.pi), p)
    s.transform = transform
    return s


def sine(g, f):
    rad = (f / g.sampling_rate) % 1
    start = torch.cat([torch.zeros(1, 1, 1), torch.rand(1, 1, g.dim - 1)], 2)
    rad = torch.cat([rad[:, :1] + start, rad[:, 1:]], 1)
    u = g.upsample_scale
    rad = F.interpolate(rad.transpose(1, 2), scale_factor=1 / u, mode="linear")
    phase = torch.cumsum(rad, 2) * 2 * math.pi
    return torch.sin(F.interpolate(phase * u, scale_factor=u, mode="linear").transpose(1, 2))


def weights_of(file):
    """name -> where in the file, how many bytes, shape"""
    with open(os.path.join(SRC, file), "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; head = json.loads(f.read(n))
    return {k: (8 + n + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0], v["shape"], v["dtype"])
            for k, v in head.items() if k != "__metadata__"}


def export(name, module, args, names, outs, axes, file, prefix):
    path = os.path.join(OUT, f"mithi-{name}.onnx")
    with torch.no_grad():
        torch.onnx.export(module.eval(), args, path, input_names=names, output_names=outs, dynamic_axes=axes, opset_version=17,
                          do_constant_folding=False, dynamo=False)
    m = onnx.load(path); there = weights_of(file); keep, casts, left = [], [], 0
    for t in m.graph.initializer:
        key = t.name[len(prefix):] if t.name.startswith(prefix) else None
        if key in there and list(t.dims) == there[key][2]:
            at, size, shape, kind = there[key]; assert kind == "BF16"
            n = TensorProto(name=t.name + ".bf16", data_type=TensorProto.BFLOAT16, dims=shape, data_location=TensorProto.EXTERNAL)
            for k, v in (("location", file), ("offset", at), ("length", size)):
                e = n.external_data.add(); e.key, e.value = k, str(v)
            keep.append(n); casts.append(helper.make_node("Cast", [n.name], [t.name], to=TensorProto.FLOAT))
        else:
            left += len(t.raw_data); keep.append(t)
            if len(t.raw_data) > 4000: print("   kept inside:", t.name, list(t.dims))
    del m.graph.initializer[:]; m.graph.initializer.extend(keep)
    nodes = casts + list(m.graph.node); del m.graph.node[:]; m.graph.node.extend(nodes)
    m.producer_name = "quickai-voice tools/mithi"; m.doc_string = "Mithi v2 Flash, Apache-2.0"
    onnx.save(m, path); print(f"{name}: {os.path.getsize(path)} bytes, {len(casts)} weights of {len(there)} outside, {left} bytes inside", flush=True)


if __name__ == "__main__":
    T = torch.tensor
    n = 9; ids = torch.randint(1, 170, (1, n)); L = lambda *x: torch.tensor(x)
    export("words", Words(M.text_enc.bert), (torch.randint(4, 1000, (1, 7)),), ["ids"], ["vectors"], {"ids": {1: "n"}, "vectors": {0: "n"}},
           "indic_encoder/model.safetensors", "bert.")
    r = Read(M.writer); a = (ids, torch.randn(1, n, 768), torch.ones(1, n, dtype=torch.bool), L(1), L(5))
    export("read", r, a, ["ids", "word_vec", "has_word", "voice", "language"], ["heard", "ck", "cv"],
           {"ids": {1: "n"}, "word_vec": {1: "n"}, "has_word": {1: "n"}, "heard": {1: "n"}, "ck": {3: "n"}, "cv": {3: "n"}}, "writer.safetensors", "w.")
    with torch.no_grad(): H, ck, cv = r(*a)
    w = (H, ck, cv, T(5), T(1), T(False), torch.zeros(13, dtype=torch.long), T(20), T(24), T(True), torch.rand(13), torch.randn(4, 1, 6, 3, 64), torch.randn(4, 1, 6, 3, 64))
    export("write", Write(M.writer), w, ["heard", "ck", "cv", "token", "at", "first", "last_row", "prev_pitch", "prev_energy", "may_breathe", "chance", "k", "v"],
           ["row", "k_now", "v_now"], {"heard": {1: "n"}, "ck": {3: "n"}, "cv": {3: "n"}, "k": {3: "t"}, "v": {3: "t"}, "k_now": {3: "t1"}, "v_now": {3: "t1"}}, "writer.safetensors", "w.")
    of = torch.arange(n).repeat_interleave(4)
    export("speak", Speak(M.kokoro), (ids, of, torch.full((1, 8 * n), 150.0), torch.randn(1, 8 * n), torch.randn(1, 128)),
           ["ids", "of", "pitch", "energy", "style"], ["sound"], {"ids": {1: "n"}, "of": {0: "t"}, "pitch": {1: "t2"}, "energy": {1: "t2"}, "sound": {0: "s"}}, "decoder.safetensors", "k.")
