"""Rectangular FP64 oracle derived from the SD1.5 graph in sd15_unet_check.

NCHW, PyTorch ops, full spatial GroupNorm. The reference has no NEX
imports and no decoder tiling. Splitting the query dimension keeps memory
bounded. Every query still attends to every key.
"""
import math


def predict(path, image, context, timestep, height, width):
    import torch
    from torch.nn import functional as F
    from safetensors import safe_open
    torch.set_num_threads(1)
    assert all(8 <= n <= 64 and n % 8 == 0 for n in (height, width))
    assert len(image) == height*width*4 and len(context) == 77*768
    dtype = torch.float64
    trace = []
    with safe_open(str(path), framework="pt", device="cpu") as file, torch.inference_mode():
        seen = set()
        names = set(file.keys())
        assert len(names) == 686

        def weight(key):
            seen.add(key)
            return file.get_tensor(key).to(dtype)

        def linear(x, key, bias=True):
            return F.linear(x, weight(key+".weight"), weight(key+".bias") if bias else None)

        def conv(x, key, stride=1):
            kernel = weight(key+".weight")
            return F.conv2d(x, kernel, weight(key+".bias"), stride=stride, padding=kernel.shape[-1]//2)

        def group(x, key, eps=1e-5):
            return F.group_norm(x, 32, weight(key+".weight"), weight(key+".bias"), eps)

        def layer(x, key):
            return F.layer_norm(x, (x.shape[-1],), weight(key+".weight"), weight(key+".bias"), 1e-5)

        def mark(x):
            z = x.permute(0, 2, 3, 1).reshape(-1) if x.ndim == 4 else x.flatten()
            trace.extend((z.numel(), z[0].item(), z[-1].item()))
            return x

        angles = timestep*torch.exp(-math.log(10000)*torch.arange(160, dtype=dtype)/160)
        emb = torch.cat([angles.cos(), angles.sin()])[None, :]
        emb = mark(linear(F.silu(linear(emb, "time_embedding.linear_1")), "time_embedding.linear_2"))
        ctx = torch.tensor(context, dtype=dtype).reshape(77, 768)

        def residual(x, key):
            y = conv(F.silu(group(x, key+".norm1")), key+".conv1")
            y = y + linear(F.silu(emb), key+".time_emb_proj")[:, :, None, None]
            y = conv(F.silu(group(y, key+".norm2")), key+".conv2")
            if key+".conv_shortcut.weight" in names:
                x = conv(x, key+".conv_shortcut")
            return x+y

        def attention(x, memory, key):
            c = x.shape[-1]
            d = c//8
            q, k, v = [linear(source, key+".to_"+tag, False).reshape(-1, 8, d).transpose(0, 1)
                       for tag, source in (("q", x), ("k", memory), ("v", memory))]
            # Deliberately a different tile size than the candidate.
            blocks = []
            for batch in q.split(113, dim=1):
                scores = torch.bmm(batch, k.transpose(-1, -2)) / math.sqrt(d)
                blocks.append(torch.bmm(torch.softmax(scores, dim=-1), v))
            return linear(torch.cat(blocks, dim=1).transpose(0, 1).reshape(-1, c), key+".to_out.0")

        def spatial(x, key):
            _, c, h, w = x.shape
            y = conv(group(x, key+".norm", 1e-6), key+".proj_in").reshape(c, h*w).T
            b = key+".transformer_blocks.0."
            u = layer(y, b+"norm1")
            y = y + attention(u, u, b+"attn1")
            y = y + attention(layer(y, b+"norm2"), ctx, b+"attn2")
            value, gate = linear(layer(y, b+"norm3"), b+"ff.net.0.proj").chunk(2, dim=-1)
            y = y + linear(value * F.gelu(gate, approximate="none"), b+"ff.net.2")
            return x + conv(y.T.reshape(1, c, h, w), key+".proj_out")

        x = torch.tensor(image, dtype=dtype).reshape(1, height, width, 4).permute(0, 3, 1, 2)
        y = mark(conv(x, "conv_in"))
        skips = [y]
        for i in range(4):
            base = f"down_blocks.{i}."
            for j in range(2):
                y = residual(y, base+f"resnets.{j}")
                if i < 3:
                    y = spatial(y, base+f"attentions.{j}")
                skips.append(mark(y))
            if i < 3:
                y = mark(conv(y, base+"downsamplers.0.conv", 2))
                skips.append(y)
        y = mark(residual(y, "mid_block.resnets.0"))
        y = mark(spatial(y, "mid_block.attentions.0"))
        y = mark(residual(y, "mid_block.resnets.1"))
        for i in range(4):
            base = f"up_blocks.{i}."
            for j in range(3):
                y = residual(torch.cat([y, skips.pop()], dim=1), base+f"resnets.{j}")
                if i:
                    y = spatial(y, base+f"attentions.{j}")
                mark(y)
            if i < 3:
                y = mark(conv(F.interpolate(y, scale_factor=2, mode="nearest"), base+"upsamplers.0.conv"))
        y = mark(conv(F.silu(group(y, "conv_norm_out")), "conv_out"))
        assert not skips and seen == names and len(trace) == 96
        assert tuple(y.shape) == (1, 4, height, width)
        return trace + y.permute(0, 2, 3, 1).reshape(-1).tolist()


def decode(path, latent, height, width):
    import torch
    from torch.nn import functional as F
    from safetensors.torch import load_file
    torch.set_num_threads(1)
    assert len(latent) == height*width*4
    weights = {k: v.double() for k, v in load_file(str(path), device="cpu").items()}
    assert len(weights) == 67

    def conv(x, n):
        return F.conv2d(x, weights[n+".weight"], weights.get(n+".bias"), padding=1)

    def block(x, n):
        a = F.relu(conv(x, n+".conv.0"))
        b = F.relu(conv(a, n+".conv.2"))
        return F.relu(x+conv(b, n+".conv.4"))

    with torch.inference_mode():
        x = torch.tensor(latent, dtype=torch.float64).reshape(1, height, width, 4)
        x = F.relu(conv(3*torch.tanh(x.permute(0, 3, 1, 2).contiguous()/3), "1"))
        for start in (3, 8, 13):
            for i in range(start, start+3):
                x = block(x, str(i))
            x = conv(F.interpolate(x, scale_factor=2, mode="nearest"), str(start+4))
        x = conv(block(x, "18"), "19")
    assert tuple(x.shape) == (1, 3, 8*height, 8*width)
    return x.permute(0, 2, 3, 1).reshape(-1).tolist()
