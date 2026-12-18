"""Optional SD 1.5 accelerator. CLIP, epsilon U-Net and TAESD in MLX.
Activations are NHWC. This module does not choose tokens, noise or solver.
"""
import math

import mlx.core as mx


def silu(x):
    return x * mx.sigmoid(x)


def up(x):
    return mx.repeat(mx.repeat(x, 2, axis=1), 2, axis=2)


def attention(q, k, v, heads, mask=None):
    b, length, channels = q.shape
    dim = channels // heads

    def split(x):
        return x.reshape(b, -1, heads, dim).transpose(0, 2, 1, 3)

    y = mx.fast.scaled_dot_product_attention(
        split(q), split(k), split(v), scale=dim ** -0.5, mask=mask)
    return y.transpose(0, 2, 1, 3).reshape(b, length, channels)


class Layers:
    def __init__(self, path):
        self.w = {name: mx.contiguous(x.transpose(0, 2, 3, 1)) if x.ndim == 4 else x
                  for name, x in mx.load(str(path)).items()}
        mx.eval(self.w)

    def linear(self, x, key):
        y = x @ self.w[key + '.weight'].T
        return y + self.w[key + '.bias'] if key + '.bias' in self.w else y

    def norm(self, x, key):
        return mx.fast.layer_norm(x, self.w[key + '.weight'], self.w[key + '.bias'], 1e-5)

    def conv(self, x, key, stride=1):
        w = self.w[key + '.weight']
        y = mx.conv2d(x, w, stride=stride, padding=w.shape[1] // 2)
        return y + self.w[key + '.bias'] if key + '.bias' in self.w else y


class Clip(Layers):
    def __call__(self, ids):
        x = self.w['text_model.embeddings.token_embedding.weight'][ids]
        x = x + self.w['text_model.embeddings.position_embedding.weight']
        for i in range(12):
            p = f'text_model.encoder.layers.{i}.'
            h = self.norm(x, p + 'layer_norm1')
            q, k, v = (self.linear(h, p + 'self_attn.' + name + '_proj') for name in 'qkv')
            x = x + self.linear(attention(q, k, v, 12, 'causal'), p + 'self_attn.out_proj')
            h = self.linear(self.norm(x, p + 'layer_norm2'), p + 'mlp.fc1')
            x = x + self.linear(h * mx.sigmoid(1.702 * h), p + 'mlp.fc2')
        return self.norm(x, 'text_model.final_layer_norm')


class UNet(Layers):
    def group(self, x, key, eps=1e-5):
        b, h, w, c = x.shape
        y = x.reshape(b, h*w, 32, c//32).transpose(0, 2, 1, 3)
        y = mx.fast.layer_norm(y.reshape(b, 32, -1), None, None, eps)
        y = y.reshape(b, 32, h*w, c//32).transpose(0, 2, 1, 3).reshape(x.shape)
        return y * self.w[key + '.weight'] + self.w[key + '.bias']

    def residual(self, x, t, key):
        y = self.conv(silu(self.group(x, key + '.norm1')), key + '.conv1')
        y = y + self.linear(t, key + '.time_emb_proj')[:, None, None, :]
        y = self.conv(silu(self.group(y, key + '.norm2')), key + '.conv2')
        if x.shape[-1] != y.shape[-1]:
            x = self.conv(x, key + '.conv_shortcut')
        return x + y

    def spatial(self, x, ctx, key):
        p = key + '.transformer_blocks.0.'
        y = self.conv(self.group(x, key + '.norm', 1e-6), key + '.proj_in')
        y = y.reshape(y.shape[0], -1, y.shape[-1])
        for i in (1, 2):
            h = self.norm(y, p + f'norm{i}')
            source = h if i == 1 else ctx
            a = p + f'attn{i}.'
            q = self.linear(h, a + 'to_q')
            k = self.linear(source, a + 'to_k')
            v = self.linear(source, a + 'to_v')
            y = y + self.linear(attention(q, k, v, 8), a + 'to_out.0')
        h = self.linear(self.norm(y, p + 'norm3'), p + 'ff.net.0.proj')
        value, gate = mx.split(h, 2, axis=-1)
        gelu = gate * 0.5 * (1 + mx.erf(gate / math.sqrt(2)))
        y = y + self.linear(value * gelu, p + 'ff.net.2')
        return x + self.conv(y.reshape(x.shape), key + '.proj_out')

    def __call__(self, latent, time, ctx):
        phase = time * mx.exp(mx.arange(160) * (-math.log(10000) / 160))
        t = mx.concatenate([mx.cos(phase), mx.sin(phase)])[None].astype(mx.float16)
        t = silu(self.linear(t, 'time_embedding.linear_1'))
        t = silu(self.linear(t, 'time_embedding.linear_2'))
        x = self.conv(latent.astype(mx.float16), 'conv_in')
        skips = [x]
        for i in range(4):
            p = f'down_blocks.{i}.'
            for j in range(2):
                x = self.residual(x, t, p + f'resnets.{j}')
                if i < 3:
                    x = self.spatial(x, ctx, p + f'attentions.{j}')
                skips.append(x)
            if i < 3:
                x = self.conv(x, p + 'downsamplers.0.conv', stride=2)
                skips.append(x)
        x = self.residual(x, t, 'mid_block.resnets.0')
        x = self.spatial(x, ctx, 'mid_block.attentions.0')
        x = self.residual(x, t, 'mid_block.resnets.1')
        for i in range(4):
            p = f'up_blocks.{i}.'
            for j in range(3):
                x = self.residual(mx.concatenate([x, skips.pop()], axis=-1), t, p + f'resnets.{j}')
                if i > 0:
                    x = self.spatial(x, ctx, p + f'attentions.{j}')
            if i < 3:
                x = self.conv(up(x), p + 'upsamplers.0.conv')
        return self.conv(silu(self.group(x, 'conv_norm_out')), 'conv_out')


class Decoder(Layers):
    def __call__(self, latent):
        x = mx.maximum(self.conv(3 * mx.tanh(latent / 3), '1'), 0)
        for i in (3, 4, 5, 8, 9, 10, 13, 14, 15, 18):
            if i in (8, 13, 18):
                x = self.conv(up(x), str(i-1))
            p = f'{i}.conv.'
            h = mx.maximum(self.conv(x, p + '0'), 0)
            h = mx.maximum(self.conv(h, p + '2'), 0)
            x = mx.maximum(x + self.conv(h, p + '4'), 0)
        return self.conv(x, '19')
