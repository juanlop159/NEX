"""Headless SD 1.5 host, torch FP32 CPU or explicitly selected CUDA.
Use only verified local checkpoints. The public boundary is NHWC.
"""
import math
import os
from collections.abc import Mapping

import torch
from torch.nn import functional as F
from safetensors.torch import load_file


def attention(q, k, v, heads=8, causal=False):
    def split(x):
        return x.reshape(x.size(0), x.size(1), heads, -1).transpose(1, 2)
    y = F.scaled_dot_product_attention(split(q), split(k), split(v), is_causal=causal)
    return y.transpose(1, 2).reshape(q.shape)


def prepare(tensor,device):
    value = tensor.to(device=device,dtype=torch.float32)
    if value.ndim==4:
        value = value.contiguous(memory_format=torch.channels_last)
    return value


class StreamWeights(Mapping):
    """Keep the checkpoint file-backed. Expand only the current operator's inputs."""
    def __init__(self,tensors):
        self.source = tensors

    def __iter__(self):
        return iter(self.source)

    def __len__(self):
        return len(self.source)

    def __getitem__(self,key):
        return prepare(self.source[key],'cpu')


class Layers:
    def __init__(self, path, device):
        self.device = device
        mode = os.getenv('NEX_CPU_WEIGHTS','eager')
        if mode not in ('stream','eager') or (mode=='stream' and device!='cpu'):
            raise ValueError('NEX_CPU_WEIGHTS must be eager or stream on CPU')
        raw = load_file(str(path),device='cpu')
        if mode=='stream':
            self.w = StreamWeights(raw)
        else:
            self.w = {key:prepare(tensor,device) for key,tensor in raw.items()}

    def linear(self, x, name):
        return F.linear(x, self.w[name+'.weight'], self.w.get(name+'.bias'))

    def norm(self, x, name):
        return F.layer_norm(x, (x.size(-1),), self.w[name+'.weight'], self.w[name+'.bias'])

    def conv(self, x, name, stride=1):
        w = self.w[name+'.weight']
        return F.conv2d(x, w, self.w.get(name+'.bias'), stride, w.size(-1)//2)


class Clip(Layers):
    def __call__(self, ids):
        x = self.w['text_model.embeddings.token_embedding.weight'][ids]
        x = x + self.w['text_model.embeddings.position_embedding.weight']
        for i in range(12):
            p = f'text_model.encoder.layers.{i}.'
            h = self.norm(x, p+'layer_norm1')
            q, k, v = (self.linear(h, p+'self_attn.'+j+'_proj') for j in 'qkv')
            x = x + self.linear(attention(q, k, v, 12, True), p+'self_attn.out_proj')
            h = self.linear(self.norm(x, p+'layer_norm2'), p+'mlp.fc1')
            x = x + self.linear(h * torch.sigmoid(1.702*h), p+'mlp.fc2')
        return self.norm(x, 'text_model.final_layer_norm')


class UNet(Layers):
    def group(self, x, name, eps=1e-5):
        return F.group_norm(x, 32, self.w[name+'.weight'], self.w[name+'.bias'], eps)

    def residual(self, x, t, p):
        y = self.conv(F.silu(self.group(x, p+'.norm1')), p+'.conv1')
        y = y + self.linear(t, p+'.time_emb_proj')[:, :, None, None]
        y = self.conv(F.silu(self.group(y, p+'.norm2')), p+'.conv2')
        if x.size(1) != y.size(1):
            x = self.conv(x, p+'.conv_shortcut')
        return x + y

    def spatial(self, x, context, p):
        y = self.conv(self.group(x, p+'.norm', 1e-6), p+'.proj_in')
        y = y.flatten(2).transpose(1, 2)
        b = p+'.transformer_blocks.0.'
        for i in (1, 2):
            h = self.norm(y, b+f'norm{i}')
            source = h if i == 1 else context
            a = b+f'attn{i}.'
            q = self.linear(h, a+'to_q')
            k = self.linear(source, a+'to_k')
            v = self.linear(source, a+'to_v')
            y = y + self.linear(attention(q, k, v), a+'to_out.0')
        h = self.linear(self.norm(y, b+'norm3'), b+'ff.net.0.proj')
        value, gate = h.chunk(2, dim=-1)
        y = y + self.linear(value * F.gelu(gate), b+'ff.net.2')
        return x + self.conv(y.transpose(1, 2).reshape(x.shape), p+'.proj_out')

    def __call__(self, latent, timestep, context):
        phase = torch.arange(160, device=self.device) * (-math.log(10000)/160)
        phase = phase.exp() * timestep
        t = torch.cat([phase.cos(), phase.sin()])[None]
        for layer in ('linear_1', 'linear_2'):
            t = F.silu(self.linear(t, 'time_embedding.' + layer))
        x = self.conv(latent.permute(0, 3, 1, 2), 'conv_in')
        skips = [x]
        for i in range(4):
            p = f'down_blocks.{i}.'
            for j in range(2):
                x = self.residual(x, t, p+f'resnets.{j}')
                if i < 3:
                    x = self.spatial(x, context, p+f'attentions.{j}')
                skips.append(x)
            if i < 3:
                x = self.conv(x, p+'downsamplers.0.conv', 2)
                skips.append(x)
        x = self.residual(x, t, 'mid_block.resnets.0')
        x = self.spatial(x, context, 'mid_block.attentions.0')
        x = self.residual(x, t, 'mid_block.resnets.1')
        for i in range(4):
            p = f'up_blocks.{i}.'
            for j in range(3):
                x = self.residual(torch.cat([x, skips.pop()], 1), t, p+f'resnets.{j}')
                if i > 0:
                    x = self.spatial(x, context, p+f'attentions.{j}')
            if i < 3:
                x = self.conv(F.interpolate(x, scale_factor=2), p+'upsamplers.0.conv')
        return self.conv(F.silu(self.group(x, 'conv_norm_out')), 'conv_out').permute(0, 2, 3, 1)


class Decoder(Layers):
    def __call__(self, latent):
        x = self.conv(3 * (latent.permute(0, 3, 1, 2)/3).tanh(), '1').relu()
        for i in (3, 4, 5, 8, 9, 10, 13, 14, 15, 18):
            if i in (8, 13, 18):
                x = self.conv(F.interpolate(x, scale_factor=2), str(i-1))
            p = f'{i}.conv.'
            h = self.conv(x, p+'0').relu()
            h = self.conv(h, p+'2').relu()
            x = (x + self.conv(h, p+'4')).relu()
        return self.conv(x, '19').permute(0, 2, 3, 1)
