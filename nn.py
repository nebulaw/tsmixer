import torch
import torch.nn as nn

class BaseRevIN(nn.Module):
    def forward(self, x: torch.Tensor, mode: str = "norm") -> torch.Tensor:
        if mode == "norm": return self._normalize(x)
        elif mode == "denorm": return self._denormalize(x)
        else: raise ValueError(f"Invalid mode: {mode}. Use 'norm' or 'denorm'.")
    def _normalize(self, x: torch.Tensor) -> torch.Tensor: raise NotImplementedError
    def _denormalize(self, x: torch.Tensor) -> torch.Tensor: raise NotImplementedError

class RevIN(BaseRevIN):
    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        # register buffers for storing normalization statistics
        self.register_buffer('stored_mean', None)
        self.register_buffer('store_std', None)
        if self.affine: self._init_params()
    def _init_params(self):
        # affine parameters
        self.weight = nn.Parameter(torch.ones(self.num_features))
        self.bias = nn.Parameter(torch.zeros(self.num_features))
    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        dim2reduce = tuple(range(1, x.ndim - 1))
        # save mean and std to buffer
        self.stored_mean = x.mean(dim=dim2reduce, keepdim=True).detach()
        self.store_std = torch.sqrt(x.var(dim=dim2reduce, keepdim=True, unbiased=False) + self.eps).detach()
        x = (x - self.stored_mean) / (self.store_std + self.eps)
        if self.affine: x = x * self.weight + self.bias
        return x
    def _denormalize(self, x: torch.Tensor) -> torch.Tensor:
        if self.stored_mean is None or self.store_std is None: raise RuntimeError("Cannot denormalize: no normalization statistics available. Call normalize mode first.")
        if self.affine: x = (x - self.bias) / (self.weight + self.eps)
        x = x * (self.store_std + self.eps) + self.stored_mean
        return x

class LayerNormRevIN(BaseRevIN):
    def __init__(self, seq_len: int, num_features: int, eps: float = 1e-5, use_feature_norm: bool = True, use_seq_norm: bool = True):
        super().__init__()
        self.seq_len = seq_len
        self.num_features = num_features
        self.eps = eps
        self.use_feature_norm = use_feature_norm
        self.use_seq_norm = use_seq_norm
        if self.use_feature_norm: self.feature_norm = nn.LayerNorm(num_features, eps=eps)
        if self.use_seq_norm: self.seq_norm = nn.LayerNorm(seq_len, eps=eps)
        # buffers for storing stats
        self.register_buffer('stored_mean', None)
        self.register_buffer('stored_std', None)
        self.register_buffer('ln_mean', None)
        self.register_buffer('ln_std', None)

    def clear_stats(self): self.stored_mean = self.stored_std = self.ln_mean = self.ln_std = None
    def get_stats(self): return self.stored_mean, self.stored_std, self.ln_mean, self.ln_std

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        self.stored_mean = x.mean(dim=1, keepdim=True).detach()
        self.stored_std = x.std(dim=1, keepdim=True).detach()
        if self.use_feature_norm: x = self.feature_norm(x)
        if self.use_seq_norm:
            x_t = x.transpose(1, 2)
            self.ln_mean = x_t.mean(dim=-1, keepdim=True).detach()
            self.ln_std = x_t.std(dim=-1, keepdim=True).detach()
            x = self.seq_norm(x_t).transpose(1, 2)
        return x

    def _denormalize(self, x: torch.Tensor) -> torch.Tensor:
        if self.stored_mean is None: raise RuntimeError("Must call normalize before denormalize")
        if self.use_seq_norm and self.ln_mean is not None:
            x_t = x.transpose(1, 2)
            if self.ln_std is not None and self.ln_mean is not None:
                x_t = x_t * (self.ln_std + self.eps) + self.ln_mean
            x = x_t.transpose(1, 2)
        if self.use_feature_norm and self.stored_std is not None and self.stored_mean is not None:
            x = x * (self.stored_std + self.eps) + self.stored_mean
        return x

class SimpleRevIN(BaseRevIN):
    def __init__(self, num_features: int, learnable_scale: bool = True):
        super().__init__()
        self.learnable_scale = learnable_scale
        if learnable_scale:
            self.scale = nn.Parameter(torch.ones(num_features))
            self.shift = nn.Parameter(torch.zeros(num_features))
        self.register_buffer('stored_mean', None)
        self.register_buffer('stored_std', None)

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        self.stored_mean = x.mean(dim=1, keepdim=True)
        self.stored_std = x.std(dim=1, keepdim=True) if self.learnable_scale else None
        x_norm = x - self.stored_mean
        if self.learnable_scale and self.stored_std is not None:
            x_norm = x_norm / (self.stored_std + 1e-8)
            x_norm = x_norm * self.scale.view(1, 1, -1) + self.shift.view(1, 1, -1)
        return x_norm

    def _denormalize(self, x: torch.Tensor) -> torch.Tensor:
        if self.stored_mean is None: raise RuntimeError("Must call normalize before denormalize")
        if self.learnable_scale and self.stored_std is not None:
            x = (x - self.shift.view(1, 1, -1)) / self.scale.view(1, 1, -1)
            x = x * (self.stored_std + 1e-8)
        return x + self.stored_mean

class BatchNormRevIN(BaseRevIN):
    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1):
        super().__init__()
        self.batch_norm = nn.BatchNorm1d(num_features, eps=eps, momentum=momentum, affine=True)
        self.register_buffer('stored_mean', None)

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, num_features = x.shape
        self.stored_mean = x.mean(dim=1, keepdim=True)
        x_flat = x.view(-1, num_features)
        x_norm_flat = self.batch_norm(x_flat)
        return x_norm_flat.view(batch_size, seq_len, num_features)

    def _denormalize(self, x: torch.Tensor) -> torch.Tensor:
        if self.stored_mean is None: raise RuntimeError("Must call normalize before denormalize")
        return x + self.stored_mean

