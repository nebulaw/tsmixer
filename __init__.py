import torch
import torch.nn as nn

from freya.model.tsmixer.nn import BatchNormRevIN

class MLP(nn.Module):
    def __init__(self, in_features:int, hidden_features:int, out_features:int, num_layers=2, dropout=0.0, activation=nn.GELU, bias=True):
        super().__init__()
        layers = [nn.Linear(in_features, hidden_features, bias=bias), activation(), nn.Dropout(dropout)]
        for _ in range(num_layers - 1):
            layers += [nn.Linear(hidden_features, hidden_features, bias=bias), activation(), nn.Dropout(dropout)]
        layers += [nn.Linear(hidden_features, out_features, bias=bias), nn.Dropout(dropout)]
        self.mlp = nn.Sequential(*layers)
    def forward(self, x): return self.mlp(x)

class MLPTime(nn.Module):
    def __init__(self, seq_len:int, hidden_dim:int, dropout=0.0, num_layers=1, activation=nn.GELU, bias=True, use_transpose=True):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(seq_len, hidden_dim, bias=bias),
            activation(),
            nn.Dropout(dropout)
        )
        self.use_transpose = use_transpose
    def forward(self, x):
        if self.use_transpose: x = x.transpose(1, 2)
        x = self.mlp(x)
        if self.use_transpose: x = x.transpose(1, 2)
        return x

# basically a wrapper :)
class MLPFeat(nn.Module):
    def __init__(self, num_features:int, hidden_dim:int, dropout=0.0, activation=nn.GELU, bias=True):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(num_features, hidden_dim, bias=bias),
            activation(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_features, bias=bias),
            nn.Dropout(dropout)
        )
    def forward(self, x): return self.mlp(x)

class TimeMixing(nn.Module):
    def __init__(self, num_features:int, hidden_dim:int, dropout=0.0, num_layers=2, activation=nn.GELU, bias=True, use_revin=True):
        super().__init__()
        if use_revin: self.batch_norm = BatchNormRevIN(num_features)
        else: self.batch_norm = nn.BatchNorm1d(num_features)
        self.mlp_time = MLPTime(num_features, hidden_dim, dropout, num_layers, activation, bias)
    def forward(self, x: torch.Tensor):
        residual = x
        x = self.batch_norm(x)
        # does transpose internally
        x = self.mlp_time(x)
        return x + residual

class FeatMixing(nn.Module):
    def __init__(self, num_features:int, hidden_dim:int, dropout=0.0, num_layers=2, activation=nn.GELU, bias=True, use_revin=True):
        super().__init__()
        if use_revin: self.batch_norm = BatchNormRevIN(num_features)
        else: self.batch_norm = nn.BatchNorm2d(num_features)
        self.mlp_feat = MLPFeat(num_features, hidden_dim, dropout, num_layers, activation, bias)
    def forward(self, x: torch.Tensor):
        residual = x
        x = self.batch_norm(x)
        x = self.mlp_feat(x)
        return x + residual

class MixerLayer(nn.Module):
    def __init__(self, num_features:int, hidden_dim:int, dropout=0.0, num_layers=2, activation=nn.GELU, bias=True, use_revin=True):
        super().__init__()
        self.time_mixing = TimeMixing(num_features, hidden_dim, dropout, num_layers, activation, bias, use_revin)
        self.feat_mixing = FeatMixing(num_features, hidden_dim, dropout, num_layers, activation, bias, use_revin)
    def forward(self, x: torch.Tensor):
        x = self.time_mixing(x)
        x = self.feat_mixing(x)
        return x

class TemporalProjection(nn.Module):
    def __init__(self, num_features:int, hidden_dim:int, **kwargs):
        super().__init__()
        self.mlp = MLP(num_features, hidden_dim, num_features, **kwargs)
    def forward(self, x: torch.Tensor):
        x = x.transpose(1, 2)
        x = self.mlp(x)
        x = x.transpose(1, 2)
        return x

class TSMixer(nn.Module):
    def __init__(self, num_features:int, hidden_dim:int, num_mixers=2, num_layers=2, dropout=0.0, activation=nn.GELU, bias=True, use_revin=True):
        super().__init__()
        self.mixers = nn.ModuleList([MixerLayer(num_features, hidden_dim, dropout=dropout, num_layers=num_layers, activation=activation, bias=bias, use_revin=use_revin) for _ in range(num_mixers)])
        self.temporal_projection = TemporalProjection(num_features, hidden_dim, dropout=dropout, num_layers=num_layers, activation=activation, bias=bias)
    def forward(self, x: torch.Tensor):
        for mixer in self.mixers:
            x = mixer(x)
        x = self.temporal_projection(x)
        return x

