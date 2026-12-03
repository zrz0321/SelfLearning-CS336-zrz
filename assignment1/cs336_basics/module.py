import torch
import torch.nn as nn
from einops import rearrange, einsum
import math

class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        """
        Construct a linear transformation module. This function should accept the following parameters:
        in_features: int 
            final dimension of the input
        out_features: int 
            final dimension of the output
        device: torch.device | None = None 
            Device to store the parameters on
        dtype: torch.dtype | None = None 
            Data type of the parameters
        """
        super().__init__()
        self.device=device
        self.dtype=dtype
        self.weight = nn.Parameter(
            torch.empty(
                out_features,
                in_features,
                device=device,
                dtype=dtype,
            )
        )

        std = math.sqrt(2 / (in_features + out_features))

        nn.init.trunc_normal_(
            self.weight,
            mean=0,
            std=std,
            a=-3*std,
            b=3*std,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the linear transformation to the input.
        """
        return einsum(
            self.weight, x,
            "... output_dim input_dim, ... input_dim -> ... output_dim"
        )


class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        """
        Construct an embedding module. This function should accept the following parameters:
        num_embeddings: int 
            Size of the vocabulary
        embedding_dim: int 
            Dimension of the embedding vectors, i.e., d_model
        device: torch.device | None = None 
            Device to store the parameters on
        dtype: torch.dtype | None = None 
            Data type of the parameters
        """
        super().__init__()

        self.device = device
        self.dtype = dtype
        self.weight = nn.Parameter(
            torch.empty(
                num_embeddings,
                embedding_dim,
                device=device,
                dtype=dtype,
            )
        )
        nn.init.trunc_normal_(
            self.weight,
            mean=0,
            std=1,
            a=-3,
            b=3,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight[x]


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        """
        Construct the RMSNorm module. This function should accept the following parameters:
        d_model: int 
            Hidden dimension of the model
        eps: float = 1e-5
            Epsilon value for numerical stability
        device: torch.device | None = None
            Device to store the parameters on
        dtype: torch.dtype | None = None 
            Data type of the parameters
        """
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.device = device
        self.dtype = dtype
        self.weight = nn.Parameter(
            torch.ones(
                d_model,
                device=device,
                dtype=dtype,
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Process an input tensor of shape (batch_size, sequence_length, d_model) 
        and return a tensor of the same shape.
        """
        in_type = x.dtype
        x = x.to(torch.float32)
        rms = torch.sqrt(
            einsum(
                x, x, "... d_model, ... d_model -> ..."
            ).unsqueeze(-1) / self.d_model + self.eps
        )
        result = einsum(
            x, self.weight, "... d_model, d_model -> ... d_model"
        ) / rms
        return result.to(in_type)


class FFN(nn.Module):
    def __init__(self, d_model, d_ff, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.device = device
        self.dtype = dtype

        self.w1 = Linear(self.d_model, self.d_ff, device=device, dtype=dtype)
        self.w2 = Linear(self.d_ff, self.d_model, device=device, dtype=dtype)
        self.w3 = Linear(self.d_model, self.d_ff, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.w1(x)
        x1 = x1 * torch.sigmoid(x1)
        x1 = x1 * self.w3(x)
        return self.w2(x1)


class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        """
        Construct the RoPE module and create buffers if needed.
        theta: float 
            Θ value for the RoPE
        d_k: int 
            dimension of query and key vectors
        max_seq_len: int 
            Maximum sequence length that will be input
        device: torch.device | None = None 
            Device to store the buffer on
        """
        super().__init__()
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        self.device = device
        theta_list_1 = [1 / math.pow(theta, 2 * k / self.d_k) 
                           for k in range(self.d_k // 2)]
        theta_list = [
            [value * i for value in theta_list_1]
                for i in range(max_seq_len)
        ]

        R = []
        for i in range(self.max_seq_len):
            R_i = []
            for k in range(self.d_k // 2):
                theta_i_k = theta_list[i][k]
                B_i_k = torch.tensor(
                    [[math.cos(theta_i_k), -1 * math.sin(theta_i_k)],
                     [math.sin(theta_i_k), math.cos(theta_i_k)],]
                ).to(self.device)
                R_i.append(B_i_k)
            R_i = torch.block_diag(*R_i)
            R.append(R_i)
        R = torch.stack(R, dim=0)

        self.register_buffer(
            "rotation_matrix",
            R,
            persistent=False,
        )

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        """
        Process an input tensor of shape (..., seq_len, d_k) and
        return a tensor of the same shape.
        """
        return einsum(x, self.rotation_matrix[token_positions],
                      "... seq_len d_k, ... seq_len d_out d_k -> ... seq_len d_out"
                      )


class SoftMax(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, i: int) -> torch.Tensor:
        """
        apply SoftMax to the i-th dimension of x
        """
        x_max = x.max(dim=i, keepdim=True).values
        exp_x = torch.exp(x - x_max)

        return exp_x / exp_x.sum(dim=i, keepdim=True)


class Attention(nn.Module):
    """
    Scaled Dot-product Attention
    """
    def __init__(self):
        super().__init__()
        self.softmax = SoftMax()

    def forward(self, query : torch.Tensor, key: torch.Tensor, 
                value: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        query: (bs, ..., n, d_k)
        key: (bs, ..., m, d_k)
        value: (bs, ..., m, d_v)
        mask: Optional, (bs, n, m)

        Output: (bs, ..., n, m)
        """
        d_k = query.shape[-1]
        pre_softmax = einsum(
            query, key,
            "... n dk, ... m dk -> ... n m"
        ) / math.sqrt(d_k)
        if mask is not None:
            add_mask = torch.where(mask, 0, -torch.inf)
            pre_softmax = pre_softmax + add_mask
        return torch.matmul(self.softmax(pre_softmax, -1), value)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model:int, num_heads:int, RoPE: RotaryPositionalEmbedding | None = None,
                 dtype=None, device=None):
        """
        d_model: int
            Dimensionality of the Transformer block inputs.
        num_heads: int 
            Number of heads to use in multi-head self-attention.
        """
        super().__init__()
        self.device = device
        self.dtype = dtype

        self.d_model = d_model
        self.num_heads = num_heads
        d_k = d_v = self.d_model // self.num_heads
        self.d_k = d_k
        self.d_v = d_v

        Query = torch.empty(
            self.num_heads * d_k, self.d_model,
            device=self.device,
            dtype=self.dtype,
        )
        qkstd = math.sqrt(2 / (self.num_heads * d_k + self.d_model))
        nn.init.trunc_normal_(
            Query,
            mean=0,
            std=qkstd,
            a=-3*qkstd,
            b=3*qkstd,
        )

        Key = torch.empty(
            self.num_heads * d_k, self.d_model,
            device=self.device,
            dtype=self.dtype,
        )
            
        nn.init.trunc_normal_(
            Key,
            mean=0,
            std=qkstd,
            a=-3*qkstd,
            b=3*qkstd,
        )

        Value = torch.empty(
            self.num_heads * d_v, self.d_model,
            device=self.device,
            dtype=self.dtype,
        )
        vstd = math.sqrt(2 / (self.num_heads * d_v + self.d_model))
        nn.init.trunc_normal_(
            Value,
            mean=0,
            std=vstd,
            a=-3*vstd,
            b=3*vstd,
        )

        ### Merge into a single matrix
        self.QKV = nn.Parameter(
            torch.cat([Query, Key, Value], dim=0),
        )

        self.Output = nn.Parameter(
            torch.empty(
                self.d_model, self.num_heads * d_v,
                device=self.device,
                dtype=self.dtype,
            ),
            
        )
        ostd = math.sqrt(2 / (self.d_model + self.num_heads * d_v))
        nn.init.trunc_normal_(
            self.Output,
            mean=0,
            std=ostd,
            a=-3*ostd,
            b=3*ostd,
        )

        self.attn = Attention()
        self.RoPE = RoPE

    def forward(self, 
                x: torch.Tensor,
                token_positions: torch.Tensor | None = None
                ) -> torch.Tensor:
        """
        x: torch.Tensor
            with shape (... seq_len d_model)
        Output should have the same shape
        """
        Wx = einsum(
            self.QKV, x,
            "qkv_dim d_model, ... seq_len d_model -> ... seq_len qkv_dim",
        )
        Q, K, V = rearrange(
            Wx,
            "... seq_len (qkv head dk) -> qkv ... head seq_len dk",
            qkv=3,
            head=self.num_heads,
        )

        seq_len = x.shape[-2]
        if self.RoPE is not None:
            if token_positions is None:
                token_positions = torch.arange(
                    seq_len,
                    device = x.device
                )
            token_positions = token_positions.unsqueeze(-2)
            Q = self.RoPE(Q, token_positions)
            K = self.RoPE(K, token_positions)

        mask = torch.ones(
            seq_len,
            seq_len,
            dtype=torch.bool,
            device=x.device
        ).tril()

        heads = self.attn(Q, K, V, mask)

        heads = rearrange(
            heads,
            "... head seq_len dim -> ... seq_len (head dim)"
        )

        return einsum(
            self.Output, heads,
            "d_out d_in, ... seq_len d_in -> ... seq_len d_out"
        )


class Transformer_block(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, RoPE: RotaryPositionalEmbedding=None,
                  device=None, dtype=None):
        """
        d_model: int 
            Dimensionality of the Transformer block inputs.
        num_heads: int
            Number of heads to use in multi-head self-attention.
        d_ff: int
            Dimensionality of the position-wise feed-forward inner layer.
        """
        super().__init__()

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff

        self.norm1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.norm2 = RMSNorm(d_model, device=device, dtype=dtype)

        if RoPE is None:
            self.MHSA = MultiHeadSelfAttention(
                d_model, num_heads, dtype=dtype, device=device
            )
        else:
            self.MHSA = MultiHeadSelfAttention(
                d_model, num_heads,
                RoPE=RoPE, dtype=dtype, device=device,
            )
        self.ffn = FFN(
            d_model, d_ff, device=device, dtype=dtype
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = x + self.MHSA(self.norm1(x))
        return x0 + self.ffn(self.norm2(x0))


class Transformer_LM(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int,
                 vocab_size: int, context_length: int, num_layers: int,
                 rope_theta: float = None,
                 device=None, dtype=None,
                 ):
        """
        vocab_size: int
            The size of the vocabulary, necessary for determining the dimensionality of the
            token embedding matrix.
        context_length: int 
            The maximum context length, necessary for determining the dimensionality
            of the RoPE sin and cos buffer.
        num_layers: int 
            The number of Transformer blocks to use.
        """
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.context_length=context_length,
        self.num_layers = num_layers
        self.device = device
        self.dtype = dtype

        self.token_embeddings = Embedding(
            vocab_size,
            d_model,
            device=device,
            dtype=dtype,
        )

        if rope_theta is not None:
            self.RoPE = RotaryPositionalEmbedding(
                theta = rope_theta,
                d_k=d_model // num_heads,
                max_seq_len=context_length,
                device=device,
            )

        self.layers = nn.ModuleList(
            [
                Transformer_block(
                    d_model,
                    num_heads,
                    d_ff,
                    RoPE=self.RoPE,
                    dtype=dtype,
                    device=device,
                ) for _ in range (num_layers)
            ]
        )

        self.norm = RMSNorm(d_model, device=device, dtype=dtype)
        self.lm_head = Linear(
            in_features=d_model,
            out_features=vocab_size,
            device=device,
            dtype=dtype,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.token_embeddings(x)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        logits = self.lm_head(x)

        return logits