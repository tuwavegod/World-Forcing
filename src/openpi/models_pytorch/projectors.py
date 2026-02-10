"""Implementation of additional projectors for additional inputs to the VLA models."""
import torch
import torch.nn as nn
import openpi.models.gemma as _gemma

class AlignProjector(nn.Module):
    """
    calculate the alignment between LLM and VGGT embeddings.
    """
    def __init__(
            self,
            llm_dim: int, 
            vggt_dim: int,
            use_vlm_norm: bool = False,
        ) -> None:
        super().__init__()

        self.llm_dim = llm_dim
        self.vggt_dim = vggt_dim

        self.fc1 = nn.Linear(self.llm_dim, 2 * self.vggt_dim, bias=True)
        self.fc2 = nn.Linear(2 * self.vggt_dim, 2 * self.vggt_dim, bias=True)
        self.act_fn1 = nn.GELU()
        
        self.vlm_norm = nn.LayerNorm(llm_dim) if use_vlm_norm else None

        self.initialize_weights()
    
    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

    def align_dimension(self, LLM_embedding: torch.Tensor = None) -> torch.Tensor:
        if self.vlm_norm is not None:
            LLM_embedding = self.vlm_norm(LLM_embedding)
        projected_features = self.fc1(LLM_embedding)
        projected_features = self.act_fn1(projected_features)
        projected_features = self.fc2(projected_features)
        return projected_features
    
    def compute_align_loss_cosine(self, vision_hidden, vggt_hidden, align_mask):
        # vision_hidden has a shape of (bs, N, D)
        def mean_flat(x):
            return torch.mean(x, dim=list(range(1, len(x.size()))))
        align_loss = 0
        bsz = vision_hidden.shape[0]
        for _vision, _vggt, _mask in zip(vision_hidden, vggt_hidden, align_mask):
            _vision = torch.nn.functional.normalize(_vision, dim=-1)
            _vggt = torch.nn.functional.normalize(_vggt, dim=-1)
            # align_loss += 1 - torch.mean(vision_hidden * vggt_hidden).sum(dim=-1).mean()
            align_loss += 1 - mean_flat((_vision * _vggt)[_mask].sum(dim=-1))  # Cosine similarity loss
        align_loss /= bsz  # Average over batch size
        return align_loss
    
    def forward(self, LLM_emb, target_emb, align_mask):
        # project vla dimension and calculate align loss
        LLM_emb = self.align_dimension(LLM_emb)
        align_loss = self.compute_align_loss_cosine(LLM_emb, target_emb, align_mask).mean()  # mean for sequence length
        return align_loss


class SVDAlignProjector(nn.Module):
    """
    Projects Ctrl-World SVD latents to OpenPI intermediate layer embeddings.
    Used to align video generation model outputs with OpenPI's visual understanding.
    """
    def __init__(
            self, 
            llm_dim: int, 
            svd_latent_dim: int = 4,
            svd_spatial_size: tuple = (24, 40),  # H, W of SVD latent
            align_loss_type: str = "cosine",
            use_vlm_norm: bool = False,
        ) -> None:
        super().__init__()
        self.llm_dim = llm_dim
        self.svd_latent_dim = svd_latent_dim
        self.svd_spatial_size = svd_spatial_size
        self.align_loss_type = align_loss_type
        
        # Calculate flattened SVD feature dimension
        self.svd_flatten_dim = svd_latent_dim * svd_spatial_size[0] * svd_spatial_size[1]
        
        # Projection layers to map SVD latents to OpenPI embedding space
        self.fc1 = nn.Linear(self.svd_flatten_dim, 2 * self.llm_dim, bias=True)
        self.fc2 = nn.Linear(2 * self.llm_dim, self.llm_dim, bias=True)
        self.act_fn1 = nn.GELU()
        
        self.vlm_norm = nn.LayerNorm(llm_dim) if use_vlm_norm else None

        self.initialize_weights()
    
    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

    def align_dimension(self, svd_latents: torch.Tensor = None) -> torch.Tensor:
        """
        Project SVD latents to OpenPI embedding space.
        Args:
            svd_latents: (B, C, H, W) or (B, T, C, H, W) SVD latent features
        Returns:
            projected_features: (B, D) or (B, T, D) where D is llm_dim
        """
        # Handle both single frame and multi-frame inputs
        if svd_latents.ndim == 5:  # (B, T, C, H, W)
            B, T, C, H, W = svd_latents.shape
            svd_latents = svd_latents.reshape(B * T, C, H, W)
            multi_frame = True
        else:  # (B, C, H, W)
            B, C, H, W = svd_latents.shape
            multi_frame = False
        
        # Flatten spatial dimensions: (B, C*H*W)
        svd_flat = svd_latents.reshape(svd_latents.shape[0], -1)
        
        # Project to OpenPI embedding space
        projected_features = self.fc1(svd_flat)
        projected_features = self.act_fn1(projected_features)
        projected_features = self.fc2(projected_features)
        
        if self.vlm_norm is not None:
            projected_features = self.vlm_norm(projected_features)
        
        # Reshape back if multi-frame
        if multi_frame:
            projected_features = projected_features.reshape(B, T, -1)
        
        return projected_features
    
    def compute_align_loss_cosine(self, svd_features, openpi_hidden):
        """
        Compute cosine similarity loss between SVD features and OpenPI hidden states.
        Args:
            svd_features: (B, D) or (B, T, D) projected SVD features
            openpi_hidden: (B, N, D) OpenPI hidden states
        Returns:
            align_loss: scalar loss value
        """
        def mean_flat(x):
            return torch.mean(x, dim=list(range(1, len(x.size()))))
        
        # If svd_features is (B, D), expand to (B, 1, D) for broadcasting
        if svd_features.ndim == 2:
            svd_features = svd_features.unsqueeze(1)  # (B, 1, D)
        
        # Normalize features
        svd_features_norm = torch.nn.functional.normalize(svd_features, dim=-1)
        openpi_hidden_norm = torch.nn.functional.normalize(openpi_hidden, dim=-1)
        
        # Compute cosine similarity: (B, T, D) x (B, N, D) -> (B, T, N)
        # We want to align each SVD frame with the corresponding OpenPI patches
        # For simplicity, we compute mean similarity across all patches
        similarity = torch.einsum('btd,bnd->btn', svd_features_norm, openpi_hidden_norm)
        
        # Average similarity across patches and frames
        align_loss = 1 - similarity.mean()
        
        return align_loss
    
    def forward(self, svd_latents, openpi_hidden):
        """
        Compute alignment loss between SVD latents and OpenPI hidden states.
        Args:
            svd_latents: (B, C, H, W) or (B, T, C, H, W) SVD latent features
            openpi_hidden: (B, N, D) OpenPI hidden states from intermediate layer
        Returns:
            align_loss: scalar loss value
        """
        if self.align_loss_type == "cosine":
            # Project SVD latents to OpenPI embedding space
            svd_features = self.align_dimension(svd_latents)
            # Compute alignment loss
            align_loss = self.compute_align_loss_cosine(svd_features, openpi_hidden)
            return align_loss
        else:
            raise NotImplementedError(f"Align loss type {self.align_loss_type} is not implemented.")
