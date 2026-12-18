# losses/paleo.py
"""
Composite loss functions for paleoclimate land cover prediction with multiple observers.
Includes standard soft-target CE, focal, dice losses, and new distance-aware soft targets
that redistribute observer votes based on ecological similarity between classes.
"""

import numpy as np
import torch
import torch.nn.functional as F


def redistribute_votes_by_distance_torch(votes: torch.Tensor,
                                         dist_matrix: torch.Tensor,
                                         temperature: float = 0.5) -> torch.Tensor:
    """Redistribute observer votes across classes based on ecological distances (torch version).
    
    Args:
        votes: (B, K, H, W) or (K, H, W) vote counts
        dist_matrix: (K, K) symmetric distance matrix
        temperature: softmax temperature for redistribution
        
    Returns:
        redistributed: (B, K, H, W) or (K, H, W) fractional votes
    """
    # Handle batching
    if votes.dim() == 3:
        K, H, W = votes.shape
        votes = votes.unsqueeze(0)
        squeeze_batch = True
    else:
        B, K, H, W = votes.shape
        squeeze_batch = False
    
    B = votes.shape[0]
    
    # Compute redistribution weights: for source j, softmax over targets i
    logits = -dist_matrix / float(temperature)
    logits = logits - logits.max(dim=1, keepdim=True)[0]  # numerical stability
    weights = torch.softmax(logits, dim=1)  # (K, K)
    
    # Apply redistribution: redistribute = weights^T @ votes
    votes_flat = votes.reshape(B, K, -1)  # (B, K, H*W)
    redistributed = torch.einsum('ij,bjk->bik', weights.T, votes_flat)  # (B, K, H*W)
    redistributed = redistributed.reshape(B, K, H, W)
    
    if squeeze_batch:
        redistributed = redistributed.squeeze(0)
    
    return redistributed


def compute_distance_aware_targets_torch(votes: torch.Tensor,
                                        dist_matrix: torch.Tensor,
                                        alpha0: float = 0.2,
                                        temperature: float = 0.5) -> torch.Tensor:
    """Compute soft targets incorporating distance redistribution (torch version).
    
    Args:
        votes: (B, K, H, W) or (K, H, W) vote counts
        dist_matrix: (K, K) distance matrix
        alpha0: pseudocount prior
        temperature: redistribution temperature
        
    Returns:
        y_soft: (B, K, H, W) or (K, H, W) soft target probabilities
    """
    # Redistribute votes by distance
    votes_redistributed = redistribute_votes_by_distance_torch(votes, dist_matrix, temperature)
    
    # Add pseudocount prior and normalize
    alpha_params = votes_redistributed + alpha0
    denom = torch.clamp(alpha_params.sum(dim=-3, keepdim=True), min=1e-6)
    y_soft = alpha_params / denom
    
    return y_soft


def soft_ce_from_probs(logits, y_soft, class_weights=None, reduction='none'):
    logp = F.log_softmax(logits, dim=1)
    loss = -(y_soft * logp)
    if class_weights is not None:
        loss = loss * class_weights.view(1, -1, 1, 1) 
    loss = loss.sum(dim=1)  # [B,H,W]
    if reduction=='mean': return loss.mean()
    return loss

def focal_modulation(pred_probs, y_soft, gamma=1.5):
    pt = (pred_probs * y_soft).sum(dim=1)  # [B,H,W]
    return (1. - pt).clamp_(0,1).pow(gamma)

def dice_loss_soft(pred_probs, y_soft, eps=1e-6):
    # per-class dice, average over classes
    numer = 2 * (pred_probs * y_soft).sum(dim=(2,3))
    denom = (pred_probs.pow(2) + y_soft.pow(2)).sum(dim=(2,3)) + eps
    dice = 1. - (numer / denom)  # [B,C]
    return dice.mean(dim=1)  # [B]


def expected_distance_loss(pred_probs, y_soft, D):
    # D: [C,C], pred_probs/y_soft: [B,C,H,W]
    Dn = D / (D.max() + 1e-6)
    Dy = torch.tensordot(Dn, y_soft, dims=([1], [1]))  # [C,B,H,W]
    Dy = Dy.permute(1, 0, 2, 3)  # [B,C,H,W]
    cost = (pred_probs * Dy).sum(dim=1)  # [B,H,W]
    return cost

def dirichlet_nll(logits, alpha, eps=1e-6):
    # alpha: [B,C,H,W] dirichlet parameters (>0)
    logp = F.log_softmax(logits, dim=1)
    return -((alpha - 1.0) * logp).sum(dim=1)  # [B,H,W]

# def expected_distance_loss(pred_probs, y_soft, D):
#     # D: [C,C], pred_probs/y_soft: [B,C,H,W]
#     # compute p^T D y per pixel
#     B,C,H,W = pred_probs.shape
#     D = D / (D.max() + 1e-6)
#     Dy = torch.tensordot(D, y_soft, dims=([1],[1]))  # [C,B,H,W]
#     Dy = Dy.permute(1,0,2,3)  # [B,C,H,W]
#     cost = (pred_probs * Dy).sum(dim=1)  # [B,H,W]
#     return cost

def masked_weighted_mean(loss_map, mask, weight=None, eps=1e-6):
    m = (mask>0).float()
    if weight is None:
        denom = m.sum() + eps
        return (loss_map * m).sum() / denom
    else:
        w = weight * m
        denom = w.sum() + eps
        return (loss_map * w).sum() / denom

class PaleoCompositeLoss(torch.nn.Module):
    """
    Lambda vector order:
      λ_ce      : cross-entropy term on the Dirichlet means (required)
      λ_dist    : ecological distance penalty pᵀ D y
      λ_focal   : modulation of CE with focal-style weight
      λ_dice    : soft Dice penalty averaged over classes
      λ_dirichlet (optional): negative log-likelihood of the full Dirichlet counts
    """
    def __init__(self, lambdas=(1.0, 0.5, 0.5, 0.5), gamma=1.5, class_weights=None, D=None):
        super().__init__()
        if D is not None:
            if isinstance(D, torch.Tensor):
                D_buf = D.detach().clone().float()
            else:
                D_buf = torch.tensor(D, dtype=torch.float32)
            self.register_buffer('D', D_buf)
        else:
            self.D = None
        if class_weights is not None:
            cw = torch.as_tensor(class_weights, dtype=torch.float32)
            self.register_buffer('class_weights', cw)
        else:
            self.class_weights = None
        if len(lambdas) == 4:
            self.l_ce, self.l_dist, self.l_focal, self.l_dice = lambdas
            self.l_dirichlet = 0.0
        elif len(lambdas) == 5:
            self.l_ce, self.l_dist, self.l_focal, self.l_dice, self.l_dirichlet = lambdas
        else:
            raise ValueError("lambdas must have 4 (CE,dist,focal,dice) or 5 (+dirichlet) entries.")
        self.gamma = gamma
    def forward(self, logits, y_soft, mask, weight=None, alpha=None):
        P = F.softmax(logits, dim=1)
        class_weights = getattr(self, "class_weights", None)
        ce = soft_ce_from_probs(logits, y_soft, class_weights=class_weights)            # [B,H,W]
        focal_w = focal_modulation(P, y_soft, self.gamma)  # [B,H,W]
        foc = ce * focal_w
        if self.l_dist > 0.0 and self.D is not None:
            dist = expected_distance_loss(P, y_soft, self.D)   # [B,H,W]
        else:
            dist = torch.zeros_like(ce)
        dice = dice_loss_soft(P, y_soft)                   # [B]
        # broadcast dice to map
        dice_map = dice.view(-1,1,1).expand_as(ce)
        dirichlet = torch.zeros_like(ce)
        if self.l_dirichlet > 0.0 and alpha is not None:
            dirichlet = dirichlet_nll(logits, alpha)  # [B,H,W]
        loss_map = (
            self.l_ce*ce +
            self.l_focal*foc +
            self.l_dice*dice_map +
            self.l_dist*dist +
            self.l_dirichlet*dirichlet
        )
        return masked_weighted_mean(loss_map, mask, weight)


class PaleoDistanceAwareLoss(torch.nn.Module):
    """
    Extended composite loss with distance-aware vote redistribution.
    
    This loss redistributes observer votes across classes based on ecological distances,
    so that similar classes (short distance) 'borrow' votes from each other.
    
    This creates smoother learning targets when multiple observers disagree on a pixel,
    especially when the disagreement involves ecologically similar classes.
    
    Lambda vector order:
      λ_ce      : cross-entropy with distance-aware soft targets
      λ_focal   : focal modulation (1 - pt)^γ
      λ_dice    : soft Dice penalty over classes
      λ_dirichlet (optional): Dirichlet multinomial NLL
      
    Parameters:
      D: (K, K) ecological distance matrix (symmetric)
      lambdas: tuple of weights (default: (1.0, 0.5, 0.5, 0.0))
      temperature: softmax temperature for vote redistribution (lower=sharper, default=0.5)
      alpha0: pseudocount prior for soft targets (default=0.2)
      gamma_focal: focal loss exponent (default=1.5)
    """
    
    def __init__(self, D, lambdas=(1.0, 0.5, 0.5, 0.0), 
                 temperature=0.5, alpha0=0.2, gamma_focal=1.5):
        super().__init__()
        if isinstance(D, torch.Tensor):
            D_buf = D.detach().clone().float()
        else:
            D_buf = torch.tensor(D, dtype=torch.float32)
        self.register_buffer('D', D_buf)
        
        if len(lambdas) == 4:
            self.l_ce, self.l_focal, self.l_dice, self.l_dirichlet = lambdas
        else:
            raise ValueError("lambdas must have 4 entries: (ce, focal, dice, dirichlet)")
        
        self.temperature = temperature
        self.alpha0 = alpha0
        self.gamma_focal = gamma_focal
    
    def forward(self, logits, votes, mask, weight=None, alpha=None):
        """
        Args:
            logits: (B, K, H, W) model outputs
            votes: (B, K, H, W) vote counts from multiple observers
            mask: (B, H, W) valid pixel mask
            weight: (B, H, W) optional per-pixel weights
            alpha: (B, K, H, W) optional Dirichlet parameters (for Dirichlet term)
            
        Returns:
            loss: scalar
        """
        B, K, H, W = logits.shape
        device = logits.device
        
        # Compute distance-aware soft targets
        y_soft = compute_distance_aware_targets_torch(
            votes, self.D, alpha0=self.alpha0, temperature=self.temperature
        )
        
        # Softmax for predictions
        P = F.softmax(logits, dim=1)  # (B, K, H, W)
        
        # CE term
        logp = F.log_softmax(logits, dim=1)
        ce_per_pixel = -(y_soft * logp).sum(dim=1)  # (B, H, W)
        
        # Focal term: (1 - pt)^gamma where pt = sum(P * y_soft)
        pt = (P * y_soft).sum(dim=1)  # (B, H, W)
        focal_weight = (1.0 - pt).clamp(0, 1).pow(self.gamma_focal)
        focal_per_pixel = ce_per_pixel * focal_weight
        
        # Dice term: per-class dice averaged
        numer = 2.0 * (P * y_soft).sum(dim=(2, 3))  # (B, K)
        denom = (P.pow(2) + y_soft.pow(2)).sum(dim=(2, 3)) + 1e-6
        dice = 1.0 - (numer / denom)  # (B, K)
        dice_per_pixel = dice.mean(dim=1, keepdim=True).expand(-1, H, W)  # (B, H, W)
        
        # Dirichlet term (optional)
        dirichlet_per_pixel = 0.0
        if self.l_dirichlet > 0.0 and alpha is not None:
            alpha_clamped = torch.clamp(alpha, min=1e-8)
            logp_expanded = F.log_softmax(logits, dim=1)
            dirichlet_per_pixel = -((alpha_clamped - 1.0) * logp_expanded).sum(dim=1)
        
        # Combine terms
        loss_map = (
            self.l_ce * ce_per_pixel +
            self.l_focal * focal_per_pixel +
            self.l_dice * dice_per_pixel +
            self.l_dirichlet * dirichlet_per_pixel
        )
        
        # Mask and reduce
        mask_f = (mask > 0).float()
        if weight is None:
            denom = mask_f.sum().clamp_min(1.0)
            return (loss_map * mask_f).sum() / denom
        else:
            w = weight * mask_f
            denom = w.sum().clamp_min(1.0)
            return (loss_map * w).sum() / denom
