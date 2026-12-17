"""Confidence-weighted temporal CE on raw class codes, allowing observed change."""
import torch
import torch.nn.functional as F


def temporal_consistency_loss(logits, previous_codes, previous_confidence, votes,
                              mask, classes, confidence_threshold=0.6):
    if previous_confidence is None:
        return logits.sum()*0.0
    previous_codes=previous_codes.squeeze(1)
    previous_confidence=previous_confidence.squeeze(1)
    index=torch.full_like(previous_codes,-1,dtype=torch.long)
    for i,code in enumerate(classes):
        index[previous_codes==int(code)]=i
    valid=(index>=0)&(previous_codes!=220)&mask.bool()&torch.isfinite(previous_confidence)
    valid &= (previous_confidence>=confidence_threshold)&(previous_confidence<=1)
    # Current observer evidence overrides the memory penalty when its dominant
    # class changes. Only raw votes are used, never temperature-smoothed labels.
    observed=votes.sum(1)>0
    valid &= (~observed)|(votes.argmax(1)==index)
    if not valid.any():
        return logits.sum()*0.0
    loss=F.cross_entropy(logits,index.clamp_min(0),reduction='none')
    # Mask before multiplication: NaN * 0 would otherwise poison the whole batch.
    weights=torch.where(valid, previous_confidence.clamp(0,1), torch.zeros_like(previous_confidence))
    return (loss*weights).sum()/weights.sum().clamp_min(1e-8)
