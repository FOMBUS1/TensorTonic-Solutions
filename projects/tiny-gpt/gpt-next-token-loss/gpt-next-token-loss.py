import torch


def next_token_loss(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Returns the mean cross-entropy over every position whose target is not -1.
    """
    logits = logits.reshape(-1, logits.shape[-1])
    targets = targets.reshape(-1)

    indexes = torch.nonzero(targets != -1)
    logits_filtered = logits[indexes].reshape(-1, logits.shape[-1])
    targets_filtered = targets[indexes]

    log_probs = torch.log_softmax(logits_filtered, dim=-1)

    return -log_probs.gather(-1, targets_filtered).mean().item()
