import torch
import torch.nn as nn
import torch.nn.functional as F

class Class_PixelNCELoss(nn.Module):
    def __init__(self):
        super(Class_PixelNCELoss, self).__init__()

    def dice_similarity(self, outputs, targets):
        # outputs, targets: (B, C, H, W)
        # Flatten the spatial dimensions
        outputs = outputs.view(outputs.size(0), outputs.size(1), -1)  # (B, C, H*W)
        targets = targets.view(targets.size(0), targets.size(1), -1)  # (B, C, H*W)

        # Compute intersection and union
        intersection = (outputs * targets).sum(dim=2)  # (B, C)
        outputs_sum = outputs.sum(dim=2)  # (B, C)
        targets_sum = targets.sum(dim=2)  # (B, C)

        # Compute Dice similarity
        dice_sim = (2. * intersection) / (outputs_sum + targets_sum + 1e-6)  # (B, C)
        return dice_sim

    def forward(self, feats1, feats2):
        # feats1, feats2: (B, C, H, W)
        assert feats1.shape == feats2.shape, "The shape of feats1 and feats2 should be the same"

        # Apply softmax to get probabilities
        probs1 = torch.softmax(feats1.view(feats1.size(0), feats1.size(1), -1), dim=1)
        probs2 = torch.softmax(feats2.view(feats2.size(0), feats2.size(1), -1), dim=1)

        # Compute Dice similarity matrix using the dice_similarity method
        dice_sim = self.dice_similarity(probs1, probs2)

        # Reshape dice_sim to (B, C, C) for further processing
        dice_sim = dice_sim.view(feats1.size(0), feats1.size(1), feats1.size(1))

        # Create a mask for positive and negative samples
        mask = torch.eye(feats1.size(1), device=feats1.device).repeat(feats1.size(0), 1, 1)
        positive_mask = ~mask
        negative_mask = mask

        # Apply the mask to get positive and negative similarities
        positive_similarities = dice_sim.masked_select(positive_mask.view(feats1.size(0), -1).float())
        negative_similarities = dice_sim.masked_select(negative_mask.view(feats1.size(0), -1).float())

        # Calculate the contrastive loss using Dice similarities
        logits = torch.cat([positive_similarities.unsqueeze(-1), negative_similarities.unsqueeze(-1)], dim=-1)
        labels = torch.zeros_like(logits[:, 0], device=feats1.device).long()
        loss = F.cross_entropy(logits, labels)

        return loss

class Class_Wise_Contrastive_Lossc(nn.Module):
    def __init__(self, temperature=0.1, num_classes=5):
        super(Class_Wise_Contrastive_Lossc, self).__init__()
        self.temperature = temperature
        self.num_classes = num_classes

    def generalized_dice_loss(self, outputs, targets):
        # Compute weights for each class
        targets_sum = targets.sum(dim=2) + 1e-6  # (B, C)
        weights = 1.0 / targets_sum  # (B, C)
        weights = weights / weights.sum(dim=1, keepdim=True)  # Normalize weights

        # Compute intersection and union
        intersection = (outputs * targets).sum(dim=2)  # (B, C)
        outputs_sum = outputs.sum(dim=2)  # (B, C)
        union = outputs_sum + targets_sum  # (B, C)

        # Compute Generalized Dice Loss
        dice_sim = (2. * intersection * weights) / (union * weights + 1e-6)  # (B, C)
        gdl = 1 - dice_sim.mean()
        return dice_sim, gdl

    def forward(self, feats1, feats2):
        assert feats1.shape == feats2.shape, "The shape of feats1 and feats2 should be the same"

        feats1 = feats1.view(feats1.size(0), feats1.size(1), -1)  # (B, C, H*W)
        feats2 = feats2.view(feats2.size(0), feats2.size(1), -1)  # (B, C, H*W)

        feats1 = torch.softmax(feats1 / self.temperature, dim=1)
        feats2 = torch.softmax(feats2 / self.temperature, dim=1)

        # Compute Generalized Dice similarity matrix and loss
        dice_sim, gdl_loss = self.generalized_dice_loss(feats1, feats2)  # (B, C)

        positive_mask = torch.eye(self.num_classes, device=feats1.device).repeat(feats1.size(0), 1, 1)  # (B, C, C)
        negative_mask = 1 - positive_mask  # (B, C, C)

        positive_similarities = dice_sim.unsqueeze(1) * positive_mask  # (B, C, C)
        negative_similarities = dice_sim.unsqueeze(1) * negative_mask  # (B, C, C)

        logits = torch.cat([positive_similarities, negative_similarities], dim=1)  # (B, 2C, C)
        labels = torch.zeros(feats1.size(0), self.num_classes, device=feats1.device).long()  # (B, C)

        contrastive_loss = F.cross_entropy(logits.view(-1, 2 * self.num_classes), labels.view(-1))

        # Total loss
        total_loss = contrastive_loss + gdl_loss

        return total_loss

