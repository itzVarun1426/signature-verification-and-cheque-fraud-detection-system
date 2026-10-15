import torch
import torch.nn as nn
import torch.nn.functional as F

class SiameseCNN(nn.Module):
    """
    Lightweight Siamese Convolutional Neural Network for offline signature verification.
    
    Extracts a 64-dimensional feature embedding from a 1x150x150 signature image
    and computes the Euclidean distance between a pair of embeddings.
    """
    def __init__(self, embedding_dim: int = 64):
        super(SiameseCNN, self).__init__()
        
        # Shared Convolutional Feature Extractor
        self.feature_extractor = nn.Sequential(
            # Conv Block 1: 1 x 150 x 150 -> 16 x 75 x 75
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Conv Block 2: 16 x 75 x 75 -> 32 x 37 x 37
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Conv Block 3: 32 x 37 x 37 -> 64 x 18 x 18
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Conv Block 4: 64 x 18 x 18 -> 128 x 4 x 4
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        
        # Dense FC Embedding Head
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, embedding_dim),
        )

    def forward_one(self, x: torch.Tensor) -> torch.Tensor:
        """Extract feature embedding for a single signature image."""
        features = self.feature_extractor(x)
        embedding = self.fc(features)
        return embedding

    def forward(self, x1: torch.Tensor, x2: torch.Tensor):
        """
        Forward pass for a pair of signatures.
        Returns:
            embedding1: (B, embedding_dim)
            embedding2: (B, embedding_dim)
            distance: (B,) pairwise Euclidean distance
        """
        emb1 = self.forward_one(x1)
        emb2 = self.forward_one(x2)
        # Pairwise Euclidean distance
        distance = F.pairwise_distance(emb1, emb2)
        return emb1, emb2, distance


class ContrastiveLoss(nn.Module):
    """
    Contrastive Loss Function for Siamese Networks.
    
    L(d, y) = 0.5 * y * d^2 + 0.5 * (1 - y) * max(0, margin - d)^2
    
    where y = 1 for Genuine pairs (encourage d -> 0)
          y = 0 for Forged/Negative pairs (encourage d >= margin)
    """
    def __init__(self, margin: float = 1.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin

    def forward(self, distance: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        loss_genuine = label * torch.pow(distance, 2)
        loss_forged = (1.0 - label) * torch.pow(torch.clamp(self.margin - distance, min=0.0), 2)
        loss = 0.5 * (loss_genuine + loss_forged)
        return torch.mean(loss)
