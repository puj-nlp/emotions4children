import torch
import torch.nn as nn

class MultimodalModel(nn.Module):
    def __init__(self, bert_encoder, swin_encoder, text_feature_dim, image_feature_dim, num_classes):
        super().__init__()

        self.bert_encoder = bert_encoder
        self.swin_encoder = swin_encoder

        self.text_proj = nn.Linear(text_feature_dim, 256)
        self.image_proj = nn.Linear(image_feature_dim, 256)

        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, input_ids, attention_mask, images):
        # ===== Texto =====
        text_outputs = self.bert_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        text_features = text_outputs.last_hidden_state[:, 0, :]   # [B, text_feature_dim]
        text_features = self.text_proj(text_features)             # [B, 256]

        # ===== Imagen =====
        image_features = self.swin_encoder.forward_features(images)

        # Convertir salida de Swin a vector [B, image_feature_dim]
        if image_features.dim() == 4:
            # Caso [B, H, W, C]
            if image_features.shape[-1] == self.image_proj.in_features:
                image_features = image_features.mean(dim=(1, 2))
            # Caso [B, C, H, W]
            elif image_features.shape[1] == self.image_proj.in_features:
                image_features = image_features.mean(dim=(2, 3))

        elif image_features.dim() == 3:
            # Caso [B, N, C]
            image_features = image_features.mean(dim=1)

        image_features = self.image_proj(image_features)          # [B, 256]

        # ===== Fusión =====
        fused_features = torch.cat((text_features, image_features), dim=1)  # [B, 512]

        # ===== Clasificación =====
        logits = self.classifier(fused_features)

        return logits