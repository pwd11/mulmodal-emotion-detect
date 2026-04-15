import torch
import torch.nn as nn
import torch.nn.functional as F

from ...subNets.cbam import CBAM
from ...singleTask.model.router import router


class EMOE(nn.Module):
    def __init__(self, args):
        super().__init__()
        if args.dataset_name != "emo_data":
            raise ValueError("This model only supports dataset_name='emo_data'.")

        d_model = int(args.get("d_model", 256))
        num_classes = int(args.get("num_classes", 7))
        fea_dim = int(args.get("fea_dim", 512))
        cbam_reduction = int(args.get("cbam_reduction", 16))
        self.temperature = float(args.get("temperature", 0.1))
        self.output_dropout = float(args.get("dropout", 0.1))

        def make_attn_cnn(in_channels):
            return nn.Sequential(
                nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                CBAM(32, reduction_ratio=cbam_reduction),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                CBAM(64, reduction_ratio=cbam_reduction),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                CBAM(128, reduction_ratio=cbam_reduction),
                nn.AdaptiveAvgPool2d((1, 1)),
            )

        # phys: [B, 2, H, W]
        self.phys_cnn = make_attn_cnn(2)
        self.phys_fc = nn.Linear(128, d_model)

        # frame: [B, 3, H, W]
        self.frame_cnn = make_attn_cnn(3)
        self.frame_fc = nn.Linear(128, d_model)

        # fea: [B, T, D]
        self.fea_proj = nn.Linear(fea_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=8,
            dim_feedforward=4 * d_model,
            dropout=self.output_dropout,
            activation="gelu",
            batch_first=True,
        )
        self.fea_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)

        self.Router = router(d_model * 3, 3, self.temperature)

        # unimodal heads
        self.proj1_l = nn.Linear(d_model, d_model)
        self.proj2_l = nn.Linear(d_model, d_model)
        self.out_layer_l = nn.Linear(d_model, num_classes)
        self.proj1_v = nn.Linear(d_model, d_model)
        self.proj2_v = nn.Linear(d_model, d_model)
        self.out_layer_v = nn.Linear(d_model, num_classes)
        self.proj1_a = nn.Linear(d_model, d_model)
        self.proj2_a = nn.Linear(d_model, d_model)
        self.out_layer_a = nn.Linear(d_model, num_classes)

        # fusion head
        self.proj1_c = nn.Linear(d_model, d_model)
        self.proj2_c = nn.Linear(d_model, d_model)
        self.out_layer_c = nn.Linear(d_model, num_classes)

    def _mlp_head(self, x, p1, p2):
        z = p2(F.dropout(F.relu(p1(x), inplace=True), p=self.output_dropout, training=self.training))
        return z + x

    def forward(self, fea_seq, phys_img, frame_img):
        p = self.phys_fc(self.phys_cnn(phys_img).flatten(1))
        v = self.frame_fc(self.frame_cnn(frame_img).flatten(1))
        f = self.fea_encoder(self.fea_proj(fea_seq)).mean(dim=1)

        m_w = self.Router(torch.cat([p, v, f], dim=1))

        l_proj = self._mlp_head(f, self.proj1_l, self.proj2_l)
        v_proj = self._mlp_head(v, self.proj1_v, self.proj2_v)
        a_proj = self._mlp_head(p, self.proj1_a, self.proj2_a)
        logits_l = self.out_layer_l(l_proj)
        logits_v = self.out_layer_v(v_proj)
        logits_a = self.out_layer_a(a_proj)

        c_fusion = (
            l_proj * m_w[:, 0].unsqueeze(1)
            + v_proj * m_w[:, 1].unsqueeze(1)
            + a_proj * m_w[:, 2].unsqueeze(1)
        )
        c_proj = self._mlp_head(c_fusion, self.proj1_c, self.proj2_c)
        logits_c = self.out_layer_c(c_proj)

        return {
            "logits_c": logits_c,
            "logits_l": logits_l,
            "logits_v": logits_v,
            "logits_a": logits_a,
            "channel_weight": m_w,
            "c_proj": c_proj,
            "l_proj": l_proj,
            "v_proj": v_proj,
            "a_proj": a_proj,
            "c_fea": c_fusion,
        }
