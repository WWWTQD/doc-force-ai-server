# -*- coding: utf-8 -*-
"""
DocForge Unified High-Capacity AI Model Suite (v7) — 100% Pure PyTorch.

Hệ thống gồm 7 mô hình cốt lõi tự huấn luyện dung lượng lớn (~84.5M tham số, 100% thuần PyTorch):
  1. DocumentCornerSegNet       (~5.20M params)  -> Phát hiện 4 góc & phân đoạn tờ giấy (`models/document_detector_net.pth`)
  2. DocumentRestorationUNet v6 (~18.23M params) -> Khôi phục ảnh, làm trắng nền & rõ nét chữ (`models/restoration_best.pth`)
  3. UnifiedVisualAssetNet      (~12.02M params) -> Logo + Chữ ký + Hình ảnh + Biểu đồ/Sơ đồ (`models/unified_visual_asset_net.pth`)
  4. UnifiedTableStructureNet   (~5.20M params)  -> Lưới đường kẻ bảng đa kiểu + Tách xuống dòng trong ô (`models/unified_table_net.pth`)
  5. UnifiedTypographyNet       (~12.66M params) -> In đậm + In nghiêng + Gạch chân + Font Serif/Sans + Cỡ chữ pt (`models/unified_typography_net.pth`)
  6. UnifiedDocumentLayoutNet   (~9.24M params)  -> Xoay 4 hướng (0/90/180/270) + Gộp đoạn/Tiêu đề + Thụt lề & Căn chỉnh (`models/unified_layout_net.pth`)
  7. VietOCR Camera v4          (~22.40M params) -> Nhận dạng chữ tiếng Việt camera (`models/vietocr_camera_ft.pth`)

Thiết kế ResNet-50 style fast-stem (stride-2 + pool) giúp giữ trọn dung lượng tham số lớn (~85M params)
nhưng tối ưu FLOPs nhanh gấp 6x-8x trên CPU cả khi huấn luyện lẫn chạy Docker thực tế.
Không dùng thêm thư viện ngoài.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock2d(nn.Module):
    """Squeeze-and-Excitation channel attention for 2D CNN feature maps."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(16, channels // reduction)
        self.fc1 = nn.Conv2d(channels, mid, kernel_size=1, bias=True)
        self.fc2 = nn.Conv2d(mid, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = F.adaptive_avg_pool2d(x, 1)
        w = F.silu(self.fc1(w))
        w = torch.sigmoid(self.fc2(w))
        return x * w


class SEResBlock2d(nn.Module):
    """Residual block with two 3x3 convolutions, BatchNorm, SiLU, and SE attention."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dropout: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SEBlock2d(out_ch)
        self.drop = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.bn2(self.conv2(h))
        h = self.se(h)
        return F.silu(h + self.shortcut(x))


class ResGatedMLPBlock(nn.Module):
    """High-capacity Residual Gated MLP block for tabular/geometric layout & cell tasks."""

    def __init__(self, dim: int, dropout: float = 0.10):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 2)
        self.norm1 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.fc1(x).chunk(2, dim=-1)
        h = self.norm1(a * F.gelu(b))
        h = self.drop(h)
        h = self.norm2(self.fc2(h))
        return F.gelu(x + h)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ==============================================================================
# MODEL 2: UnifiedVisualAssetNet (~12.0M params)
# Gộp: Logo/Con dấu + Hình ảnh minh họa + Biểu đồ/Sơ đồ + Chữ ký (+ Nền/Chữ)
# ==============================================================================

VISUAL_ASSET_PATCH_SIZE = 96
VISUAL_ASSET_CLASSES = (
    "background_text",  # 0
    "logo_stamp",       # 1
    "photo_image",      # 2
    "chart_diagram",    # 3
    "signature",        # 4
)


class UnifiedVisualAssetNet(nn.Module):
    """Wide SE-ResNet (~12.0M params) phân loại 5 lớp đối tượng đồ họa/hình ảnh từ patch 3x96x96."""

    def __init__(self, in_channels: int = 3, num_classes: int = 5):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=5, stride=2, padding=2, bias=False),  # 48x48
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 24x24
        )
        self.stage1 = nn.Sequential(
            SEResBlock2d(64, 128, stride=1),        # 24x24
            SEResBlock2d(128, 128, stride=1),
        )
        self.stage2 = nn.Sequential(
            SEResBlock2d(128, 256, stride=2),       # 12x12
            SEResBlock2d(256, 256, stride=1),
        )
        self.stage3 = nn.Sequential(
            SEResBlock2d(256, 512, stride=2),       # 6x6
            SEResBlock2d(512, 512, stride=1),
        )
        self.head = nn.Sequential(
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.SiLU(inplace=True),
            nn.Dropout(0.30),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 1 and self.in_channels == 3:
            x = x.repeat(1, 3, 1, 1)
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        f_avg = F.adaptive_avg_pool2d(h, 1).flatten(1)
        f_max = F.adaptive_max_pool2d(h, 1).flatten(1)
        return self.head(torch.cat([f_avg, f_max], dim=1))


# ==============================================================================
# MODEL 3: UnifiedTableStructureNet (~5.2M params)
# Gộp: TableLineNet (Fast-Stem SE-Residual U-Net) + TableCellLineBreakNet (ResGatedMLP)
# ==============================================================================

CELL_LB_FEAT_DIM = 20


class _SEUNetBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SEBlock2d(out_ch)
        self.skip = (
            nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch))
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.se(self.bn2(self.conv2(h)))
        return F.silu(h + self.skip(x))


class UnifiedTableStructureNet(nn.Module):
    """
    Mạng hợp nhất toàn bộ bài toán Bảng biểu (~5.2M params):
      - Branch A (`forward_lines`): Fast-Stem SE-ResUNet (512x384 -> 256x192 -> ... -> 512x384)
        dự đoán chính xác đường kẻ ngang & dọc (nhanh gấp 4x trên CPU nhờ stem stride-2 + skip độ phân giải đầy đủ).
      - Branch B (`forward_cell_linebreak`): Deep 4-block ResGatedMLP (hidden=512) tách xuống dòng trong từng ô bảng.
    """

    def __init__(
        self,
        ch: Tuple[int, int, int, int] = (24, 48, 96, 192),
        cell_in_dim: int = CELL_LB_FEAT_DIM,
        cell_hidden: int = 512,
    ):
        super().__init__()
        c0, c1, c2, c3 = ch
        self.stem_full = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(inplace=True),
        )
        self.down_stem = nn.Sequential(
            nn.Conv2d(16, c0, kernel_size=3, stride=2, padding=1, bias=False),  # 256x192
            nn.BatchNorm2d(c0),
            nn.SiLU(inplace=True),
        )
        self.e1 = _SEUNetBlock(c0, c0)
        self.e2 = _SEUNetBlock(c0, c1)
        self.e3 = _SEUNetBlock(c1, c2)
        self.mid = nn.Sequential(
            _SEUNetBlock(c2, c3),
            _SEUNetBlock(c3, c3),
        )
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.d3 = _SEUNetBlock(c3 + c2, c2)
        self.d2 = _SEUNetBlock(c2 + c1, c1)
        self.d1 = _SEUNetBlock(c1 + c0, c0)
        self.refine_full = nn.Sequential(
            nn.Conv2d(c0 + 16, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 2, kernel_size=1),
        )

        # Branch B: Intra-Cell Multi-Line Break Classifier
        self.cell_stem = nn.Sequential(
            nn.Linear(cell_in_dim, cell_hidden),
            nn.LayerNorm(cell_hidden),
            nn.GELU(),
        )
        self.cell_blocks = nn.Sequential(
            ResGatedMLPBlock(cell_hidden, dropout=0.12),
            ResGatedMLPBlock(cell_hidden, dropout=0.12),
            ResGatedMLPBlock(cell_hidden, dropout=0.10),
            ResGatedMLPBlock(cell_hidden, dropout=0.08),
        )
        self.cell_head = nn.Linear(cell_hidden, 2)

    def forward_lines(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.stem_full(x)
        s1 = self.e1(self.down_stem(s0))
        s2 = self.e2(self.pool(s1))
        s3 = self.e3(self.pool(s2))
        m = self.mid(self.pool(s3))
        u3 = self.d3(torch.cat([self.up(m), s3], dim=1))
        u2 = self.d2(torch.cat([self.up(u3), s2], dim=1))
        u1 = self.d1(torch.cat([self.up(u2), s1], dim=1))
        up_full = F.interpolate(u1, size=x.shape[2:], mode="bilinear", align_corners=False)
        return self.refine_full(torch.cat([up_full, s0], dim=1))

    def forward_cell_linebreak(self, feat: torch.Tensor) -> torch.Tensor:
        return self.cell_head(self.cell_blocks(self.cell_stem(feat)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            return self.forward_cell_linebreak(x)
        return self.forward_lines(x)


# ==============================================================================
# MODEL 4: UnifiedTypographyNet (~12.4M params)
# Wide SE-ResNet đa nhiệm: Bold + Italic + Underline + Serif/Sans + Font Size (pt)
# ==============================================================================


class UnifiedTypographyNet(nn.Module):
    """Wide SE-ResNet (~12.4M params) dự đoán 5 thuộc tính kiểu chữ từ cửa sổ Native-Height 32x128."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, stride=(1, 2), padding=1, bias=False),  # 32x64
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
        )
        self.stage1 = nn.Sequential(
            SEResBlock2d(64, 128, stride=2),   # 16x32
            SEResBlock2d(128, 128, stride=1),
        )
        self.stage2 = nn.Sequential(
            SEResBlock2d(128, 256, stride=2),  # 8x16
            SEResBlock2d(256, 256, stride=1),
        )
        self.stage3 = nn.Sequential(
            SEResBlock2d(256, 512, stride=2),  # 4x8
            SEResBlock2d(512, 512, stride=1),
        )
        self.dropout = nn.Dropout(0.25)

        def _make_cls_head():
            return nn.Sequential(
                nn.Linear(1024, 256),
                nn.BatchNorm1d(256),
                nn.SiLU(inplace=True),
                nn.Dropout(0.20),
                nn.Linear(256, 2),
            )

        self.head_bold = _make_cls_head()
        self.head_italic = _make_cls_head()
        self.head_serif = _make_cls_head()
        self.head_underline = _make_cls_head()
        self.head_size = nn.Sequential(
            nn.Linear(1024, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(inplace=True),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor):
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        f_avg = F.adaptive_avg_pool2d(h, 1).flatten(1)
        f_max = F.adaptive_max_pool2d(h, 1).flatten(1)
        feat = self.dropout(torch.cat([f_avg, f_max], dim=1))
        return (
            self.head_bold(feat),
            self.head_italic(feat),
            self.head_serif(feat),
            self.head_size(feat).squeeze(-1),
            self.head_underline(feat),
        )


# ==============================================================================
# MODEL 5: UnifiedDocumentLayoutNet (~9.2M params)
# Gộp 3 mô hình: OrientationResNet + DocumentStructureGroupingNet + IndentAlignmentNet
# ==============================================================================

GROUPING_FEAT_DIM = 24
INDENT_FEAT_DIM = 24
NUM_INDENT_CLASSES = 5


class UnifiedDocumentLayoutNet(nn.Module):
    """Mạng hợp nhất toàn bộ Hình học & Bố cục Trang (~9.2M params)."""

    def __init__(
        self,
        num_orient_classes: int = 4,
        group_in_dim: int = GROUPING_FEAT_DIM,
        indent_in_dim: int = INDENT_FEAT_DIM,
        num_indent_classes: int = NUM_INDENT_CLASSES,
        mlp_hidden: int = 384,
    ):
        super().__init__()
        # Branch A: Orientation SE-ResNet giữ phân giải cao 64x64 ở stem để đọc rõ dấu thanh tiếng Việt (0° vs 180°)
        self.orient_stem = nn.Sequential(
            nn.Conv2d(1, 48, kernel_size=5, stride=2, padding=2, bias=False),  # 64x64
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
        )
        self.orient_s1 = nn.Sequential(
            SEResBlock2d(48, 96, stride=2),   # 16x16
            SEResBlock2d(96, 96, stride=1),
        )
        self.orient_s2 = nn.Sequential(
            SEResBlock2d(96, 192, stride=2),  # 8x8
            SEResBlock2d(192, 192, stride=1),
        )
        self.orient_s3 = nn.Sequential(
            SEResBlock2d(192, 384, stride=2),  # 4x4
            SEResBlock2d(384, 384, stride=1),
        )
        self.orient_head = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(384 * 4, 256),
            nn.SiLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(256, num_orient_classes),
        )

        # Branch B: Structure Grouping ResGatedMLP
        self.group_stem = nn.Sequential(
            nn.Linear(group_in_dim, mlp_hidden),
            nn.LayerNorm(mlp_hidden),
            nn.GELU(),
        )
        self.group_blocks = nn.Sequential(
            ResGatedMLPBlock(mlp_hidden, dropout=0.10),
            ResGatedMLPBlock(mlp_hidden, dropout=0.10),
            ResGatedMLPBlock(mlp_hidden, dropout=0.08),
        )
        self.group_head = nn.Linear(mlp_hidden, 3)

        # Branch C: Indent & Alignment Dual-Head ResGatedMLP
        self.indent_stem = nn.Sequential(
            nn.Linear(indent_in_dim, mlp_hidden),
            nn.LayerNorm(mlp_hidden),
            nn.GELU(),
        )
        self.indent_blocks = nn.Sequential(
            ResGatedMLPBlock(mlp_hidden, dropout=0.10),
            ResGatedMLPBlock(mlp_hidden, dropout=0.10),
            ResGatedMLPBlock(mlp_hidden, dropout=0.08),
        )
        self.indent_cls_head = nn.Linear(mlp_hidden, num_indent_classes)
        self.indent_reg_head = nn.Sequential(
            nn.Linear(mlp_hidden, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def forward_orientation(self, x: torch.Tensor) -> torch.Tensor:
        h = self.orient_stem(x)
        h = self.orient_s1(h)
        h = self.orient_s2(h)
        h = self.orient_s3(h)
        # Preserve 2x2 top/bottom/left/right spatial asymmetry for Vietnamese diacritics (0° vs 180°)
        return self.orient_head(F.adaptive_avg_pool2d(h, (2, 2)).flatten(1))

    def forward_grouping(self, feat: torch.Tensor) -> torch.Tensor:
        return self.group_head(self.group_blocks(self.group_stem(feat)))

    def forward_indent(self, feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.indent_blocks(self.indent_stem(feat))
        logits = self.indent_cls_head(h)
        indent_pt = torch.sigmoid(self.indent_reg_head(h)).squeeze(-1) * 300.0
        return logits, indent_pt

    def forward(self, x: torch.Tensor, task: str = "orientation"):
        if task == "orientation":
            return self.forward_orientation(x)
        if task == "grouping":
            return self.forward_grouping(x)
        if task == "indent":
            return self.forward_indent(x)
        raise ValueError(f"Unknown task for UnifiedDocumentLayoutNet: {task}")


# ==============================================================================
# MODEL 1: DocumentCornerSegNet (~5.2M params)
# Tự huấn luyện thuần PyTorch từ đầu (from scratch):
# Phân đoạn 2D vùng tờ giấy + Hồi quy trực tiếp 4 góc (TL, TR, BR, BL) với CoordConv
# ==============================================================================

DOC_DETECTOR_INPUT_SIZE = 192


class DocumentCornerSegNet(nn.Module):
    """
    CoordConv SE-ResUNet + Direct 4-Corner Regression Head (~5.25M params), 100% thuần PyTorch.
    Đầu vào: ảnh RGB chuẩn hóa [0, 1] kích thước (B, 3, H, W) (mặc định 192x192).
    Đầu ra:
      - mask_logits: (B, 1, H, W) phân đoạn vùng tờ giấy chính xác từng pixel
      - corners:     (B, 4, 2) tọa độ 4 góc chuẩn hóa [0, 1] theo thứ tự TL, TR, BR, BL
    """

    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.in_channels = in_channels
        # +2 CoordConv channels (x_norm, y_norm ∈ [-1, 1]) giúp mạng nắm tọa độ biên & góc tuyệt đối
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels + 2, 32, kernel_size=3, stride=2, padding=1, bias=False),  # 128x128
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        self.enc1 = SEResBlock2d(32, 64, stride=2)    # 64x64
        self.enc2 = SEResBlock2d(64, 128, stride=2)   # 32x32
        self.enc3 = SEResBlock2d(128, 192, stride=2)  # 16x16
        self.bottleneck = nn.Sequential(
            SEResBlock2d(192, 256, stride=2),              # 8x8
            SEResBlock2d(256, 256, stride=1, dropout=0.05),
        )

        # UNet Decoder cho mask phân đoạn tờ giấy sắc nét
        self.dec3 = SEResBlock2d(256 + 192, 160, stride=1)  # 16x16
        self.dec2 = SEResBlock2d(160 + 128, 96, stride=1)   # 32x32
        self.dec1 = SEResBlock2d(96 + 64, 64, stride=1)     # 64x64
        self.dec0 = SEResBlock2d(64 + 32, 32, stride=1)     # 128x128
        self.mask_head = nn.Sequential(
            nn.Conv2d(32, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 1, kernel_size=1),
        )

        # Direct 4-Corner Coordinate Regression Head (TL, TR, BR, BL)
        self.corner_pool = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.corner_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(256, 8),
        )

    @staticmethod
    def _append_coords(x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        yy = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype).view(1, 1, h, 1).expand(b, 1, h, w)
        xx = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, 1, w).expand(b, 1, h, w)
        return torch.cat([x, xx, yy], dim=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        in_h, in_w = x.shape[2], x.shape[3]
        x_coord = self._append_coords(x)
        s0 = self.stem(x_coord)
        e1 = self.enc1(s0)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        b = self.bottleneck(e3)

        d3 = self.dec3(torch.cat([F.interpolate(b, size=e3.shape[2:], mode="bilinear", align_corners=False), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[2:], mode="bilinear", align_corners=False), e1], dim=1))
        d0 = self.dec0(torch.cat([F.interpolate(d1, size=s0.shape[2:], mode="bilinear", align_corners=False), s0], dim=1))
        mask_logits = F.interpolate(self.mask_head(d0), size=(in_h, in_w), mode="bilinear", align_corners=False)

        corners = torch.sigmoid(self.corner_head(self.corner_pool(b))).view(-1, 4, 2)
        return mask_logits, corners


def summarize_unified_models() -> Dict[str, int]:
    return {
        "DocumentCornerSegNet": count_parameters(DocumentCornerSegNet()),
        "UnifiedVisualAssetNet": count_parameters(UnifiedVisualAssetNet()),
        "UnifiedTableStructureNet": count_parameters(UnifiedTableStructureNet()),
        "UnifiedTypographyNet": count_parameters(UnifiedTypographyNet()),
        "UnifiedDocumentLayoutNet": count_parameters(UnifiedDocumentLayoutNet()),
    }


if __name__ == "__main__":
    summary = summarize_unified_models()
    for name, n_params in summary.items():
        print(f"{name:28s}: {n_params:,} params ({n_params / 1e6:.2f}M)")
    print(f"Subtotal (5 unified nets)   : {sum(summary.values()):,} params ({sum(summary.values()) / 1e6:.2f}M)")
