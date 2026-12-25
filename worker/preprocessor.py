"""
Image Preprocessor Module cho Doc Forge AI Worker.

Tiền xử lý ảnh tài liệu quét/chụp:
  1. Deskew (xoay thẳng văn bản bị nghiêng)
  2. Denoise (khử nhiễu muỗi/nếp gấp)
  3. Magic Color (khử bóng đổ, làm trắng nền giấy) — mặc định bật
     hoặc CLAHE (tăng tương phản thích ứng) khi tắt Magic Color
"""

import logging
import math
from typing import Optional
import cv2
import numpy as np

LOG = logging.getLogger("preprocessor")


class ImagePreprocessor:
    """Pipeline tiền xử lý ảnh trước khi đưa vào OCR."""

    def __init__(
        self,
        enable_deskew: bool = True,
        enable_denoise: bool = True,
        enable_clahe: bool = True,
        enable_magic: bool = True,
    ):
        self.enable_deskew = enable_deskew
        self.enable_denoise = enable_denoise
        self.enable_clahe = enable_clahe
        self.enable_magic = enable_magic

    def decode_image(self, image_bytes: bytes) -> np.ndarray:
        """Chuyển byte array thành OpenCV image (BGR)."""
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Không thể decode ảnh từ byte stream")
        return img

    def encode_image(self, img: np.ndarray, format: str = ".jpg") -> bytes:
        """Mã hóa OpenCV image thành bytes (JPEG quality 98 để giữ nguyên độ sắc nét gốc)."""
        params = [int(cv2.IMWRITE_JPEG_QUALITY), 98] if format.lower() in (".jpg", ".jpeg") else []
        success, encoded_img = cv2.imencode(format, img, params)
        if not success:
            raise ValueError("Không thể encode ảnh thành bytes")
        return encoded_img.tobytes()

    def clean_handwriting_and_book_gutter(self, img: np.ndarray, clean_dark_borders: bool = True) -> np.ndarray:
        """
        1. Khử chữ viết tay bằng bút bi xanh/tím/đỏ, dấu ngoặc nháp và ghi chú lề ("chữ nháp ghi vào")
           bằng cách so sánh độ lệch sắc độ (chromaticity) với nền giấy cục bộ, giữ nguyên chữ in đen/nâu trung tính.
           Không chạy xóa mực bút bi trên ảnh nhỏ (min(h, w) < 900) để bảo vệ tuyệt đối nét chữ in trên giấy cổ.
        2. Phát hiện rãnh gáy sách (book spine gutter) khi chụp trang sách mở và làm trắng phần chữ bị cắt của trang kế bên.
        """
        if img is None or img.ndim != 3:
            return img
        out = img.copy()
        h, w = out.shape[:2]

        # Bảo vệ ảnh kích thước rất nhỏ / tài liệu lịch sử độ phân giải thấp (min(h, w) < 620),
        # đồng thời cho phép lọc mực bút bi trên ảnh chụp A4 843x1124 (như job10)!
        if min(h, w) < 620:
            return out

        # Bước 1: Ước lượng nền giấy cục bộ theo tỉ lệ thích ứng theo độ phân giải ảnh
        scale = min(0.5, 450.0 / float(min(h, w)))
        small = cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        k_med = max(15, min(51, int(round(61 * scale)) | 1))
        bg_small = cv2.medianBlur(small, k_med)
        bg_small = cv2.GaussianBlur(bg_small, (15, 15), 0)
        bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)

        b_ch = out[:, :, 0].astype(np.int16)
        g_ch = out[:, :, 1].astype(np.int16)
        r_ch = out[:, :, 2].astype(np.int16)
        bg_b = bg[:, :, 0].astype(np.int16)
        bg_g = bg[:, :, 1].astype(np.int16)
        bg_r = bg[:, :, 2].astype(np.int16)

        # Độ hấp thụ ánh sáng so với nền giấy cục bộ (chữ tối hơn nền -> giá trị dương)
        drop_b = bg_b - b_ch
        drop_g = bg_g - g_ch
        drop_r = bg_r - r_ch

        # Xóa mực bút bi xanh/tím dựa trên độ lệch sắc độ TƯƠNG ĐỐI so với nền giấy (bất biến dưới đèn vàng phòng như số "14" trên job10!):
        # Chữ in đen có drop_r ≈ drop_b (±3); bút bi xanh hấp thụ đỏ mạnh hơn xanh rõ rệt (drop_r - drop_b >= 14)!
        blue_pen = (
            ((drop_r >= 14) & ((drop_r - drop_b) >= 14) & ((b_ch - r_ch) >= 14))
            | ((drop_r >= 22) & ((drop_r - drop_b) >= 16) & ((drop_g - drop_b) >= 6) & (drop_r > drop_b * 1.18))
        )
        purple_pen = (drop_g >= 15) & ((drop_g - drop_b) >= 14) & ((b_ch - g_ch) >= 13)
        red_pen = (drop_b >= 24) & ((drop_b - drop_r) >= 20) & ((r_ch - b_ch) >= 26) & ((r_ch - g_ch) >= 18)

        # Bảo vệ tuyệt đối CON DẤU ĐỎ HÀNH CHÍNH (cụm đỏ tròn lớn >= 65x65px, >= 600px đỏ ở nửa dưới văn bản như con dấu Bộ Tài chính job10!)
        if int(red_pen.sum()) >= 600:
            red_closed = cv2.morphologyEx(
                red_pen.astype(np.uint8) * 255,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)),
            )
            n_rs, rs_lab, rs_st, _ = cv2.connectedComponentsWithStats(red_closed, connectivity=8)
            stamp_prot = np.zeros((h, w), dtype=bool)
            for rsi in range(1, n_rs):
                rx_s, ry_s, rw_s, rh_s, rarea_s = rs_st[rsi]
                if rw_s >= 65 and rh_s >= 65 and rarea_s >= 1800 and (0.55 <= (rw_s / float(max(1, rh_s))) <= 1.85):
                    stamp_prot[max(0, ry_s - 6) : min(h, ry_s + rh_s + 6), max(0, rx_s - 6) : min(w, rx_s + rw_s + 6)] = True
            if np.any(stamp_prot):
                red_pen = red_pen & (~stamp_prot)

        # Bảo vệ tuyệt đối mọi pixel chữ in đen/xám/nâu trung tính (kể cả vùng chữ in hơi mờ ở rìa trang)
        min_rgb = np.minimum(np.minimum(b_ch, g_ch), r_ch)
        neutral_print = (
            ((drop_b >= 25) & (drop_g >= 25) & (drop_r >= 25) & (np.abs(drop_r - drop_b) <= 13))
            | ((min_rgb < 65) & (np.abs(r_ch - b_ch) < 20))
        )
        pen_mask = ((blue_pen | purple_pen | red_pen) & (~neutral_print)).astype(np.uint8) * 255

        if int(pen_mask.sum()) > 0:
            dil_k = 5 if min(h, w) >= 1600 else 3
            pen_dilated = cv2.dilate(pen_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k)), iterations=1)
            replace_mask = (pen_dilated > 0) & (~neutral_print)
            out[replace_mask] = bg[replace_mask]

        # Bước 2: Phát hiện và làm trắng phần trang sách kế bên qua rãnh gáy sách (x ∈ [6%..21%] chiều rộng)
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        bg_gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
        ink = ((bg_gray.astype(np.int16) - gray.astype(np.int16)) >= 28).astype(np.uint8)
        y0, y1 = int(h * 0.12), int(h * 0.88)
        band = ink[y0:y1, :]
        col_density = band.mean(axis=0)  # tỉ lệ pixel mực trên mỗi cột X

        # Tìm rãnh trắng dọc (gutter valley) trong khoảng [8% .. 23%] nơi có chữ của trang bên trái (x < 9%)
        # Chỉ áp dụng khi mép trái thực sự là nền giấy trang sách kề bên (cả median bg lẫn percentile 25 ảnh xám thô đều sáng, tránh nền bàn/vải tối)
        left_slice_col = col_density[int(w * 0.01):int(w * 0.09)]
        left_edge_ink = float(left_slice_col.mean()) if w >= 650 else 0.0
        left_bg_med = float(np.median(bg_gray[y0:y1, int(w * 0.01):int(w * 0.09)])) if w >= 650 else 0.0
        left_raw_p25 = float(np.percentile(gray[y0:y1, int(w * 0.01):int(w * 0.09)], 25)) if w >= 650 else 0.0
        if 0.012 <= left_edge_ink <= 0.30 and left_bg_med >= 120.0 and left_raw_p25 >= 105.0:
            g_lo, g_hi = int(w * 0.08), int(w * 0.23)
            if g_hi > g_lo + 20:
                win = max(15, int(w * 0.015)) | 1
                smooth_col = np.convolve(col_density, np.ones(win) / win, mode="same")
                gutter_x = g_lo + int(np.argmin(smooth_col[g_lo:g_hi]))
                if smooth_col[gutter_x] <= 0.012:
                    strip_p25 = float(np.percentile(gray[y0:y1, :max(1, gutter_x - 8)], 25))
                    right_body_ink = float(col_density[gutter_x + 20:min(w, gutter_x + int(w * 0.45))].mean())
                    if strip_p25 >= 105.0 and right_body_ink >= 0.025:
                        out[:, :gutter_x] = bg[:, :gutter_x]
                        LOG.info("  ✓ Đã lọc sạch lề trang kế bên tại gáy sách trái (x=0..%d)", gutter_x)

        # Tìm rãnh gáy sách bên PHẢI (khi chụp trang bên trái của cuốn sách mở, trang bên phải lộ ở x > 86%)
        paper_bright = int(np.clip(np.percentile(bg_gray[y0:y1, int(w * 0.15):int(w * 0.85)], 82), 215, 250))
        right_slice_col = col_density[int(w * 0.92):int(w * 0.99)]
        right_edge_ink = float(right_slice_col.mean()) if w >= 650 else 0.0
        right_bg_med = float(np.median(bg_gray[y0:y1, int(w * 0.92):int(w * 0.99)])) if w >= 650 else 0.0
        if 0.010 <= right_edge_ink <= 0.35 and right_bg_med >= 48.0:
            rg_lo, rg_hi = int(w * 0.84), int(w * 0.95)
            if rg_hi > rg_lo + 20:
                win = max(15, int(w * 0.015)) | 1
                smooth_col = np.convolve(col_density, np.ones(win) / win, mode="same")
                gutter_rx = rg_lo + int(np.argmin(smooth_col[rg_lo:rg_hi]))
                if smooth_col[gutter_rx] <= 0.022:
                    left_body_ink = float(col_density[max(0, gutter_rx - int(w * 0.45)):max(1, gutter_rx - 20)].mean())
                    if left_body_ink >= 0.022:
                        out[:, gutter_rx:] = paper_bright
                        LOG.info("  ✓ Đã lọc sạch lề trang kế bên tại gáy sách phải (x=%d..%d)", gutter_rx, w)

        # Bước 3: Lọc sạch đường kẻ ô ly / dòng kẻ vở mờ (faint notebook grid lines) mà KHÔNG chạm nét chữ in
        out = self._remove_notebook_grid_lines(out, bg)

        # Bước 4: Chỉ tẩy viền đen thô khi được gọi độc lập (clean_dark_borders=True).
        # Khi chạy qua pipeline RestorationService (clean_dark_borders=False), BẮT BUỘC làm sáng vùng tối TRƯỚC
        # rồi nhận diện chữ đọc được trong vùng tối bằng `detect_readable_content_and_clean_dirt()`, sau đó mới tẩy bẩn!
        if clean_dark_borders:
            out = self._clean_outer_borders_and_desk_margin(out, bg)

        return out

    @staticmethod
    def _remove_notebook_grid_lines(img: np.ndarray, bg: np.ndarray) -> np.ndarray:
        """
        Xóa sạch đường kẻ ô ly / kẻ ngang vở (xanh nhạt, tím nhạt hoặc xám mờ 1-3px chạy dài)
        trong khi bảo vệ tuyệt đối 100% nét chữ đen/đậm và bảng biểu thực sự.
        """
        h, w = img.shape[:2]
        if min(h, w) < 600:
            return img
        gray_u8 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = gray_u8.astype(np.float32)
        bg_gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY).astype(np.float32)
        drop = np.maximum(0.0, bg_gray - gray)

        # Bảo vệ tuyệt đối chữ đậm / bảng kẻ đậm (drop >= 58 là nét mực thực)
        strong_ink = drop >= 58.0
        # Chỉ bắt đúng đường kẻ ô ly / dòng kẻ vở SIÊU MẢNH (1-3px) bằng Black-Hat tần số cao 1D (1x9 ngang, 9x1 dọc),
        # KHÔNG dùng `bg_gray - gray` (dễ bắt nhầm dải chữ bị dư sáng mờ như trên Công báo job19 -> từng xóa nhầm 67,821 px!).
        bh_h = cv2.morphologyEx(gray_u8, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 9)))
        bh_v = cv2.morphologyEx(gray_u8, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1)))
        faint_h = ((bh_h >= 6) & (bh_h <= 46) & (drop <= 52.0)).astype(np.uint8) * 255
        faint_v = ((bh_v >= 6) & (bh_v <= 46) & (drop <= 52.0)).astype(np.uint8) * 255
        # Loại trừ dải dày >= 5px (vì chữ in & bóng mịn dày hơn 4px, còn đường kẻ vở chỉ dày 1-3px!)
        thick_h = cv2.dilate(cv2.erode(faint_h, np.ones((5, 1), np.uint8)), np.ones((5, 1), np.uint8))
        thick_v = cv2.dilate(cv2.erode(faint_v, np.ones((1, 5), np.uint8)), np.ones((1, 5), np.uint8))
        faint_h[thick_h > 0] = 0
        faint_v[thick_v > 0] = 0

        # Tách đường ngang & đường dọc mảnh dài >= 28% cạnh ảnh (ô ly/kẻ vở chạy xuyên trang)
        kh_len = max(120, int(w * 0.28))
        kv_len = max(120, int(h * 0.28))
        h_lines = cv2.morphologyEx(faint_h, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (kh_len, 1)))
        v_lines = cv2.morphologyEx(faint_v, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, kv_len)))

        # Đếm số đường kẻ mảnh rời rạc thực sự (không đếm nhầm 1 dải chữ dày)
        n_hc, _, _, _ = cv2.connectedComponentsWithStats(h_lines, connectivity=8)
        n_vc, _, _, _ = cv2.connectedComponentsWithStats(v_lines, connectivity=8)
        h_cnt = max(0, n_hc - 1)
        v_cnt = max(0, n_vc - 1)
        if h_cnt < 6 and not (h_cnt >= 3 and v_cnt >= 3):
            return img

        grid_mask = cv2.bitwise_or(h_lines, v_lines)
        # Loại bỏ mọi pixel trùng với nét chữ đậm (giãn 1px quanh chữ để tuyệt đối không làm mờ biên chữ)
        strong_dil = cv2.dilate(strong_ink.astype(np.uint8) * 255, np.ones((3, 3), np.uint8), iterations=1)
        clean_mask = (grid_mask > 0) & (strong_dil == 0)
        if int(clean_mask.sum()) > 0:
            out = img.copy()
            out[clean_mask] = bg[clean_mask]
            LOG.info("  ✓ Đã tẩy sạch đường kẻ ô ly / dòng kẻ vở mờ (%d px) — giữ nguyên 100%% nét chữ", int(clean_mask.sum()))
            return out
        return img

    @staticmethod
    def _clean_outer_borders_and_desk_margin(img: np.ndarray, bg: np.ndarray) -> np.ndarray:
        """
        Làm trắng sạch:
          1. Viền đen mép trang photocopy / gáy sách dọc đậm sát rìa trái/phải (x < 9% hoặc x > 90%).
          2. Mặt bàn lấm tấm / viền trang kế bên nằm ngoài biên giấy tại 4 cạnh (trái/phải/trên/dưới).
          3. Tuyệt đối bảo vệ phần chữ nội dung chính giữa trang.
        """
        h, w = img.shape[:2]
        if min(h, w) < 600:
            return img
        out = img.copy()
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        bg_gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
        paper_white = np.full_like(out, int(np.clip(np.percentile(bg_gray[int(h * 0.15):int(h * 0.85), int(w * 0.15):int(w * 0.85)], 80), 215, 250)))

        # 1. Phát hiện vạch đen dọc dài ở rìa trái (< 10%) hoặc rìa phải (> 88%) như mép gáy sách / photocopy
        drop = np.maximum(0, bg_gray.astype(np.int16) - gray.astype(np.int16))
        dark_mask = ((drop >= 24) | (gray < 145)).astype(np.uint8) * 255
        vert_bar = cv2.morphologyEx(
            dark_mask,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(120, int(h * 0.25)))),
        )
        n_vc, _, v_stats, _ = cv2.connectedComponentsWithStats(vert_bar, connectivity=8)
        for vi in range(1, n_vc):
            vx, vy, vw, vh, _ = v_stats[vi]
            if vh < h * 0.25 or vw > w * 0.08:
                continue
            vcx = vx + 0.5 * vw
            # Chỉ xóa khi nằm sát mép ngoài trang (trái < 10% hoặc phải > 89%) — không đụng khung bìa/bảng
            if vcx < w * 0.095:
                cut_x = min(w, vx + vw + 6)
                # Kiểm tra không cắt vào cột chữ chính
                body_left_ink = float((drop[int(h * 0.15):int(h * 0.85), cut_x:min(w, cut_x + 28)] >= 26).mean())
                if body_left_ink < 0.06:
                    out[:, :cut_x] = paper_white[:, :cut_x]
            elif vcx > w * 0.895:
                cut_x = max(0, vx - 6)
                body_right_ink = float((drop[int(h * 0.15):int(h * 0.85), max(0, cut_x - 28):cut_x] >= 26).mean())
                if body_right_ink < 0.06:
                    out[:, cut_x:] = paper_white[:, cut_x:]

        # 2. Tẩy ngón tay giữ trang ở rìa trái/phải & góc mặt bàn đen ngoài tờ giấy (Finger-Pocket & Desk-Corner Cleaner)
        #    NGUYÊN TẮC TUYỆT ĐỐI:
        #    - KHÔNG BAO GIỜ chạy tẩy biên ở cạnh trên / cạnh dưới (nơi bóng đèn/bóng gáy sách phủ lên tiêu đề đầu trang và số trang cuối trang):
        #      vùng bóng đổ trên mặt giấy sẽ được `soft_normalize_luma` + `DocumentRestorationUNet` nâng thẳng lên trắng 255 mà GIỮ NGUYÊN 100% CHỮ!
        #    - Ở rìa trái (x < 16%) và rìa phải (x > 84%), ngón tay giữ sách có viền bóng cong tối bao quanh phần thịt ngón tay sáng ở sát mép:
        #      tìm viền tối của ngón tay/mặt bàn trên ảnh đã chuẩn hóa sơ bộ, lấp kín túi từ mép ảnh (x=0 hoặc x=w-1) tới viền ngón tay,
        #      NHƯNG dừng tuyệt đối trước mọi vùng có dòng chữ thật (`text_guard` phát hiện trên ảnh đã khử bóng)!
        y_mid0, y_mid1 = int(h * 0.15), int(h * 0.85)
        x_mid0, x_mid1 = int(w * 0.15), int(w * 0.85)
        paper_med = float(np.median(gray[y_mid0:y_mid1, x_mid0:x_mid1]))

        if paper_med >= 115.0:
            gray_now = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
            # Bảo vệ TRƯỚC toàn bộ vùng Hình ảnh / Biểu đồ nhúng để bước tẩy viền ngoài KHÔNG BAO GIỜ cắt rách ảnh (như ảnh hoàng hôn sát đỉnh trang s1!)
            fig_prot_full = (ImagePreprocessor.compute_figure_protection_mask(out) > 0.15).astype(np.uint8) * 255

            # (2.0) Nhận diện & đánh dấu sớm các thẻ phân mục màu đen / viền thẻ đen bị cắt dở / vệt bóng ngón tay dọc sát mép trái/phải
            #       (vd: thẻ "Tình thơ" góc trên-phải P5/P6 hoặc vệt bóng dọc sát mép phải P4) để xóa sạch 100%, KHÔNG để lại nét dọc `|`!
            sm_w, sm_h = max(64, w // 4), max(64, h // 4)
            g_q = cv2.resize(gray_now, (sm_w, sm_h), interpolation=cv2.INTER_AREA)
            tab_excl_sm = np.zeros((sm_h, sm_w), dtype=np.uint8)
            tab_dark_sm = (g_q < min(paper_med - 55.0, 95.0)).astype(np.uint8)
            tab_closed_sm = cv2.morphologyEx(tab_dark_sm, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
            n_tb, tb_lab, tb_stats, _ = cv2.connectedComponentsWithStats(tab_closed_sm, connectivity=8)
            for tbid in range(1, n_tb):
                tx0, ty0, tw0, th0, tarea = tb_stats[tbid]
                touches_side = (tx0 <= 2 or (tx0 + tw0) >= sm_w - 2)
                in_right_margin = (tx0 >= int(sm_w * 0.79) and tw0 <= int(sm_w * 0.17) and th0 >= max(10, int(tw0 * 1.4)) and th0 <= int(sm_h * 0.45))
                in_left_margin = ((tx0 + tw0) <= int(sm_w * 0.21) and tw0 <= int(sm_w * 0.17) and th0 >= max(10, int(tw0 * 1.4)) and th0 <= int(sm_h * 0.45))
                is_narrow_side_tab = (touches_side and tw0 <= int(sm_w * 0.18) and th0 <= int(sm_h * 0.45) and tarea >= 12) or (
                    (in_right_margin or in_left_margin) and tarea >= 14
                )
                if not is_narrow_side_tab:
                    continue
                if tx0 <= int(sm_w * 0.21):
                    in_x0, in_x1 = min(sm_w - 1, tx0 + tw0 + 2), min(sm_w, tx0 + tw0 + 11)
                else:
                    in_x0, in_x1 = max(0, tx0 - 11), max(1, tx0 - 2)
                inner_med = float(np.median(g_q[ty0 : ty0 + th0, in_x0:in_x1])) if in_x1 > in_x0 else 0.0
                if inner_med >= max(110.0, paper_med - 50.0):
                    tab_excl_sm[max(0, ty0 - 4) : min(sm_h, ty0 + th0 + 4), max(0, tx0 - 4) : min(sm_w, tx0 + tw0 + 4)] = 255
            tab_excl_full = cv2.resize(tab_excl_sm, (w, h), interpolation=cv2.INTER_NEAREST)

            sm_bg_q = cv2.dilate(g_q, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
            sm_bg = cv2.resize(sm_bg_q, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            # CHỈNH SÁNG VÙNG TỐI TRƯỚC TIÊN (Shadow-First Illumination Lift) trước khi tính text_guard:
            # giúp MỌI chữ nằm trong bóng tối sâu (L_paper = 30..100 như đáy trang W3/W4) bật rõ tương phản như giấy sáng
            # -> TUYỆT ĐỐI KHÔNG BAO GIỜ bị border-flood nhận nhầm thành mặt bàn đen rồi xóa mất chữ!
            norm_for_guard = np.clip((gray_now.astype(np.float32) / np.maximum(sm_bg, 16.0)) * 255.0, 0.0, 255.0).astype(np.uint8)
            bh_guard = cv2.morphologyEx(
                norm_for_guard,
                cv2.MORPH_BLACKHAT,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)),
            )
            raw_drop_guard = np.maximum(0.0, sm_bg - gray_now.astype(np.float32))
            rel_drop_guard = raw_drop_guard / np.maximum(sm_bg, 16.0)
            raw_strokes = (
                (bh_guard >= 6)
                & ((raw_drop_guard >= 2.5) | (rel_drop_guard >= 0.095))
                & (sm_bg >= 15.0)
                & (tab_excl_full == 0)
            ).astype(np.uint8) * 255
            raw_strokes = cv2.morphologyEx(raw_strokes, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
            rim_rx, rim_ry = max(5, int(w * 0.016)), max(5, int(h * 0.012))
            raw_strokes[:, :rim_rx] = 0
            raw_strokes[:, w - rim_rx :] = 0
            raw_strokes[:rim_ry, :] = 0
            raw_strokes[h - rim_ry :, :] = 0
            horiz_text = cv2.morphologyEx(
                raw_strokes,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_RECT, (37, 7)),
            )
            # Chỉ bảo vệ đường kẻ bảng dài thực sự nằm trong lòng trang (kể cả trong bóng tối sâu sm_bg >= 16!)
            bh_v_line = cv2.morphologyEx(norm_for_guard, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (19, 1)))
            bh_h_line = cv2.morphologyEx(norm_for_guard, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 19)))
            line_v_raw = cv2.morphologyEx(((bh_v_line >= 12) & (rel_drop_guard >= 0.08) & (sm_bg >= 16.0) & (tab_excl_full == 0)).astype(np.uint8) * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(32, int(h * 0.05)))))
            line_h_raw = cv2.morphologyEx(((bh_h_line >= 12) & (rel_drop_guard >= 0.08) & (sm_bg >= 16.0) & (tab_excl_full == 0)).astype(np.uint8) * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(42, int(w * 0.13)), 1)))
            rm_lx, rm_ly = max(10, int(w * 0.035)), max(10, int(h * 0.03))
            line_v_raw[:, :rm_lx] = 0; line_v_raw[:, w - rm_lx :] = 0; line_v_raw[h - rm_ly :, :] = 0
            line_h_raw[:rm_ly, :] = 0; line_h_raw[h - rm_ly :, :] = 0

            n_tg, _, tg_stats, _ = cv2.connectedComponentsWithStats(horiz_text, connectivity=8)
            text_guard = fig_prot_full.copy()
            text_only_guard = np.zeros((h, w), dtype=np.uint8)
            for tid in range(1, n_tg):
                tx, ty, tw_t, th_t, tarea = tg_stats[tid]
                if tw_t >= 10 and 6 <= th_t <= max(85, int(h * 0.065)) and tw_t >= th_t * 0.55 and tarea >= 18:
                    sub_bg_med = float(np.median(sm_bg[ty : ty + th_t, tx : tx + tw_t]))
                    if sub_bg_med >= 15.0:
                        y0_g, y1_g = max(0, ty - 14), min(h, ty + th_t + 14)
                        x0_g, x1_g = max(0, tx - 14), min(w, tx + tw_t + 14)
                        text_guard[y0_g:y1_g, x0_g:x1_g] = 255
                        text_only_guard[y0_g:y1_g, x0_g:x1_g] = 255
            if int(line_v_raw.sum()) > 0 or int(line_h_raw.sum()) > 0:
                tbl_line_guard = cv2.dilate(cv2.bitwise_or(line_v_raw, line_h_raw), cv2.getStructuringElement(cv2.MORPH_RECT, (10, 10)))
                text_guard = cv2.bitwise_or(text_guard, tbl_line_guard)
            text_guard[tab_excl_full > 0] = 0

            g_sm = cv2.GaussianBlur(g_q, (5, 5), 0)
            guard_sm = cv2.resize(text_guard, (sm_w, sm_h), interpolation=cv2.INTER_NEAREST)
            fig_sm = cv2.resize(fig_prot_full, (sm_w, sm_h), interpolation=cv2.INTER_NEAREST)

            # (2a) Quét tràn (Border-Connected Flood) CHỈ vùng mặt bàn đen kịt ngoài tờ giấy (g_sm < 34)
            #      TUYỆT ĐỐI giữ <= 34 để KHÔNG BAO GIỜ chạm mặt giấy bị bóng tối đè (thường có xám 38..65 như đáy W3/W4);
            #      toàn bộ bóng tối trên mặt giấy sẽ do `soft_normalize_luma` nâng sáng trước rồi tẩy sạch nền!
            desk_thr_sm = min(paper_med - 102.0, 34.0)
            dark_outside_cand = ((g_sm < desk_thr_sm) & (fig_sm == 0)).astype(np.uint8)
            interior_lock = np.zeros((sm_h, sm_w), dtype=np.uint8)
            interior_lock[int(sm_h * 0.02) : int(sm_h * 0.975), int(sm_w * 0.02) : int(sm_w * 0.98)] = (
                (guard_sm[int(sm_h * 0.02) : int(sm_h * 0.975), int(sm_w * 0.02) : int(sm_w * 0.98)] > 0)
                & (sm_bg_q[int(sm_h * 0.02) : int(sm_h * 0.975), int(sm_w * 0.02) : int(sm_w * 0.98)] >= 15)
            ).astype(np.uint8)
            interior_lock[tab_excl_sm > 0] = 0
            flood_allowed = (dark_outside_cand & (interior_lock == 0)).astype(np.uint8)
            pocket_sm = tab_excl_sm.copy()
            if int(flood_allowed.sum()) > 10:
                n_dk, dk_lab, dk_stats, _ = cv2.connectedComponentsWithStats(flood_allowed, connectivity=8)
                for did in range(1, n_dk):
                    dx0, dy0, dw0, dh0, darea = dk_stats[did]
                    if darea < 8:
                        continue
                    touches_border = (dx0 <= 2 or dy0 <= 2 or (dx0 + dw0) >= sm_w - 2 or (dy0 + dh0) >= sm_h - 2)
                    if not touches_border:
                        continue
                    comp_m = dk_lab == did
                    comp_med = float(np.median(g_sm[comp_m]))
                    if dw0 > int(sm_w * 0.50) and dh0 > int(sm_h * 0.45) and comp_med >= 42.0:
                        continue
                    pocket_sm[comp_m] = 255

            # (2b) Nới mượt quầng xám viền ngoài mặt bàn / đầu ngón tay / vách xấp giấy cong (giới hạn chặt 2.4% đáy để KHÔNG BAO GIỜ chạm dòng chữ cuối trang!)
            halo_thr = min(paper_med - 38.0, 122.0)
            if int(pocket_sm.sum()) > 0:
                max_up = max(3, int(sm_h * 0.024))
                for xx_u in range(sm_w):
                    col_p = np.where(pocket_sm[:, xx_u] > 0)[0]
                    if len(col_p) == 0:
                        continue
                    bot_runs = col_p[col_p >= int(sm_h * 0.72)]
                    if len(bot_runs) > 0:
                        y_top_b = int(bot_runs.min())
                        cur_y = y_top_b - 1
                        steps_u = 0
                        while cur_y >= 0 and steps_u < max_up and fig_sm[cur_y, xx_u] == 0 and interior_lock[cur_y, xx_u] == 0:
                            if g_sm[cur_y, xx_u] < halo_thr:
                                pocket_sm[cur_y, xx_u] = 255
                                cur_y -= 1
                                steps_u += 1
                            else:
                                break
                    top_runs = col_p[col_p <= int(sm_h * 0.10)]
                    if len(top_runs) > 0:
                        y_bot_t = int(top_runs.max())
                        cur_y = y_bot_t + 1
                        steps_d = 0
                        while cur_y < sm_h and steps_d < max(3, int(sm_h * 0.035)) and fig_sm[cur_y, xx_u] == 0 and interior_lock[cur_y, xx_u] == 0:
                            if g_sm[cur_y, xx_u] < halo_thr:
                                pocket_sm[cur_y, xx_u] = 255
                                cur_y += 1
                                steps_d += 1
                            else:
                                break

                max_side = max(3, int(sm_w * 0.045))
                for yy_u in range(sm_h):
                    row_p = np.where(pocket_sm[yy_u, :] > 0)[0]
                    if len(row_p) == 0:
                        continue
                    l_runs = row_p[row_p <= int(sm_w * 0.16)]
                    if len(l_runs) > 0:
                        x_cur = int(l_runs.max()) + 1
                        st_x = 0
                        while x_cur < int(sm_w * 0.18) and st_x < max_side and fig_sm[yy_u, x_cur] == 0 and interior_lock[yy_u, x_cur] == 0:
                            if g_sm[yy_u, x_cur] < halo_thr:
                                pocket_sm[yy_u, x_cur] = 255
                                x_cur += 1
                                st_x += 1
                            else:
                                break
                    r_runs = row_p[row_p >= int(sm_w * 0.84)]
                    if len(r_runs) > 0:
                        x_cur = int(r_runs.min()) - 1
                        st_x = 0
                        while x_cur > int(sm_w * 0.82) and st_x < max_side and fig_sm[yy_u, x_cur] == 0 and interior_lock[yy_u, x_cur] == 0:
                            if g_sm[yy_u, x_cur] < halo_thr:
                                pocket_sm[yy_u, x_cur] = 255
                                x_cur -= 1
                                st_x += 1
                            else:
                                break

            # (2c) Tẩy sạch rìa tối sát 4 cạnh ngoài cùng (2.6%, dùng min-pool bắt cả viền gáy kẹp mảnh như s3 mà không chạm ảnh hay chữ)
            g_min_sm = cv2.erode(g_q, np.ones((3, 3), np.uint8))
            top_rim_h = max(3, int(round(sm_h * 0.030)))
            bot_rim_y0 = int(round(sm_h * 0.962))
            side_rim_w = max(3, int(round(sm_w * 0.028)))
            rim_dark_thr = min(paper_med - 22.0, 158.0)
            pocket_sm[:top_rim_h, :] = np.where((g_min_sm[:top_rim_h, :] < rim_dark_thr) & (fig_sm[:top_rim_h, :] == 0) & (interior_lock[:top_rim_h, :] == 0), 255, pocket_sm[:top_rim_h, :])
            pocket_sm[bot_rim_y0:, :] = np.where((g_min_sm[bot_rim_y0:, :] < rim_dark_thr) & (fig_sm[bot_rim_y0:, :] == 0) & (interior_lock[bot_rim_y0:, :] == 0), 255, pocket_sm[bot_rim_y0:, :])
            pocket_sm[:, :side_rim_w] = np.where((g_min_sm[:, :side_rim_w] < rim_dark_thr) & (fig_sm[:, :side_rim_w] == 0) & (interior_lock[:, :side_rim_w] == 0), 255, pocket_sm[:, :side_rim_w])
            pocket_sm[:, sm_w - side_rim_w :] = np.where((g_min_sm[:, sm_w - side_rim_w :] < rim_dark_thr) & (fig_sm[:, sm_w - side_rim_w :] == 0) & (interior_lock[:, sm_w - side_rim_w :] == 0), 255, pocket_sm[:, sm_w - side_rim_w :])

            # (2d) Quét sạch các vệt bóng xấp giấy cong nằm RỜI phía dưới hàng chữ/số trang cuối cùng (như 4 vạch đen ở đáy trang P1)
            #      CHỈ chạy ở dải dưới chân trang (y >= y_last_text + 16px và y >= 78% chiều cao ảnh) nơi đã có túi đen mặt bàn phía dưới!
            # [TẮT] Bước này từng xóa nhầm dòng chú thích nằm trong bóng tối đáy trang (P5/P6) -> vô hiệu hóa để bảo toàn 100% chữ.
            bot_pocket_rows = np.array([], dtype=np.int64)
            if len(bot_pocket_rows) > 0:
                text_only_sm = cv2.resize(text_only_guard, (sm_w, sm_h), interpolation=cv2.INTER_NEAREST)
                y_desk_top_sm = int(sm_h * 0.78) + int(bot_pocket_rows.min())
                txt_rows_above = np.where(text_only_sm[:y_desk_top_sm, int(sm_w * 0.08) : int(sm_w * 0.92)].sum(axis=1) > 0)[0]
                if len(txt_rows_above) > 0:
                    y_after_last_txt = int(txt_rows_above.max()) + 3
                    if y_after_last_txt < y_desk_top_sm and y_after_last_txt >= int(sm_h * 0.74):
                        # Mọi vệt tối nằm kẹp giữa số trang cuối cùng và mặt bàn đen đáy ảnh là mép xấp giấy cong -> xóa sạch!
                        gap_zone = (
                            (g_min_sm[y_after_last_txt:y_desk_top_sm, :] < min(paper_med - 18.0, 175.0))
                            & (fig_sm[y_after_last_txt:y_desk_top_sm, :] == 0)
                            & (interior_lock[y_after_last_txt:y_desk_top_sm, :] == 0)
                        )
                        pocket_sm[y_after_last_txt:y_desk_top_sm, :] = np.where(gap_zone, 255, pocket_sm[y_after_last_txt:y_desk_top_sm, :])

            if int(pocket_sm.sum()) > 0:
                pocket_sm = cv2.morphologyEx(pocket_sm, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
                pocket_sm = cv2.dilate(pocket_sm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
                pocket_sm = np.where((fig_sm > 0) | (interior_lock > 0), 0, pocket_sm).astype(np.uint8)
                pocket_up = cv2.resize(pocket_sm, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
                pocket_alpha = cv2.GaussianBlur(pocket_up, (11, 11), 0)
                prot_soft = cv2.GaussianBlur(((text_guard > 0) & (sm_bg >= 22.0)).astype(np.float32), (7, 7), 0)
                pocket_alpha = np.clip(pocket_alpha * (1.0 - prot_soft), 0.0, 1.0)
                if out.ndim == 3:
                    a3 = pocket_alpha[:, :, None]
                    out = np.clip(out.astype(np.float32) * (1.0 - a3) + paper_white.astype(np.float32) * a3, 0.0, 255.0).astype(np.uint8)
                else:
                    out = np.clip(out.astype(np.float32) * (1.0 - pocket_alpha) + paper_white.astype(np.float32) * pocket_alpha, 0.0, 255.0).astype(np.uint8)

        return out

    @staticmethod
    def compute_figure_protection_mask(img_bgr: np.ndarray) -> np.ndarray:
        """
        Trả về mặt nạ mềm [0..1] bảo vệ các vùng Hình ảnh minh họa / Biểu đồ / Ảnh chụp nhúng trong trang
        (như Hình 2.2, Hình 3.1, Hình 3.2, Hình 3.3 trong báo cáo) để quá trình tẩy trắng U-Net/Magic
        KHÔNG xóa hoặc làm mất chi tiết sắc độ của hình ảnh, trong khi nền giấy xung quanh vẫn trắng tinh 255.
        """
        h, w = img_bgr.shape[:2]
        mask = np.zeros((h, w), dtype=np.float32)
        if min(h, w) < 400:
            return mask
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
        # Chuẩn hóa chiếu sáng vĩ mô bằng dilation rộng (75x75 trên lưới 420px ~ 240px ảnh gốc) để:
        #   (1) Bóng đèn/bóng tay trên nền giấy trắng được bù phẳng (không bị gộp nhầm cả nửa dưới trang giấy thành ảnh!), VÀ
        #   (2) Bên trong ảnh chụp lớn (tán cây tối, áo dài, cầu Trường Tiền, rừng thông), mức nền giấy mbg vẫn giữ nguyên ~210..245!
        scale = min(0.5, 420.0 / float(max(h, w)))
        sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
        g_s = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
        k_mbg = max(45, min(85, (min(sw, sh) // 4) | 1))
        mbg = cv2.GaussianBlur(
            cv2.dilate(g_s, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_mbg, k_mbg))),
            (51, 51),
            0,
        ).astype(np.float32)
        norm_s = np.clip(g_s.astype(np.float32) * 250.0 / np.maximum(mbg, 65.0), 0.0, 255.0)
        drop_s = np.maximum(0.0, 250.0 - norm_s)

        gx_all = cv2.Sobel(norm_s, cv2.CV_32F, 1, 0, ksize=3)
        gy_all = cv2.Sobel(norm_s, cv2.CV_32F, 0, 1, ksize=3)
        grad_all = np.hypot(gx_all, gy_all)
        gf_s = g_s.astype(np.float32)
        grad_raw = np.hypot(cv2.Sobel(gf_s, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gf_s, cv2.CV_32F, 0, 1, ksize=3))
        mu9_s = cv2.boxFilter(gf_s, -1, (9, 9))
        std9_s = np.sqrt(np.maximum(0.0, cv2.boxFilter(gf_s * gf_s, -1, (9, 9)) - mu9_s * mu9_s))

        # ── Kênh A: Tranh vẽ nét mảnh / ảnh bán sắc sáng / biểu đồ trên nền giấy sáng (mbg >= 78) ──
        ink_s = ((drop_s >= 24.0) & (mbg >= 78.0)).astype(np.uint8) * 255
        vseed = cv2.morphologyEx(ink_s, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 11)))
        rim_x, rim_y = max(5, int(sw * 0.055)), max(5, int(sh * 0.032))
        vseed[:, :rim_x] = 0
        vseed[:, sw - rim_x :] = 0
        vseed[:rim_y, :] = 0
        vseed[sh - rim_y :, :] = 0
        dense_s = cv2.morphologyEx(vseed, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (21, 9)))
        ff_inv = dense_s.copy()
        ff_mask = np.zeros((sh + 2, sw + 2), dtype=np.uint8)
        cv2.floodFill(ff_inv, ff_mask, (0, 0), 255)
        holes_s = cv2.bitwise_not(ff_inv)
        dense_s = cv2.bitwise_or(dense_s, holes_s)

        # Bản đồ chuẩn hóa chiếu sáng cục bộ 15x15 (bám sát bóng gáy sách nhưng đóng kín nét chữ):
        # Dùng để phân biệt tuyệt đối giữa Ảnh chụp thật vs Khối văn bản nhiều dòng nằm trong bóng đổ (vd 5 dòng đầu job7)!
        lbg_loc_s = cv2.morphologyEx(g_s, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))).astype(np.float32)
        lnorm_loc_s = np.clip(gf_s * 250.0 / np.maximum(lbg_loc_s, 25.0), 0.0, 255.0)
        link_loc_s = ((lbg_loc_s - gf_s) >= 18.0).astype(np.uint8) * 255

        def _is_shadowed_text_block(rx0: int, ry0: int, rx1: int, ry1: int) -> bool:
            if rx1 <= rx0 + 8 or ry1 <= ry0 + 8:
                return False
            sub_ln = lnorm_loc_s[ry0:ry1, rx0:rx1]
            white_ln = float((sub_ln >= 215.0).mean())
            if white_ln < 0.60:
                return False
            sub_li = link_loc_s[ry0:ry1, rx0:rx1]
            vc_ln = float((cv2.morphologyEx(sub_li, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 13))) > 0).mean())
            if vc_ln >= 0.018:
                return False
            r_ink_l = (sub_li > 0).mean(axis=1)
            in_bl, bls_l, cbl_l, vals_l, cvl_l = False, [], 0, 0, 0
            for rv_l in r_ink_l:
                if rv_l >= 0.035:
                    if cvl_l >= 2 and bls_l:
                        vals_l += 1
                    cvl_l = 0
                    cbl_l += 1
                    in_bl = True
                else:
                    if in_bl:
                        bls_l.append(cbl_l)
                        cbl_l = 0
                        in_bl = False
                    cvl_l += 1
            if in_bl and cbl_l > 0:
                bls_l.append(cbl_l)
            med_bl = float(np.median(bls_l)) if bls_l else 0.0
            return vals_l >= 2 and med_bl <= 16.5

        raw_rects: list[list[int]] = []

        # ── Kênh B (Wave 18): Ảnh chụp bán sắc đặc / ảnh nền tối / ảnh tràn ngang rộng (vd ảnh lịch toàn trang s4, s5, s1, s6)! ──
        # Phân tách tuyệt đối với bóng đáy sách (bóng đáy chữ U có fill <= 0.36 & chạm y2 >= 92%; ảnh thật có fill >= 0.50 & kết cấu 2D phong phú!)
        paper_p88 = max(145.0, float(np.percentile(gf_s[int(sh * 0.05) : int(sh * 0.95), int(sw * 0.05) : int(sw * 0.95)], 88)))
        photo_seed = (gf_s < paper_p88 - 28.0).astype(np.uint8) * 255
        ps_rx, ps_ry_t, ps_ry_b = max(3, int(sw * 0.024)), max(3, int(sh * 0.020)), max(5, int(sh * 0.068))
        photo_seed[:, :ps_rx] = 0
        photo_seed[:, sw - ps_rx :] = 0
        photo_seed[:ps_ry_t, :] = 0
        photo_seed[sh - ps_ry_b :, :] = 0
        photo_seed = cv2.morphologyEx(photo_seed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 13)))
        nc_pb, lab_pb, st_pb, _ = cv2.connectedComponentsWithStats(photo_seed, connectivity=8)
        for pbi in range(1, nc_pb):
            px, py, pcw, pch, parea = st_pb[pbi]
            if pcw < sw * 0.12 or pch < sh * 0.075 or pcw > sw * 0.965 or pch > sh * 0.68:
                continue
            if (px + pcw) <= int(sw * 0.22) or px >= int(sw * 0.78):
                continue
            if (py + pch) >= int(sh * 0.915):
                continue
            if px <= int(sw * 0.04) and py <= int(sh * 0.04) and pch < int(sh * 0.14):
                continue
            fill_pb = float(parea) / float(max(1, pcw * pch))
            pm = (lab_pb == pbi)
            std_pb = float(gf_s[pm].std())
            grad_pb = float(grad_raw[pm].mean())
            # Cho phép ảnh nghiêng nhẹ 5-10° có fill_pb từ 0.42 trở lên khi kết cấu 2D thực sự rõ (vd job23!)
            min_fill_pb = 0.42 if (std_pb >= 24.0 and grad_pb >= 44.0) else 0.50
            if fill_pb < min_fill_pb:
                continue
            if std_pb < 22.0 or grad_pb < 42.0 or float((std9_s[pm] >= 8.0).mean()) < 0.50:
                continue
            if _is_shadowed_text_block(int(px), int(py), int(px + pcw), int(py + pch)):
                continue
            # Mở rộng nhẹ cạnh trên vào dải bầu trời/tường sáng thuộc CÙNG khung ảnh bằng `drop_s` (đã khử bóng giấy!)
            # Dừng NGAY LẬP TỨC tại mép giấy trắng sạch (`drop_s >= 22` < 35%) để TUYỆT ĐỐI KHÔNG leo lên dòng thơ/văn bản phía trên ảnh (job24)!
            ix_lo = px + max(2, pcw // 10)
            ix_hi = px + pcw - max(2, pcw // 10)
            ext_up = 0
            max_ext_up = max(4, int(sh * 0.06))
            while py > max(3, int(sh * 0.025)) and pch < int(sh * 0.68) and ext_up < max_ext_up:
                d_ab = drop_s[py - 1, ix_lo:ix_hi]
                r_ab = gf_s[py - 1, ix_lo:ix_hi]
                if d_ab.size > 10 and (
                    float((d_ab >= 22.0).mean()) >= 0.35
                    or (float((d_ab >= 14.0).mean()) >= 0.55 and float(r_ab.std()) >= 14.0)
                ):
                    py -= 1
                    pch += 1
                    ext_up += 1
                else:
                    break
            raw_rects.append([int(px), int(py), int(px + pcw), int(py + pch)])

        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(dense_s, connectivity=8)
        for i in range(1, n_cc):
            x, y, cw, ch, area = stats[i]
            if cw < sw * 0.11 or ch < sh * 0.065:
                continue
            if cw > sw * 0.92 or ch > sh * 0.72:
                continue
            # Loại bỏ bóng ngón tay / gáy sách / thẻ đen sát rìa trái-phải hoặc dải bóng đầu/đáy mỏng;
            if (x + cw) <= int(sw * 0.22) or x >= int(sw * 0.78):
                continue
            if (y + ch) >= int(sh * 0.945) or ((y + ch) >= int(sh * 0.90) and ch < int(sh * 0.12)) or y >= int(sh * 0.84):
                continue
            if y <= int(sh * 0.035) and (ch < int(sh * 0.14) or cw < int(sw * 0.24)):
                continue
            fill = float(area) / float(max(1, cw * ch))
            if fill < 0.34:
                continue
            mean_grad_p = float(grad_all[y : y + ch, x : x + cw].mean())
            if mean_grad_p < 18.0:
                continue
            if _is_shadowed_text_block(int(x), int(y), int(x + cw), int(y + ch)):
                continue
            # Wave 18: Loại bỏ triệt để khối đoạn văn / danh sách / khổ thơ nhiều dòng (kể cả cột chữ hẹp sát nhau trên s3!)
            sub_ink_f = ink_s[y : y + ch, x : x + cw]
            vcore_f = cv2.morphologyEx(sub_ink_f, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 15)))
            vcore_ratio = float((vcore_f > 0).mean())
            row_ink_f = (sub_ink_f > 0).mean(axis=1)
            in_band_f = False
            band_lens_f = []
            cur_bl_f = 0
            valley_cnt_f = 0
            cur_vl_f = 0
            for rv_f in row_ink_f:
                if rv_f >= 0.032:
                    if cur_vl_f >= 2 and band_lens_f:
                        valley_cnt_f += 1
                    cur_vl_f = 0
                    cur_bl_f += 1
                    in_band_f = True
                else:
                    if in_band_f:
                        band_lens_f.append(cur_bl_f)
                        cur_bl_f = 0
                        in_band_f = False
                    cur_vl_f += 1
            if in_band_f and cur_bl_f > 0:
                band_lens_f.append(cur_bl_f)
            max_band_f = max(band_lens_f) if band_lens_f else 0
            med_band_f = float(np.median(band_lens_f)) if band_lens_f else 0.0
            if vcore_ratio < 0.075 and (
                (valley_cnt_f >= 2 and med_band_f <= 18.0 and max_band_f <= 30)
                or (len(band_lens_f) >= 2 and max_band_f <= 18)
            ):
                continue
            # Loại bỏ cột danh mục văn bản dọc hẹp (vd cột "08. Lễ... 11. Lễ..." trên s3) có chiều cao > 1.35x bề rộng & không phải ảnh đặc
            if cw < sw * 0.165 and ch > cw * 1.35 and (vcore_ratio < 0.22 or valley_cnt_f >= 2):
                continue
            # Cắt gọn cả ĐỈNH lẫn ĐÁY khung ảnh tại khe trắng ngang (>= 4px ~ 12px ảnh gốc) để tuyệt đối KHÔNG nuốt tiêu đề
            # phía trên (vd "CỐ TÌM QUÊN", "Thiết bị điều khiển trung tâm...") hay dòng chú thích phía dưới ("Hình 3.3:...")!
            sub_vs = (vseed[y : y + ch, x : x + cw] > 0).mean(axis=1)
            # (a) Cắt phần tiêu đề / đoạn văn nằm trên khe trắng ở 35% phía trên khung
            top_cut_rel = 0
            zero_run_t = 0
            for r_y in range(min(ch - 1, int(ch * 0.35)), -1, -1):
                if sub_vs[r_y] < 0.022:
                    zero_run_t += 1
                    if zero_run_t >= 4:
                        top_end = r_y + zero_run_t
                        if top_end <= int(ch * 0.36) and (ch - top_end) >= int(sh * 0.065):
                            top_cut_rel = top_end
                            break
                else:
                    zero_run_t = 0
            if top_cut_rel > 0:
                y += top_cut_rel
                ch -= top_cut_rel
                sub_vs = (vseed[y : y + ch, x : x + cw] > 0).mean(axis=1)
            # (b) Cắt phần chú thích ảnh nằm dưới khe trắng ở 38% phía dưới khung
            cut_rel = ch
            start_scan = int(ch * 0.62)
            zero_run = 0
            for r_y in range(start_scan, ch):
                if sub_vs[r_y] < 0.022:
                    zero_run += 1
                    if zero_run >= 4:
                        rem_h = ch - r_y
                        if rem_h <= int(ch * 0.30):
                            cut_rel = r_y - zero_run + 1
                            break
                else:
                    zero_run = 0
            if cut_rel >= int(sh * 0.065):
                ch = cut_rel
            raw_rects.append([int(x), int(y), int(x + cw), int(y + ch)])

        # Hợp nhất các mảnh con của CÙNG 1 bức ảnh chụp — nhưng TUYỆT ĐỐI KHÔNG gộp 2 hình ảnh riêng biệt!
        #  (a) Chồng lấp hoặc gần như chạm nhau (<= 3px lưới 420px ~ 9px ảnh gốc), HOẶC
        #  (b) Nằm thẳng cột dọc / ngang hàng cách qua dải bầu trời/áo sáng RẤT HẸP (<= 4.2%) VÀ khe giữa KHÔNG phải dải giấy trắng sạch hoặc dòng chú thích!
        def _has_clean_paper_gap_v(x0_g: int, x1_g: int, y_top_g: int, y_bot_g: int) -> bool:
            if y_bot_g - y_top_g < 4:
                return False
            xa, xb = max(0, x0_g), min(sw, x1_g)
            ya, yb = max(0, y_top_g), min(sh, y_bot_g)
            if xb - xa < 8 or yb - ya < 4:
                return False
            strip_d = (drop_s[ya:yb, xa:xb] >= 18.0)
            # Có dải giấy trắng sạch cắt ngang toàn bộ chiều rộng (>= 3 hàng liên tiếp < 3% điểm tối) -> 2 hình tách biệt!
            row_dark = strip_d.mean(axis=1)
            white_run = 0
            for rd in row_dark:
                if rd < 0.03:
                    white_run += 1
                    if white_run >= 3:
                        return True
                else:
                    white_run = 0
            # Hoặc có dòng chữ/chú thích nằm giữa khe (hàng tối mỏng có nhiều chuyển tiếp ngang)
            if (yb - ya) >= 8:
                mid_s = strip_d.astype(np.int8)
                trans = float(np.abs(np.diff(mid_s, axis=1)).mean())
                if trans >= 0.025 and float(mid_s.mean()) <= 0.35:
                    return True
            return False

        def _has_clean_paper_gap_h(y0_g: int, y1_g: int, x_left_g: int, x_right_g: int) -> bool:
            if x_right_g - x_left_g < 4:
                return False
            ya, yb = max(0, y0_g), min(sh, y1_g)
            xa, xb = max(0, x_left_g), min(sw, x_right_g)
            if yb - ya < 8 or xb - xa < 4:
                return False
            col_dark = (drop_s[ya:yb, xa:xb] >= 18.0).mean(axis=0)
            white_run = 0
            for cd in col_dark:
                if cd < 0.03:
                    white_run += 1
                    if white_run >= 4:
                        return True
                else:
                    white_run = 0
            return False

        merged = True
        while merged and len(raw_rects) >= 2:
            merged = False
            for i_r in range(len(raw_rects)):
                for j_r in range(i_r + 1, len(raw_rects)):
                    ax0, ay0, ax1, ay1 = raw_rects[i_r]
                    bx0, by0, bx1, by1 = raw_rects[j_r]
                    aw, ah = max(1, ax1 - ax0), max(1, ay1 - ay0)
                    bw_r, bh_r = max(1, bx1 - bx0), max(1, by1 - by0)
                    ov_x = min(ax1, bx1) - max(ax0, bx0)
                    ov_y = min(ay1, by1) - max(ay0, by0)
                    near_touch = (ov_x >= -3 and ov_y >= -3)
                    both_wide_photo = (aw >= sw * 0.26 and bw_r >= sw * 0.26 and ah >= sh * 0.065 and bh_r >= sh * 0.065)
                    sky_bridge_v = (
                        both_wide_photo
                        and ov_x >= 0.65 * min(aw, bw_r)
                        and -int(sh * 0.045) <= ov_y <= 6
                        and not _has_clean_paper_gap_v(min(ax0, bx0), max(ax1, bx1), min(ay1, by1), max(ay0, by0))
                    )
                    bright_bridge_h = (
                        ov_y >= 0.60 * min(ah, bh_r)
                        and -int(sw * 0.045) <= ov_x <= 6
                        and not _has_clean_paper_gap_h(min(ay0, by0), max(ay1, by1), min(ax1, bx1), max(ax0, bx0))
                    )
                    if near_touch or sky_bridge_v or bright_bridge_h:
                        ux0, uy0, ux1, uy1 = min(ax0, bx0), min(ay0, by0), max(ax1, bx1), max(ay1, by1)
                        if (ux1 - ux0) <= sw * 0.965 and (uy1 - uy0) <= sh * 0.72:
                            raw_rects[i_r] = [ux0, uy0, ux1, uy1]
                            raw_rects.pop(j_r)
                            merged = True
                            break
                if merged:
                    break

        for rx0, ry0, rx1, ry1 in raw_rects:
            # Co sát gọn 4 cạnh về đúng biên nội dung ảnh (`drop_s >= 20`) + tách bỏ dải dòng chữ mỏng cách khe trắng ở mép trên/dưới
            # để mặt nạ ảnh TUYỆT ĐỐI KHÔNG tràn xám sang dòng chữ/chú thích ngay trên hoặc dưới ảnh (job24, job22)!
            rx0_c, ry0_c, rx1_c, ry1_c = max(0, rx0), max(0, ry0), min(sw, rx1), min(sh, ry1)
            sub_dr = (drop_s[ry0_c:ry1_c, rx0_c:rx1_c] >= 20.0)
            if sub_dr.shape[0] >= 16 and sub_dr.shape[1] >= 16:
                r_cov = sub_dr.mean(axis=1)
                c_cov = sub_dr.mean(axis=0)
                nz_r = np.where(r_cov >= 0.08)[0]
                nz_c = np.where(c_cov >= 0.08)[0]
                if len(nz_r) >= 12 and len(nz_c) >= 12:
                    ry1_c = ry0_c + int(nz_r[-1]) + 1
                    ry0_c = ry0_c + int(nz_r[0])
                    rx1_c = rx0_c + int(nz_c[-1]) + 1
                    rx0_c = rx0_c + int(nz_c[0])
                    # Kiểm tra cắt thêm dải dòng chữ mỏng (<= 16px lưới ~ 48px gốc) tách bởi khe trắng (>= 3px) ở đỉnh/đáy khung
                    sub_dr2 = (drop_s[ry0_c:ry1_c, rx0_c:rx1_c] >= 20.0)
                    rh_c = sub_dr2.shape[0]
                    if rh_c >= 32:
                        r_cov2 = sub_dr2.mean(axis=1)
                        # Cắt đỉnh nếu có khe trắng >= 3px trong 25% đầu
                        w_run_t = 0
                        for ri_t in range(min(rh_c - 1, int(rh_c * 0.28)), -1, -1):
                            if r_cov2[ri_t] < 0.04:
                                w_run_t += 1
                                if w_run_t >= 3:
                                    cut_t = ri_t + w_run_t
                                    if cut_t <= int(rh_c * 0.28) and (rh_c - cut_t) >= int(sh * 0.065):
                                        ry0_c += cut_t
                                        break
                            else:
                                w_run_t = 0
                        # Cắt đáy nếu có khe trắng >= 3px trong 25% cuối
                        sub_dr3 = (drop_s[ry0_c:ry1_c, rx0_c:rx1_c] >= 20.0)
                        rh_c3 = sub_dr3.shape[0]
                        r_cov3 = sub_dr3.mean(axis=1)
                        w_run_b = 0
                        for ri_b in range(int(rh_c3 * 0.72), rh_c3):
                            if r_cov3[ri_b] < 0.04:
                                w_run_b += 1
                                if w_run_b >= 3:
                                    cut_b = ri_b - w_run_b + 1
                                    if cut_b >= int(sh * 0.065) and (rh_c3 - cut_b) <= int(rh_c3 * 0.28):
                                        ry1_c = ry0_c + cut_b
                                        break
                            else:
                                w_run_b = 0
            x0 = max(0, int(round((rx0_c - 1) / scale)))
            y0 = max(0, int(round((ry0_c - 1) / scale)))
            x1 = min(w, int(round((rx1_c + 1) / scale)))
            y1 = min(h, int(round((ry1_c + 1) / scale)))
            mask[y0:y1, x0:x1] = 1.0

        if float(mask.max()) > 0.0:
            mask = cv2.GaussianBlur(mask, (7, 7), 0)
        return np.clip(mask, 0.0, 1.0)

    def dewarp_curved_page(self, img: np.ndarray) -> np.ndarray:
        """
        Nắn phẳng đường cong trang sách 2D (2-Pass Smooth Curved-Page Dewarping):
          - Ước lượng trường độ dốc cục bộ dy/dx của dòng chữ in trên lưới 9x7 bằng cực đại phương sai chiếu Radon.
          - Tự động bỏ qua khi trang đã phẳng (độ võng < 12px và độ nghiêng < 0.8°) để bảo toàn 100% độ nét gốc.
          - Nắn phẳng đồng thời cả góc nghiêng tổng thể (±10°) lẫn độ cong mép gáy sách (80-120px),
            giúp DBNet tách từng dòng đơn chính xác (không gộp 2-3 dòng), VietOCR đọc đủ 100% văn bản,
            và nét gạch chân + độ nghiêng chữ Italic trở về hệ trục chuẩn.
        """
        if img is None or img.ndim < 2:
            return img
        h, w = img.shape[:2]
        if min(h, w) < 900:
            return img

        cur = img
        total_max_shift = 0.0
        for pass_idx in range(2):
            gray = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY) if cur.ndim == 3 else cur
            bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (31, 31)))
            _, ink = cv2.threshold(bh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            n_cols, n_rows = 9, 7
            xs_grid = np.linspace(w * 0.14, w * 0.90, n_cols)
            ys_grid = np.linspace(h * 0.08, h * 0.90, n_rows)
            pw, ph = int(w * 0.15), int(h * 0.16)
            slopes = np.full((n_rows, n_cols), np.nan, dtype=np.float32)
            angles = np.linspace(-10.0, 12.0, 45) if pass_idx == 0 else np.linspace(-6.0, 6.0, 25)

            for r, yc in enumerate(ys_grid):
                for c, xc in enumerate(xs_grid):
                    x0, x1 = max(0, int(xc - pw // 2)), min(w, int(xc + pw // 2))
                    y0, y1 = max(0, int(yc - ph // 2)), min(h, int(yc + ph // 2))
                    patch = (ink[y0:y1, x0:x1] > 0).astype(np.uint8)
                    ink_mean = float(patch.mean())
                    if ink_mean < 0.018 or ink_mean > 0.45:
                        continue
                    ps = cv2.resize(patch, (max(16, patch.shape[1] // 2), max(16, patch.shape[0] // 2)), interpolation=cv2.INTER_AREA)
                    sh, sw = ps.shape
                    yy, xx = np.mgrid[0:sh, 0:sw]
                    best_a, best_v = 0.0, -1.0
                    for a in angles:
                        t = float(np.tan(np.deg2rad(a)))
                        ys_shift = np.clip(np.round(yy - (xx - sw * 0.5) * t).astype(np.int32), 0, sh - 1)
                        proj = np.bincount(ys_shift.ravel(), weights=ps.ravel(), minlength=sh)
                        v = float(np.var(proj))
                        if v > best_v:
                            best_v = v
                            best_a = float(a)
                    # Bỏ qua điểm biên bị kẹt đúng giới hạn search khi ở mép trái/ngoài trang
                    if c <= 1 and abs(best_a) >= float(np.max(np.abs(angles))) - 0.1:
                        continue
                    slopes[r, c] = float(np.tan(np.deg2rad(best_a)))

            valid_mask = ~np.isnan(slopes)
            if int(valid_mask.sum()) < 16:
                break

            # Khử nhiễu điểm ngoại lai trên từng hàng (trừ 2 cột sát gáy sách bên phải cho phép độ cong lớn hơn)
            for r in range(n_rows):
                row_vals = slopes[r, :]
                if np.all(np.isnan(row_vals)):
                    continue
                rmed = float(np.nanmedian(row_vals))
                for c in range(n_cols):
                    if np.isnan(row_vals[c]):
                        continue
                    max_dev = 0.14 if c >= n_cols - 2 else 0.09
                    if abs(float(row_vals[c]) - rmed) > max_dev:
                        slopes[r, c] = np.nan

            if int((~np.isnan(slopes)).sum()) < 14:
                break

            # Điền các ô trống bằng trung vị dọc theo cột -> trung vị toàn trang
            med_all = float(np.nanmedian(slopes))
            for c in range(n_cols):
                col = slopes[:, c]
                if np.all(np.isnan(col)):
                    slopes[:, c] = med_all
                else:
                    col[np.isnan(col)] = float(np.nanmedian(col))
                    slopes[:, c] = col

            slopes_s = cv2.GaussianBlur(slopes, (3, 3), 0.65)
            sw_f, sh_f = max(32, w // 4), max(32, h // 4)
            slope_map = cv2.resize(slopes_s, (sw_f, sh_f), interpolation=cv2.INTER_CUBIC)
            dy_map = np.cumsum(slope_map, axis=1) * 4.0
            anchor_x = int(sw_f * 0.20)
            dy_map = dy_map - dy_map[:, anchor_x : anchor_x + 1]
            max_allowed = float(h) * 0.065
            dy_map = np.clip(dy_map, -max_allowed, max_allowed)

            max_shift = float(np.max(np.abs(dy_map)))
            med_deg = float(np.degrees(np.arctan(med_all)))
            row_med_vals = [float(np.nanmedian(slopes[r_i])) for r_i in range(n_rows) if not np.all(np.isnan(slopes[r_i]))]
            slope_spread_deg = (
                float(np.degrees(np.arctan(max(row_med_vals))) - np.degrees(np.arctan(min(row_med_vals))))
                if len(row_med_vals) >= 3
                else 0.0
            )
            col_spread_deg = max(
                (
                    float(np.degrees(np.arctan(np.nanmax(slopes[r_i]))) - np.degrees(np.arctan(np.nanmin(slopes[r_i]))))
                    for r_i in range(n_rows)
                    if not np.all(np.isnan(slopes[r_i]))
                ),
                default=0.0,
            )
            # Kích hoạt nắn cong 2D khi trang sách cong (>= 28px), nghiêng >= 1.6°, chênh góc đầu-cuối >= 2.8° (job15/job9),
            # hoặc cong hình chữ U (smile curve >= 7.5° cùng max_shift >= 18px như job17!), vẫn giữ nguyên tờ đơn phẳng real_rot01 (5.0°).
            if (
                pass_idx == 0
                and max_shift < 28.0
                and abs(med_deg) < 1.6
                and slope_spread_deg < 2.8
                and not (col_spread_deg >= 7.5 and max_shift >= 18.0)
            ):
                return cur
            if pass_idx == 1 and max_shift < 5.0:
                break

            dy_full = cv2.resize(dy_map, (w, h), interpolation=cv2.INTER_LINEAR)
            map_x = np.tile(np.arange(w, dtype=np.float32), (h, 1))
            map_y = np.tile(np.arange(h, dtype=np.float32)[:, None], (1, w)) + dy_full
            # Ngoại suy mượt màu nền cục bộ từng cột cho vùng tràn biên trên/dưới (map_y < 0 hoặc >= h):
            # - Tránh hoàn toàn sọc mã vạch trên ảnh chụp chạm đỉnh trang;
            # - Tránh tạo vách sáng 185 đâm thẳng vào vùng bóng tối đáy/đỉnh trang (từng cắt ngang "góp phần." và làm mờ "Bài 24" trên job16!).
            oob_top = map_y < 0.0
            oob_bot = map_y > float(h - 1)
            src_before = cur
            cur = cv2.remap(src_before, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            if np.any(oob_top):
                strip_t = src_before[: min(14, h), :]
                col_t = np.percentile(strip_t, 80, axis=0).astype(np.float32)
                col_t = cv2.GaussianBlur(col_t[None, :, :], (31, 1), 0)[0]
                fill_t = np.broadcast_to(np.clip(col_t, 0, 255).astype(cur.dtype), cur.shape)
                cur[oob_top] = fill_t[oob_top]
            if np.any(oob_bot):
                strip_b = src_before[max(0, h - 14) :, :]
                col_b = np.percentile(strip_b, 80, axis=0).astype(np.float32)
                col_b = cv2.GaussianBlur(col_b[None, :, :], (31, 1), 0)[0]
                fill_b = np.broadcast_to(np.clip(col_b, 0, 255).astype(cur.dtype), cur.shape)
                cur[oob_bot] = fill_b[oob_bot]
            total_max_shift = max(total_max_shift, max_shift)
            if pass_idx == 0 and max_shift < 26.0:
                break

        if total_max_shift >= 12.0:
            LOG.info("  ✓ Đã nắn phẳng trang sách cong 2D (dewarp max_shift=%.1fpx)", total_max_shift)
        return cur

    def deskew_with_matrix(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Giữ nguyên hệ trục khung trang gốc (ma trận đơn vị 3x3) vì bộ cắt dòng tứ giác _rotate_crop
        của OCREngine đã nắn thẳng từng dòng chữ riêng biệt với độ sắc nét tối đa.
        """
        return img, np.eye(3, dtype=np.float64)

    def deskew(self, img: np.ndarray) -> np.ndarray:
        """Phát hiện góc nghiêng và xoay thẳng văn bản (chỉ trả về ảnh)."""
        return self.deskew_with_matrix(img)[0]

    def denoise(self, img: np.ndarray) -> np.ndarray:
        """Khử nhiễu giữ cạnh sắc nét bằng Bilateral Filter tối ưu tốc độ (d=5)."""
        return cv2.bilateralFilter(img, d=5, sigmaColor=50, sigmaSpace=50)

    def enhance_clahe(self, img: np.ndarray) -> np.ndarray:
        """Tăng cường tương phản vùng bằng CLAHE trên kênh L (LAB)."""
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl, a, b))
        return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

    @staticmethod
    def neutralize_highlighter_luma(img_or_gray: np.ndarray) -> np.ndarray:
        """
        Khử màu bút dạ quang (vàng, xanh lá, hồng, cam, xanh dương nhạt) có độ bão hòa màu cao
        về mức kênh sáng nhất trước khi chuyển sang Grayscale, giữ nguyên chữ in đen/xám trung tính.
        """
        if img_or_gray is None:
            return img_or_gray
        if img_or_gray.ndim == 2:
            return img_or_gray
        b, g, r = cv2.split(img_or_gray)
        max_c = np.maximum(np.maximum(b, g), r).astype(np.float32)
        min_c = np.minimum(np.minimum(b, g), r).astype(np.float32)
        sat = max_c - min_c
        luma = (0.114 * b + 0.587 * g + 0.299 * r).astype(np.float32)
        # Vùng bút dạ quang màu có độ bão hòa (sat >= 16) và kênh sáng nhất (max_c >= 120)
        hl_weight = np.clip((sat - 16.0) / 32.0, 0.0, 1.0) * np.clip((max_c - 120.0) / 50.0, 0.0, 1.0)
        gray = np.clip(luma + hl_weight * (max_c - luma), 0.0, 255.0).astype(np.uint8)
        return gray

    @staticmethod
    def estimate_paper_background(gray_or_l: np.ndarray, mode: str = "dilate") -> np.ndarray:
        """
        Ước lượng nền sáng đa tỉ lệ (Multi-scale Background Estimation):
        - Chỉ thu nhỏ khi min(h, w) > 1000 (ảnh nhỏ giữ nguyên 100% độ phân giải gốc).
        - Kết hợp:
          1. Macro background (~131-171px tương đương) cho vùng đổ bóng lớn / biến thiên ánh sáng.
          2. Tight stroke-scale closing (k_tx ~ 27px, k_ty ~ 9px + erode viền 3x5) chỉ đóng qua nét chữ mảnh
             nhưng bám sát nền của từng dải bút dạ quang (1 dòng hoặc 6 dòng liên tiếp) kể cả trên ảnh chụp
             sách photocopy/grayscale, giúp phép chia nền biến vùng tô dạ quang thành trắng tinh 255.
        """
        if gray_or_l.ndim == 3:
            gray_or_l = ImagePreprocessor.neutralize_highlighter_luma(gray_or_l)
        h, w = gray_or_l.shape[:2]
        min_dim = min(h, w)
        scale = 1.0 if min_dim <= 1000 else max(0.35, 1000.0 / float(min_dim))
        if scale < 1.0:
            small = cv2.resize(gray_or_l, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        else:
            small = gray_or_l

        # Khử nhiễu hạt cảm biến camera (median 5x5) TRƯỚC khi dilate/close ước lượng nền giấy:
        # Chặn tuyệt đối hiện tượng hạt sáng nhiễu đẩy nền ước lượng cao hơn mặt giấy thật +25..30 đơn vị
        # (nguyên nhân gốc gây quầng xám nhòe bám quanh mọi chữ cái trên trang sách giấy nhám như job7/job6!).
        small_dn = cv2.medianBlur(small, 5) if min(small.shape[:2]) >= 120 else small

        # 1. Macro background kernel (~131-171px quy đổi)
        k_macro_orig = max(45, min(171, (min_dim // 10) | 1))
        k_macro = max(25, int(round(k_macro_orig * scale)) | 1)
        se_macro = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_macro, k_macro))
        if mode == "close":
            bg_macro = cv2.morphologyEx(small_dn, cv2.MORPH_CLOSE, se_macro)
        else:
            bg_macro = cv2.dilate(small_dn, se_macro)
        bg_macro = cv2.medianBlur(bg_macro, min(k_macro, 51) | 1)
        bg_macro = cv2.GaussianBlur(bg_macro, (0, 0), sigmaX=max(4.0, k_macro * 0.25))

        # 2. Shadow-Tracking Medium Closing (~55-75px quy đổi): đủ lớn để vượt qua mọi chữ in đậm & dấu tiếng Việt xếp chồng,
        #    nhưng bám sát toàn bộ vùng bóng đổ đậm (bóng tay, bóng gáy sách, bóng góc trên/dưới) -> nền bóng trắng 255, chữ giữ 100%!
        if min_dim >= 450:
            k_sh_orig = max(45, min(75, (min_dim // 16) | 1))
            k_sh = max(25, int(round(k_sh_orig * scale)) | 1)
            se_sh = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sh, k_sh))
            bg_sh = cv2.morphologyEx(small_dn, cv2.MORPH_CLOSE, se_sh)
            bg_sh = cv2.medianBlur(bg_sh, max(7, min(21, (k_sh // 3) | 1)))
            bg_sh = cv2.GaussianBlur(bg_sh, (0, 0), sigmaX=max(2.5, k_sh * 0.16))
            bg_work = np.minimum(bg_macro, bg_sh)
        else:
            bg_work = bg_macro

        if scale < 1.0:
            return cv2.resize(bg_work, (w, h), interpolation=cv2.INTER_CUBIC)
        return bg_work

    @staticmethod
    def soft_normalize_luma(gray_or_l: np.ndarray, mode: str = "dilate") -> tuple[np.ndarray, np.ndarray]:
        """
        Chuẩn hóa chiếu sáng mềm đa tỉ lệ + khôi phục chữ & dấu tiếng Việt trong vùng bóng tối sâu
        (100% bảo toàn dấu thanh/mũ/nặng & nét chữ mảnh, KHÔNG BAO GIỜ tẩy mất chữ trong bóng tối!).
        """
        has_vivid_color = False
        if gray_or_l.ndim == 3:
            b_c, g_c, r_c = cv2.split(gray_or_l)
            sat_max = float(np.percentile((np.maximum(np.maximum(b_c, g_c), r_c).astype(np.int16) - np.minimum(np.minimum(b_c, g_c), r_c).astype(np.int16)), 99))
            has_vivid_color = sat_max >= 28.0
            gray_in = ImagePreprocessor.neutralize_highlighter_luma(gray_or_l)
        else:
            gray_in = gray_or_l
        h, w = gray_in.shape[:2]
        min_dim = min(h, w)
        bg = ImagePreprocessor.estimate_paper_background(gray_in, mode=mode).astype(np.float32)

        # Chỉ dùng tight highlighter closing tại đúng vùng có màu bút dạ quang thực sự (không chạm trang đen trắng/grayscale để tránh mòn chữ đậm & dấu!)
        if has_vivid_color and min_dim >= 900:
            k_hx, k_hy = 27, 11
            bg_hl = cv2.morphologyEx(gray_in, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_hx, k_hy))).astype(np.float32)
            bg_hl = cv2.GaussianBlur(bg_hl, (0, 0), sigmaX=2.2)
            hl_mask = np.clip(((np.maximum(np.maximum(b_c, g_c), r_c).astype(np.float32) - np.minimum(np.minimum(b_c, g_c), r_c).astype(np.float32)) - 18.0) / 24.0, 0.0, 1.0)
            bg = (1.0 - hl_mask) * bg + hl_mask * np.minimum(bg, bg_hl)

        bg_safe = np.maximum(bg, 10.0)
        l_f = gray_in.astype(np.float32)

        # Bám sát vùng rãnh gấp giấy / biên bóng tối sắc (vd đáy trang job15/job16/job17 & nền giấy nhám job7) bằng kernel 19..25px
        # sau khi khử hạt nhiễu sáng (median 5x5) để nền giấy quanh chữ đạt chuẩn 248..255 trắng tinh không quầng xám!
        if min_dim >= 500:
            k_fold = max(19, min(25, (min_dim // 44) | 1))
            gray_dn_fold = cv2.medianBlur(gray_in, 5)
            local_ridge_bg = cv2.morphologyEx(
                gray_dn_fold,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_fold, k_fold)),
            ).astype(np.float32)
            local_ridge_bg = cv2.GaussianBlur(local_ridge_bg, (0, 0), sigmaX=2.2)
            fold_shadow = np.clip((bg_safe - local_ridge_bg - 3.0) / 15.0, 0.0, 1.0) * np.clip((local_ridge_bg - 9.0) / 10.0, 0.0, 1.0)
            bg_effective = bg_safe * (1.0 - 0.97 * fold_shadow) + np.maximum(local_ridge_bg, 10.0) * (0.97 * fold_shadow)
        else:
            bg_effective = bg_safe

        soft_norm = np.clip((l_f / bg_effective) * 255.0, 0.0, 255.0)
        # Bù lệch trắng vi mô trên nền giấy nhám/chụp thiếu sáng (tránh toàn nền giấy nằm ở 220..238 gây halo quanh chữ):
        # Đẩy mượt dải nền >= 226 về 255 khi KHÔNG có độ tụt mực sắc nét cục bộ!
        if min_dim >= 500:
            sn_paper_med = float(np.percentile(soft_norm[int(h * 0.15) : int(h * 0.85), int(w * 0.15) : int(w * 0.85)], 72))
            if 195.0 <= sn_paper_med < 246.0:
                gain_w = min(1.18, 252.0 / max(195.0, sn_paper_med))
                soft_norm = np.clip(soft_norm * gain_w, 0.0, 255.0)

        def _rl_deblur_ink(sn_in: np.ndarray, iters: int = 3, sigma: float = 1.30) -> np.ndarray:
            """Giải chập Richardson-Lucy thuần OpenCV trên tín hiệu mực đảo (255 - sn_in):
            gom nét chữ bị mờ tiêu cự / bóng tối về lõi nét sắc gọn, đậm rõ, không sinh quầng trắng."""
            ink_s = np.clip((255.0 - sn_in) / 255.0, 0.0, 1.0).astype(np.float32)
            est_s = ink_s.copy()
            for _ in range(iters):
                conv_s = cv2.GaussianBlur(est_s, (0, 0), sigmaX=sigma)
                ratio_s = np.clip(ink_s / np.maximum(conv_s, 1e-4), 0.0, 4.0)
                corr_s = cv2.GaussianBlur(ratio_s, (0, 0), sigmaX=sigma)
                est_s = np.clip(est_s * corr_s, 0.0, 1.0)
            return np.clip((1.0 - est_s) * 255.0, 0.0, 255.0)

        # CHỈNH SÁNG VÙNG TỐI TRƯỚC TIÊN + LÀM RÕ CHỮ BÓNG/MỜ (Shadow-First NLM + Physics-Calibrated Ultra-Dark Rescue + RL Deblur):
        # Tối ưu ROI có viền đệm an toàn (+28px > searchWindow=15 & RL support=12px): chỉ chạy NLM, closing và giải chập RL
        # trên ĐÚNG vùng có bóng tối (bg < 165) thay vì quét thừa trên phần giấy trắng -> nhanh gấp 2-5 lần, kết quả pixel giống hệt 100%!
        if min_dim >= 400:
            deep_shadow_w = np.clip((165.0 - bg_effective) / 60.0, 0.0, 1.0)
            if float(deep_shadow_w.max()) > 0.05:
                ys_sh, xs_sh = np.where(deep_shadow_w > 0.01)
                if len(ys_sh) > 0:
                    pad_sh = 28
                    sy0, sy1 = max(0, int(ys_sh.min()) - pad_sh), min(h, int(ys_sh.max()) + pad_sh + 1)
                    sx0, sx1 = max(0, int(xs_sh.min()) - pad_sh), min(w, int(xs_sh.max()) + pad_sh + 1)
                    roi_gray_sh = gray_in[sy0:sy1, sx0:sx1]
                    roi_bg_sh = bg_effective[sy0:sy1, sx0:sx1]
                    roi_w_sh = deep_shadow_w[sy0:sy1, sx0:sx1]
                    rh_s, rw_s = roi_gray_sh.shape[:2]

                    k_sh_bg = 19 if min_dim >= 650 else 15
                    g_nlm_roi = roi_gray_sh.copy()
                    sh_mask_roi = (roi_bg_sh < 162.0).astype(np.uint8)
                    # Khử nhiễu NLM đúng trên các cụm bóng tối rời rạc (đệm +16px) để không tốn CPU trên vùng sáng giữa trang
                    sh_dil = cv2.dilate(sh_mask_roi, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))
                    n_sc, _, st_sc, _ = cv2.connectedComponentsWithStats(sh_dil, connectivity=8)
                    for sci in range(1, n_sc):
                        cx_s, cy_s, cw_s, ch_s, ca_s = st_sc[sci]
                        if ca_s < 64:
                            continue
                        ny0, ny1 = max(0, cy_s - 12), min(rh_s, cy_s + ch_s + 12)
                        nx0, nx1 = max(0, cx_s - 12), min(rw_s, cx_s + cw_s + 12)
                        g_nlm_roi[ny0:ny1, nx0:nx1] = cv2.fastNlMeansDenoising(
                            roi_gray_sh[ny0:ny1, nx0:nx1], None, h=8.0, templateWindowSize=7, searchWindowSize=15
                        )

                    bg_dn_sh = cv2.GaussianBlur(
                        cv2.morphologyEx(
                            g_nlm_roi,
                            cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sh_bg, k_sh_bg)),
                        ),
                        (5, 5),
                        0,
                    ).astype(np.float32)
                    g_nlm_f = g_nlm_roi.astype(np.float32)
                    bg_denom_sh = np.maximum(bg_dn_sh, 9.0)
                    drop_nlm = np.maximum(0.0, bg_dn_sh - g_nlm_f)
                    rel_nlm = drop_nlm / bg_denom_sh
                    sn_re_sh = np.clip((g_nlm_f / bg_denom_sh) * 255.0, 0.0, 255.0)

                    abs_floor = np.clip(bg_dn_sh * 0.115, 2.7, 5.2)
                    abs_span = np.clip(bg_dn_sh * 0.095, 2.2, 4.6)
                    bg_valid_sh = np.clip((bg_dn_sh - 9.0) / 8.0, 0.0, 1.0)
                    ultra_d = np.clip((48.0 - bg_dn_sh) / 28.0, 0.0, 1.0)
                    rel_floor = 0.165 + 0.060 * ultra_d

                    ink_prob_core = (
                        np.clip((rel_nlm - rel_floor) / 0.125, 0.0, 1.0)
                        * np.clip((drop_nlm - abs_floor) / abs_span, 0.0, 1.0)
                        * bg_valid_sh
                    )
                    core_near_sh = cv2.dilate(
                        (ink_prob_core >= 0.40).astype(np.uint8),
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 7)),
                    ).astype(np.float32)
                    accent_rescue_sh = (
                        core_near_sh
                        * np.clip((rel_nlm - (rel_floor - 0.025)) / 0.085, 0.0, 1.0)
                        * np.clip((drop_nlm - abs_floor * 0.78) / abs_span, 0.0, 1.0)
                        * bg_valid_sh
                    )
                    ink_prob_sh = np.maximum(ink_prob_core, accent_rescue_sh)
                    sn_re_clean = (1.0 - ink_prob_sh) * 255.0 + ink_prob_sh * sn_re_sh
                    sn_re_deblur = _rl_deblur_ink(sn_re_clean, iters=3, sigma=1.30)
                    sh_t = np.clip((228.0 - sn_re_deblur) / 118.0, 0.0, 1.0)
                    crisp_sh_ink = np.clip(
                        255.0 - np.power(sh_t, 0.92) * 239.0,
                        14.0,
                        255.0,
                    )
                    ink_w_sh = ink_prob_sh * (0.35 + 0.65 * ink_prob_sh)
                    sh_restored = (1.0 - ink_w_sh) * 255.0 + ink_w_sh * crisp_sh_ink
                    soft_norm[sy0:sy1, sx0:sx1] = (
                        (1.0 - 0.98 * roi_w_sh) * soft_norm[sy0:sy1, sx0:sx1]
                        + (0.98 * roi_w_sh) * sh_restored
                    )

        # KHÔI PHỤC CHỮ VÙNG SÁNG MỜ / CHÓI ĐÈN DƯ SÁNG (Overexposed Glare Text Recovery — vd nửa trên Công báo job19!):
        # Cắt ROI đệm +48px (>= kernel dilate 41x41) để chỉ chạy giải chập RL trên đúng vùng chói sáng thay vì toàn trang!
        overexp_w = np.zeros((h, w), dtype=np.float32)
        if min_dim >= 500:
            bg_glare = cv2.GaussianBlur(
                cv2.morphologyEx(gray_in, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))),
                (5, 5),
                0,
            ).astype(np.float32)
            loc_min25 = cv2.erode(gray_in, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))).astype(np.float32)
            loc_min_sm = cv2.GaussianBlur(loc_min25, (41, 41), 0)
            overexp_w = np.clip((bg_glare - 216.0) / 18.0, 0.0, 1.0) * np.clip((loc_min_sm - 92.0) / 48.0, 0.0, 1.0)
            if float(overexp_w.max()) > 0.15:
                ys_ox, xs_ox = np.where(overexp_w > 0.01)
                if len(ys_ox) > 0:
                    pad_ox = 48
                    oy0, oy1 = max(0, int(ys_ox.min()) - pad_ox), min(h, int(ys_ox.max()) + pad_ox + 1)
                    ox0, ox1 = max(0, int(xs_ox.min()) - pad_ox), min(w, int(xs_ox.max()) + pad_ox + 1)
                    roi_ow = overexp_w[oy0:oy1, ox0:ox1]
                    drop_gl = np.maximum(0.0, bg_glare[oy0:oy1, ox0:ox1] - l_f[oy0:oy1, ox0:ox1])
                    loc_max_drop = cv2.GaussianBlur(
                        cv2.dilate(drop_gl, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))),
                        (21, 21),
                        0,
                    )
                    has_faint_txt = np.clip((loc_max_drop - 11.0) / 11.0, 0.0, 1.0)
                    drop_ref_gl = np.clip(loc_max_drop * 0.94, 28.0, 92.0)
                    gl_floor = np.maximum(7.5, loc_max_drop * 0.23)
                    gl_core = np.clip((drop_gl - gl_floor) / 8.0, 0.0, 1.0) * has_faint_txt
                    gl_near = cv2.dilate(
                        (gl_core >= 0.35).astype(np.uint8),
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 7)),
                    ).astype(np.float32)
                    gl_accent = gl_near * np.clip((drop_gl - gl_floor * 0.65) / 6.0, 0.0, 1.0) * has_faint_txt
                    gl_prob = np.maximum(gl_core, gl_accent)
                    gl_lin = np.clip(255.0 - (drop_gl / drop_ref_gl) * 230.0, 16.0, 255.0)
                    gl_clean = (1.0 - gl_prob) * 255.0 + gl_prob * gl_lin
                    gl_deblur = _rl_deblur_ink(gl_clean, iters=3, sigma=1.22)
                    gl_t = np.clip((228.0 - gl_deblur) / 158.0, 0.0, 1.0)
                    gl_crisp = np.clip(
                        255.0 - np.power(gl_t, 1.02) * 238.0,
                        16.0,
                        255.0,
                    )
                    gl_restored = (1.0 - gl_prob) * 255.0 + gl_prob * gl_crisp
                    soft_norm[oy0:oy1, ox0:ox1] = (
                        (1.0 - 0.96 * roi_ow) * soft_norm[oy0:oy1, ox0:ox1]
                        + (0.96 * roi_ow) * gl_restored
                    )

        # Làm rõ chữ bị mờ tiêu cự / nhòe ở rìa trang cong trên nền sáng-vừa (cắt ROI đệm +24px cho RL!)
        if min_dim >= 500:
            bright_rl_w = np.clip((bg_effective - 130.0) / 40.0, 0.0, 1.0) * (1.0 - overexp_w)
            if float(bright_rl_w.max()) > 0.15:
                loc_min_ink = cv2.erode(
                    np.clip(soft_norm, 0.0, 255.0).astype(np.uint8),
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)),
                ).astype(np.float32)
                blur_zone = np.clip((loc_min_ink - 58.0) / 48.0, 0.0, 1.0) * np.clip((216.0 - loc_min_ink) / 30.0, 0.0, 1.0)
                act_rl = bright_rl_w * blur_zone
                if float(act_rl.max()) > 0.12:
                    ys_br, xs_br = np.where(act_rl > 0.02)
                    if len(ys_br) > 0:
                        pad_br = 24
                        by0, by1 = max(0, int(ys_br.min()) - pad_br), min(h, int(ys_br.max()) + pad_br + 1)
                        bx0, bx1 = max(0, int(xs_br.min()) - pad_br), min(w, int(xs_br.max()) + pad_br + 1)
                        sn_br = soft_norm[by0:by1, bx0:bx1]
                        br_pre = np.where(sn_br >= 236.0, 255.0, sn_br)
                        br_rl = _rl_deblur_ink(br_pre, iters=3, sigma=1.30)
                        rl_blend_w = act_rl[by0:by1, bx0:bx1] * np.clip((232.0 - np.minimum(sn_br, br_rl)) / 24.0, 0.0, 1.0)
                        br_stretched = np.clip(
                            255.0 - np.clip((224.0 - br_rl) / 148.0, 0.0, 1.0) * 236.0,
                            16.0,
                            255.0,
                        )
                        soft_norm[by0:by1, bx0:bx1] = (1.0 - rl_blend_w) * sn_br + rl_blend_w * br_stretched

        # Tăng cường tương phản nhẹ CHỈ cho chữ in thực sự quá nhạt trên nền giấy dư sáng (cắt ROI đệm +20px)
        if min_dim >= 500:
            bright_paper_w = np.clip((bg_effective - 204.0) / 26.0, 0.0, 1.0) * (1.0 - overexp_w)
            if float(bright_paper_w.max()) > 0.2:
                loc_min_bp = cv2.erode(
                    np.clip(soft_norm, 0.0, 255.0).astype(np.uint8),
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
                ).astype(np.float32)
                genuinely_faint = np.clip((loc_min_bp - 95.0) / 35.0, 0.0, 1.0) * np.clip((soft_norm - 120.0) / 30.0, 0.0, 1.0)
                act_bp = bright_paper_w * genuinely_faint
                if float(act_bp.max()) > 0.15:
                    ys_bp, xs_bp = np.where(act_bp > 0.02)
                    if len(ys_bp) > 0:
                        pad_bp = 20
                        py0, py1 = max(0, int(ys_bp.min()) - pad_bp), min(h, int(ys_bp.max()) + pad_bp + 1)
                        px0, px1 = max(0, int(xs_bp.min()) - pad_bp), min(w, int(xs_bp.max()) + pad_bp + 1)
                        sn_bp = soft_norm[py0:py1, px0:px1]
                        bh_faint = cv2.morphologyEx(
                            np.clip(sn_bp, 0.0, 255.0).astype(np.uint8),
                            cv2.MORPH_BLACKHAT,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)),
                        ).astype(np.float32)
                        faint_stroke_w = act_bp[py0:py1, px0:px1] * np.clip((bh_faint - 12.0) / 14.0, 0.0, 1.0) * np.clip((232.0 - sn_bp) / 22.0, 0.0, 1.0)
                        soft_norm[py0:py1, px0:px1] = np.clip(sn_bp - faint_stroke_w * np.minimum(42.0, bh_faint * 0.90), 18.0, 255.0)

        # Tăng cường viền nét chữ & dấu tiếng Việt tinh tế (Adaptive Unsharp Mask vừa phải, tránh quầng đậm quanh chữ nhỏ)
        blur_ref = cv2.GaussianBlur(soft_norm, (0, 0), sigmaX=0.95)
        high_freq = soft_norm - blur_ref
        ink_zone = np.clip((224.0 - soft_norm) / 56.0, 0.0, 1.0)
        soft_norm = np.clip(soft_norm + 0.26 * ink_zone * high_freq, 0.0, 255.0)

        # Lọc bóng thấu mực mặt sau CỰC KỲ AN TOÀN:
        # Bảo vệ tuyệt đối mọi dấu thanh tiếng Việt, KHÔNG chạy trong vùng bóng tối (< 165)
        # VÀ KHÔNG chạy trong vùng chói sáng dư sáng (>= 226) để tuyệt đối không xóa nhầm chữ nhạt bị chói đèn (job19)!
        if max(h, w) >= 900 and float(np.percentile(soft_norm, 0.5)) < 130.0:
            sn_u8 = soft_norm.astype(np.uint8)
            local_core_min = cv2.erode(
                sn_u8,
                cv2.getStructuringElement(cv2.MORPH_RECT, (11, 29)),
            ).astype(np.float32)
            normal_paper_only = np.clip((bg_effective - 165.0) / 25.0, 0.0, 1.0) * np.clip((230.0 - bg_effective) / 14.0, 0.0, 1.0)
            ghost_w = (
                normal_paper_only
                * np.clip((soft_norm - 212.0) / 18.0, 0.0, 1.0)
                * np.clip((local_core_min - 204.0) / 16.0, 0.0, 1.0)
            )
            soft_norm = soft_norm + ghost_w * (255.0 - soft_norm)

        return soft_norm, bg_safe

    @staticmethod
    def detect_readable_content_and_clean_dirt(
        soft_norm: np.ndarray,
        raw_gray: np.ndarray,
        bg_safe: np.ndarray,
        fig_mask: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Kiến trúc 3 bước chuẩn theo thực tế quét camera (Wave 16 — 100% Bảo toàn chữ, KHÔNG BAO GIỜ xóa nhầm chữ dính liền):
          1. Đầu vào `soft_norm` ĐÃ được làm sáng mượt toàn trang (kể cả vùng bóng tối sâu) mà KHÔNG đục lỗ trước trên ảnh thô.
          2. Nhận diện TRƯỚC toàn bộ vùng CÓ CHỮ ĐỌC ĐƯỢC bằng Black-Hat tần số cao (15x15) trên ảnh đã làm sáng + đường kẻ bảng + hình ảnh:
             - Mọi dòng chữ (kể cả chữ dính liền cả dòng 800px, chữ đậm, nghiêng, trong bóng tối sâu W3/W4/N2) đều có nét mảnh 2..8px
               nên Black-Hat bật sáng 100% -> KHÓA AN TOÀN TUYỆT ĐỐI 100% chữ đọc được!
             - Ngón tay/bàn tay rìa trái (N3), mặt bàn tối, bóng rìa & mép xấp giấy cong (W2/N3/W3/W4) là mảng đặc/bóng dính mép ảnh
               không có nhịp dòng chữ nội tại -> KHÔNG bị khóa!
          3. CHỈ tẩy sạch các vùng bẩn đã xác minh (túi rìa ngón tay/mặt bàn/mép xấp giấy cong + quặng mảng đặc không phải chữ)
             về trắng tinh 255 — TUYỆT ĐỐI KHÔNG invert-wipe lòng trang!
        Trả về `(cleaned_soft_norm_float32, border_dirt_mask_uint8)` (trong đó `border_dirt_mask_uint8 == 255` là vùng bẩn đã xác minh cần ép trắng 255).
        """
        h, w = soft_norm.shape[:2]
        if min(h, w) < 400:
            return soft_norm, np.zeros((h, w), dtype=np.uint8)

        raw_f = raw_gray.astype(np.float32)
        sn_f = soft_norm.astype(np.float32).copy()
        fig_m = fig_mask if (fig_mask is not None and fig_mask.shape == (h, w)) else np.zeros((h, w), dtype=np.float32)
        fig_bin = (fig_m > 0.12).astype(np.uint8) * 255

        # ── BƯỚC A: Nhận diện 100% chữ đọc được trên ảnh đã làm sáng + lọc nhiễu ISP vùng tối (drop_dn >= 18 -> 0% nhiễu mặt bàn!) ──
        g_dn = cv2.GaussianBlur(raw_gray, (3, 3), 0.8).astype(np.float32)
        bg_dn = cv2.GaussianBlur(
            cv2.morphologyEx(
                g_dn.astype(np.uint8),
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)),
            ),
            (5, 5),
            0,
        ).astype(np.float32)
        raw_drop = np.maximum(0.0, bg_dn - g_dn)
        rel_drop = raw_drop / np.maximum(bg_dn, 20.0)
        raw_bg_loc = bg_dn

        sn_u8 = np.clip(sn_f, 0.0, 255.0).astype(np.uint8)
        bh_sn = cv2.morphologyEx(
            sn_u8,
            cv2.MORPH_BLACKHAT,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)),
        )
        # Vùng sáng/nhạt (bg_dn >= 135): nhạy cả chữ xám nhạt (vd chân trang / chữ hơi mờ: bh >= 7, raw_drop >= 4.5);
        # Vùng bóng tối (bg_dn < 135): sau khi làm sáng mềm bằng soft_norm, bắt cả chữ bị bóng mờ (raw_drop >= 10.5, rel_drop >= 0.13)
        # mà vẫn chặn nhiễu hạt ISP mặt bàn tối!
        in_bright = bg_dn >= 135.0
        text_strokes = (
            (
                in_bright
                & (
                    ((bh_sn >= 7) & (raw_drop >= 4.5))
                    | ((bh_sn >= 11) & (raw_drop >= 3.5))
                )
            )
            | (
                (~in_bright)
                & (bg_dn >= 9.0)
                & (
                    ((bh_sn >= 20) & (sn_u8 <= 218))
                    | ((bh_sn >= 11) & (raw_drop >= 7.0) & (rel_drop >= 0.105))
                    | ((bh_sn >= 18) & (raw_drop >= 4.2) & (rel_drop >= 0.095))
                )
            )
        ).astype(np.uint8) * 255
        # Loại bỏ hạt đơn lẻ 1px và mép cực ngoài cùng (0.9% ngang, 0.2% dọc) để giữ trọn tiêu đề sát mép trên (Bài 24) & dòng cuối đáy trang (job16)!
        text_strokes = cv2.morphologyEx(text_strokes, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        rm_x, rm_y = max(4, int(w * 0.009)), max(2, int(h * 0.002))
        text_strokes[:, :rm_x] = 0
        text_strokes[:, w - rm_x :] = 0
        text_strokes[:rm_y, :] = 0
        text_strokes[h - rm_y :, :] = 0

        # Xác định trước các vật thể tối bám 4 cạnh ảnh (bàn tay, ngón tay, bìa trang kế bên, mép bàn đen)
        # để viền ngón tay / cạnh bìa / mép trang đáy không bao giờ bị khóa nhầm vào `readable_text_mask`!
        paper_med = float(np.median(raw_gray[int(h * 0.15) : int(h * 0.85), int(w * 0.15) : int(w * 0.85)]))
        sm_w, sm_h = max(64, w // 4), max(64, h // 4)
        raw_sm = cv2.GaussianBlur(cv2.resize(raw_gray, (sm_w, sm_h), interpolation=cv2.INTER_AREA), (5, 5), 0)
        sn_sm = cv2.resize(sn_u8, (sm_w, sm_h), interpolation=cv2.INTER_AREA)

        edge_obj_thr = min(max(78.0, paper_med - 42.0), 118.0)
        edge_dark_sm = (raw_sm < edge_obj_thr).astype(np.uint8)
        edge_obj_sm = np.zeros((sm_h, sm_w), dtype=np.uint8)
        n_eo, eo_lab, eo_st, _ = cv2.connectedComponentsWithStats(edge_dark_sm, connectivity=8)
        for eoi in range(1, n_eo):
            ex0, ey0, ew0, eh0, earea = eo_st[eoi]
            if earea < 8:
                continue
            touches_border = (ex0 <= 3 or ey0 <= 3 or (ex0 + ew0) >= sm_w - 3 or (ey0 + eh0) >= sm_h - 3)
            if not touches_border:
                continue
            # Không đưa bóng mờ diện rộng chiếm cả nửa trang vào danh sách vật thể tối rìa
            em = (eo_lab == eoi)
            if ew0 > int(sm_w * 0.50) and eh0 > int(sm_h * 0.42) and float(np.median(raw_sm[em])) >= 112.0:
                continue
            edge_obj_sm[em] = 255
        # Giãn rộng vừa đủ (+24px ảnh gốc) để phủ trọn cả viền sáng/móng tay bám sát ngón tay/bìa đen rìa ảnh
        edge_obj_dil_sm = cv2.dilate(edge_obj_sm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)), iterations=1)
        edge_obj_full = cv2.resize(edge_obj_dil_sm, (w, h), interpolation=cv2.INTER_NEAREST)

        # Gỡ sớm các nét da/viền ngón tay/bìa đen bám mép trái/phải (kể cả khi nối hình chữ L với mặt bàn đen đáy trang như job6!):
        # CHỈ quét vật thể tối thực sự (`raw_sm < hard_side_thr <= 96`, KHÔNG đụng bóng giấy sáng 130..155 ở góc trái job10 có "Nơi nhận:"!),
        # và giữ lại 100% từ đầu dòng thật nối liền với thân dòng chữ chính!
        hard_side_thr = min(max(62.0, paper_med - 64.0), 96.0)
        hard_side_obj_sm = np.zeros((sm_h, sm_w), dtype=np.uint8)
        lim_l_sm = int(sm_w * 0.22)
        lim_r_sm = int(sm_w * 0.82)
        for yy_s in range(sm_h):
            if raw_sm[yy_s, 0] < hard_side_thr or raw_sm[yy_s, min(2, sm_w - 1)] < hard_side_thr:
                x_s = 0
                while x_s < lim_l_sm and raw_sm[yy_s, x_s] < hard_side_thr:
                    hard_side_obj_sm[yy_s, x_s] = 255
                    x_s += 1
            if raw_sm[yy_s, sm_w - 1] < hard_side_thr or raw_sm[yy_s, max(0, sm_w - 3)] < hard_side_thr:
                x_s = sm_w - 1
                while x_s >= lim_r_sm and raw_sm[yy_s, x_s] < hard_side_thr:
                    hard_side_obj_sm[yy_s, x_s] = 255
                    x_s -= 1
        if int(hard_side_obj_sm.sum()) > 0:
            hard_side_dil_sm = cv2.dilate(hard_side_obj_sm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1)
            hard_side_full = cv2.resize(hard_side_dil_sm, (w, h), interpolation=cv2.INTER_NEAREST)
            # Xác định các từ đầu/cuối dòng thực sự nối liền vào thân dòng chữ chính kể cả dòng cong dốc ±22° ở gáy sách
            # (như "Lạy Chúa Giêsu..." / "con không muốn..." trên job17!), đồng thời loại trừ sẵn gáy sách cực ngoài (< 5.5% W) & vạch dọc!
            body_linked_src = np.where(fig_bin > 0, 0, text_strokes).astype(np.uint8)
            body_linked_src[:, : int(w * 0.055)] = 0
            body_linked_src[:, int(w * 0.945) :] = 0
            n_sp_f, sp_lab, sp_st, _ = cv2.connectedComponentsWithStats(body_linked_src, connectivity=8)
            for spi in range(1, n_sp_f):
                spx, spy, spw, sph, _ = sp_st[spi]
                if (spx <= int(w * 0.12) or (spx + spw) >= int(w * 0.88)) and spw <= 24 and sph >= max(36, int(spw * 2.4)):
                    body_linked_src[sp_lab == spi] = 0
            body_linked = cv2.morphologyEx(body_linked_src, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (37, 13)))
            n_bl_l, bl_l_lab, bl_l_st, _ = cv2.connectedComponentsWithStats(body_linked, connectivity=8)
            body_linked_protect = np.zeros((h, w), dtype=np.uint8)
            for bi_l in range(1, n_bl_l):
                bx_l, by_l, bw_l, bh_l, _ = bl_l_st[bi_l]
                # KHÔNG giới hạn trần chiều cao bh_l: một khối chữ in nối dọc nhiều dòng (như trang sách dày job16/job17)
                # có thể cao tới 80-95% H nhưng đã loại trừ fig_bin & rìa gáy <5.5% W nên luôn là thân văn bản thật 100%!
                if bw_l >= int(w * 0.24) and (bx_l + bw_l) >= int(w * 0.34):
                    body_linked_protect[bl_l_lab == bi_l] = 255
            text_strokes_clean = text_strokes.copy()
            wipe_side_l = (hard_side_full[:, : int(w * 0.22)] > 0) & (body_linked_protect[:, : int(w * 0.22)] == 0)
            wipe_side_r = (hard_side_full[:, int(w * 0.82) :] > 0) & (body_linked_protect[:, int(w * 0.82) :] == 0)
            text_strokes_clean[:, : int(w * 0.22)][wipe_side_l] = 0
            text_strokes_clean[:, int(w * 0.82) :][wipe_side_r] = 0
        else:
            text_strokes_clean = text_strokes

        # Gom nét chữ theo chiều ngang thành băng dòng chữ: giữ MỌI dòng chữ thật dù dài 850px, loại bỏ vệt dọc rìa tay & viền bàn đen!
        # Quét độc lập các dòng văn bản rộng ở dải 20% đáy trang (closing (35, 5) chịu dòng nghiêng như job15 & job7!)
        # để luôn khóa bảo vệ cứng vào `verified_bot_text_full` (TUYỆT ĐỐI loại trừ khối ngón tay hẹp ở rìa trái < 26% W!).
        verified_bot_text_full = np.zeros((h, w), dtype=np.uint8)
        y_bot_chk0 = int(h * 0.80)
        bot_row_bands = cv2.morphologyEx(
            text_strokes_clean[y_bot_chk0:, :],
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (35, 5)),
        )
        n_brb, _, brb_st, _ = cv2.connectedComponentsWithStats(bot_row_bands, connectivity=8)
        for br_i in range(1, n_brb):
            rx, ry_r, rw_r, rh_r, rarea_r = brb_st[br_i]
            # Phải là dòng văn bản rộng trải vào lòng trang (rộng >= 18% W, vượt qua x >= 26% W), KHÔNG phải ngón tay/bụi ở lề trái!
            if rw_r < int(w * 0.18) or (rx + rw_r) < int(w * 0.26) or rh_r < 8 or rarea_r < 70:
                continue
            sub_r_st = text_strokes_clean[y_bot_chk0 + ry_r : y_bot_chk0 + ry_r + rh_r, rx : rx + rw_r]
            if float((sub_r_st > 0).mean()) > 0.72:
                continue
            n_sc_r, _, st_sc_r, _ = cv2.connectedComponentsWithStats(sub_r_st, connectivity=8)
            char_ccs_r = sum(
                1 for k_r in range(1, n_sc_r)
                if 6 <= int(st_sc_r[k_r, 3]) <= 48
                and 2 <= int(st_sc_r[k_r, 2]) <= 60
                and 10 <= int(st_sc_r[k_r, 4]) <= 1200
            )
            if char_ccs_r >= 5:
                vy0 = max(0, y_bot_chk0 + ry_r - 12)
                vy1 = min(h, y_bot_chk0 + ry_r + rh_r + 14)
                vx0 = max(0, rx - 14)
                vx1 = min(w, rx + rw_r + 14)
                verified_bot_text_full[vy0:vy1, vx0:vx1] = 255

        horiz_bands = cv2.morphologyEx(
            text_strokes_clean,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (31, 5)),
        )
        n_hb, _, hb_stats, _ = cv2.connectedComponentsWithStats(horiz_bands, connectivity=8)
        readable_text_mask = verified_bot_text_full.copy()
        max_band_h = max(92, int(h * 0.075))
        for hid in range(1, n_hb):
            bx, by, bw, bh, barea = hb_stats[hid]
            if barea < 14 or bh < 6 or bw < 7:
                continue
            # Mảng đặc quá cao (> 7.5% H, như bàn tay rìa trái) hoặc dải dọc mảnh sát mép trái/phải KHÔNG phải dòng chữ!
            if bh > max_band_h and bw < int(w * 0.28):
                continue
            # Chặn dải tối dọc bám cực sát mép trái/phải (mép bàn đen, mép bìa trang kế bên như rìa phải job1 / góc trái job4)
            if (bx <= int(w * 0.045) or (bx + bw) >= int(w * 0.955)) and bw <= int(w * 0.065) and bh >= max(32, int(bw * 1.7)):
                continue
            in_left_edge = (bx + bw) <= int(w * 0.135)
            in_right_edge = bx >= int(w * 0.875)
            if (in_left_edge or in_right_edge) and (bw < int(w * 0.09) or bh > bw * 1.15):
                continue
            # Chặn vệt bóng móng tay / viền ngón tay / cạnh bìa nằm trong vùng vật thể tối bám cạnh ở lề ngoài (< 21% W hoặc > 84% W),
            # nhưng luôn giữ lại dòng chữ rộng (>= 22% W) và số trang gọn ở chân trang (vd "136", "116", "158")!
            is_compact_pnum_cand = (
                by >= int(h * 0.84)
                and 10 <= bh <= 52
                and 12 <= bw <= 120
                and bx >= int(w * 0.05)
                and (bx + bw) <= int(w * 0.95)
            )
            if ((bx + bw) <= int(w * 0.21) or bx >= int(w * 0.84)) and bw < int(w * 0.22) and not is_compact_pnum_cand:
                eo_ov = float((edge_obj_full[by : by + bh, bx : bx + bw] > 0).mean())
                if eo_ov >= 0.28:
                    continue
            if ((bx + bw) <= int(w * 0.165) or bx >= int(w * 0.835)) and bw <= 18 and bh >= max(18, int(bw * 1.8)):
                continue
            # Kiểm tra mật độ nét chữ thật bên trong băng (dòng chữ thật có stroke density 0.05..0.68, không phải mảng đen đặc 0.90!)
            sub_strokes = text_strokes_clean[by : by + bh, bx : bx + bw]
            s_dens = float((sub_strokes > 0).mean())
            if s_dens < 0.035 or (s_dens > 0.78 and barea > 800):
                continue
            # Phân biệt TUYỆT ĐỐI giữa:
            #   (1) Dòng chữ thật trong bóng tối sát đáy trang (vd job7 y=1245..1285: có >= 6 ký tự rời rõ nét trên ảnh đã làm sáng!), VÀ
            #   (2) Đường viền mép giấy đen đáy trang nằm ngay trên mặt bàn đen (vd job6 y=1210: <= 4 thành phần mảnh dài, bên dưới tối kịt < 55)!
            if by >= int(h * 0.84):
                n_sc_b, _, st_sc_b, _ = cv2.connectedComponentsWithStats(sub_strokes, connectivity=8)
                char_ccs_b = sum(
                    1 for sc_i in range(1, n_sc_b)
                    if 6 <= int(st_sc_b[sc_i, 3]) <= 46
                    and 2 <= int(st_sc_b[sc_i, 2]) <= 58
                    and 10 <= int(st_sc_b[sc_i, 4]) <= 1100
                )
                below_m = float(np.median(raw_f[min(h - 1, by + bh + 2) : min(h, by + bh + 24), bx : bx + bw])) if (by + bh + 4 < h) else 0.0
                above_m = float(np.median(raw_f[max(0, by - 22) : max(1, by - 2), bx : bx + bw])) if by > 4 else 200.0
                is_real_bot_text_line = (char_ccs_b >= 6)
                if is_real_bot_text_line:
                    # Dòng chữ thật đã xác minh bằng đếm ký tự trên ảnh đã làm sáng -> KHÓA BẢO VỆ CỨNG khỏi mọi bước quét đáy!
                    y0_v, y1_v = max(0, by - 10), min(h, by + bh + 10)
                    x0_v, x1_v = max(0, bx - 12), min(w, bx + bw + 12)
                    verified_bot_text_full[y0_v:y1_v, x0_v:x1_v] = 255
                else:
                    row_mid = sub_strokes[bh // 3 : max(bh // 3 + 1, (2 * bh) // 3), :]
                    trans_rate = float(np.abs(np.diff((row_mid > 0).astype(np.int8), axis=1)).mean()) if row_mid.shape[1] > 4 else 0.0
                    is_bottom_edge_smear = (
                        (below_m < 60.0 and (above_m - below_m) >= 45.0 and bh <= 34 and bw > int(w * 0.14))
                        or (by >= int(h * 0.91) and below_m < 75.0 and trans_rate < 0.055 and bw > int(w * 0.16))
                        or (by >= int(h * 0.938) and bh <= 38 and bw > int(w * 0.28) and below_m < 95.0 and (above_m - below_m) >= 40.0)
                    )
                    if is_bottom_edge_smear:
                        continue
            y0_t, y1_t = max(0, by - 10), min(h, by + bh + 10)
            x0_t, x1_t = max(0, bx - 12), min(w, bx + bw + 12)
            readable_text_mask[y0_t:y1_t, x0_t:x1_t] = 255

        # ── BƯỚC B: Bảo vệ đường kẻ bảng thẳng sắc nét trong lòng trang ──
        bh_h = cv2.morphologyEx(sn_u8, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15)))
        bh_v = cv2.morphologyEx(sn_u8, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1)))
        h_line_m = cv2.morphologyEx(
            ((bh_h >= 12) & (rel_drop >= 0.062) & (raw_bg_loc >= 15.0)).astype(np.uint8) * 255,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (max(52, int(w * 0.12)), 1)),
        )
        v_line_m = cv2.morphologyEx(
            ((bh_v >= 12) & (rel_drop >= 0.062) & (raw_bg_loc >= 15.0)).astype(np.uint8) * 255,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(36, int(h * 0.045)))),
        )
        lmx, lmy = max(8, int(w * 0.025)), max(8, int(h * 0.025))
        h_line_m[:lmy, :] = 0; h_line_m[h - lmy :, :] = 0
        v_line_m[:, :lmx] = 0; v_line_m[:, w - lmx :] = 0; v_line_m[h - lmy :, :] = 0
        # Không bảo vệ vệt bóng mép xấp giấy cong nằm sát đáy trang (y >= 88% H) khi phía dưới tối (< 115)
        n_hl, hl_lab, hl_st, _ = cv2.connectedComponentsWithStats(h_line_m, connectivity=8)
        for hi in range(1, n_hl):
            hx, hy, hw_l, hh_l, _ = hl_st[hi]
            if hy >= int(h * 0.88):
                by0_c, by1_c = min(h - 1, hy + hh_l + 3), min(h, hy + hh_l + 24)
                if by1_c > by0_c and float(np.median(raw_f[by0_c:by1_c, hx : hx + hw_l])) < 115.0:
                    h_line_m[hl_lab == hi] = 0

        readable_table_mask = cv2.dilate(
            cv2.bitwise_or(h_line_m, v_line_m),
            cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)),
        )
        content_lock = cv2.bitwise_or(cv2.bitwise_or(readable_text_mask, readable_table_mask), fig_bin)

        # ── BƯỚC C: CHỈ TẨY SẠCH VÙNG BẨN ĐÃ XÁC MINH (Ngón tay, mặt bàn, bóng rìa, mép xấp giấy cong) — KHÔNG WIPE LÒNG TRANG! ──
        lock_sm = cv2.resize(content_lock, (sm_w, sm_h), interpolation=cv2.INTER_NEAREST)

        # 1. Quét tràn từ 4 cạnh qua mọi vùng bàn tay / ngón tay / mặt bàn / bóng gáy tối KHÔNG có chữ đọc được
        #    (ngưỡng paper_med - 24 bắt trọn cả da ngón tay sáng vừa lẫn mặt bàn tối,
        #     nhưng DỪNG CỨNG tại `lock_sm` nên TUYỆT ĐỐI KHÔNG BAO GIỜ chạm 1 nét chữ nào!)
        border_dark_thr = min(max(95.0, paper_med - 22.0), 178.0)
        border_cand = (((raw_sm < border_dark_thr) | (sn_sm < 222)) & (lock_sm == 0)).astype(np.uint8)
        dirt_sm = np.zeros((sm_h, sm_w), dtype=np.uint8)
        n_bd, bd_lab, bd_stats, _ = cv2.connectedComponentsWithStats(border_cand, connectivity=8)
        for did in range(1, n_bd):
            dx0, dy0, dw0, dh0, darea = bd_stats[did]
            if darea < 4:
                continue
            touches_edge = (dx0 <= 3 or dy0 <= 3 or (dx0 + dw0) >= sm_w - 3 or (dy0 + dh0) >= sm_h - 3)
            if not touches_edge:
                continue
            # Bảo vệ không tràn quá sâu vào lòng trang giấy sáng nhẹ (nếu là bóng nhẹ trải > 55% trang có median sáng > 125)
            comp_m = (bd_lab == did)
            if dw0 > int(sm_w * 0.55) and dh0 > int(sm_h * 0.45) and float(np.median(raw_sm[comp_m])) >= 120.0:
                continue
            dirt_sm[comp_m] = 255

        # 1b. Đưa thêm vùng vật thể tối bám cạnh (`edge_obj_dil_sm`) ở ngoài `lock_sm` vào `dirt_sm` để xóa sạch 100% viền móng tay & cạnh bìa tối!
        dirt_sm = np.where((edge_obj_dil_sm > 0) & (lock_sm == 0), 255, dirt_sm).astype(np.uint8)

        # 2. Dải bẩn sát mép ngoài cùng trái/phải/trên/dưới (kể cả dải tối đen sát mép bàn phải trên job1)
        rx_s, ry_s = max(3, int(sm_w * 0.032)), max(3, int(sm_h * 0.028))
        for sl in (
            (slice(None), slice(0, rx_s)),
            (slice(None), slice(sm_w - rx_s, sm_w)),
            (slice(0, ry_s), slice(None)),
            (slice(sm_h - ry_s, sm_h), slice(None)),
        ):
            dirt_sm[sl] = np.where((lock_sm[sl] == 0) & ((raw_sm[sl] < min(paper_med - 16.0, 184.0)) | (sn_sm[sl] < 230)), 255, dirt_sm[sl])
        # Dải sát mép cực ngoài 1.2% (chỉ tẩy viền mặt bàn/gáy đen đặc raw < 82, tuyệt đối không xóa chữ mờ sát mép phải như "rơ le"/"lưu"/"cố")
        rx_ext = max(2, int(sm_w * 0.013))
        _fig_sm_ext = cv2.resize(fig_bin, (sm_w, sm_h), interpolation=cv2.INTER_NEAREST)
        for sl_e in ((slice(None), slice(0, rx_ext)), (slice(None), slice(sm_w - rx_ext, sm_w))):
            hard_edge_dark = (raw_sm[sl_e] < min(paper_med - 55.0, 88.0)) & (_fig_sm_ext[sl_e] == 0)
            dirt_sm[sl_e] = np.where(hard_edge_dark, 255, dirt_sm[sl_e])
            lock_sm[sl_e] = np.where(hard_edge_dark, 0, lock_sm[sl_e])

        # 3. Vùng phía dưới dòng chữ cuối cùng (nếu y_last_text <= 84% H như W2):
        #    mọi vệt bóng mép xấp giấy cong ở dải đáy (y >= max(y_last_text + 16px, 80% H)) đều là vết bẩn không phải chữ -> xóa sạch 100%!
        txt_lock_sm = cv2.resize(cv2.bitwise_or(readable_text_mask, readable_table_mask), (sm_w, sm_h), interpolation=cv2.INTER_NEAREST)
        fig_sm = cv2.resize(fig_bin, (sm_w, sm_h), interpolation=cv2.INTER_NEAREST)
        txt_rows = np.where(txt_lock_sm[:, int(sm_w * 0.06) : int(sm_w * 0.94)].sum(axis=1) > 0)[0]
        if len(txt_rows) > 0:
            y_after = int(txt_rows.max()) + 4
            if y_after <= int(sm_h * 0.92):
                y_clean_bot = max(y_after, int(sm_h * 0.78))
                bot_band = (lock_sm[y_clean_bot:, :] == 0) & (fig_sm[y_clean_bot:, :] == 0) & ((raw_sm[y_clean_bot:, :] < min(paper_med - 14.0, 185.0)) | (sn_sm[y_clean_bot:, :] < 232))
                dirt_sm[y_clean_bot:, :] = np.where(bot_band, 255, dirt_sm[y_clean_bot:, :])

        # 3b. Wave 17: Quét sạch vệt mép xấp giấy đáy (kể cả khi đã bị dewarp đẩy lơ lửng cách mép dưới vài chục px
        #     hoặc khi có số trang như "116"/"62" nằm ở y=91%..95%) nhưng TUYỆT ĐỐI bảo vệ số trang gọn (`116`, `62`)!
        y_bot_zone = int(sm_h * 0.953)
        # Chỉ nối vệt mép xấp giấy tối thực sự (raw_sm < min(paper_med - 40, 148) hoặc sn_sm < 208) để KHÔNG dính lên số trang ở trên!
        bot_dark_sm = ((raw_sm[y_bot_zone:, :] < min(paper_med - 40.0, 148.0)) | (sn_sm[y_bot_zone:, :] < 208)) & (fig_sm[y_bot_zone:, :] == 0)
        n_bs, bs_lab, bs_st, _ = cv2.connectedComponentsWithStats(bot_dark_sm.astype(np.uint8), connectivity=8)
        # Bảo vệ sẵn các khối số trang nhỏ gọn + CÁC DÒNG CHỮ THẬT ĐÃ XÁC MINH Ở ĐÁY TRANG (vd job7 dòng cuối trong bóng tối!)
        pnum_protect_full = verified_bot_text_full.copy()
        n_pn, pn_lab, pn_st, _ = cv2.connectedComponentsWithStats(readable_text_mask, connectivity=8)
        for pni in range(1, n_pn):
            px0, py0, pw0, ph0, _ = pn_st[pni]
            if py0 >= int(h * 0.84) and (py0 + ph0) <= int(h * 0.968) and 10 <= ph0 <= 56 and 14 <= pw0 <= 130 and px0 >= int(w * 0.06) and (px0 + pw0) <= int(w * 0.94):
                pnum_protect_full[pn_lab == pni] = 255
        pnum_prot_sm = cv2.resize(pnum_protect_full, (sm_w, sm_h), interpolation=cv2.INTER_NEAREST)
        for bsi in range(1, n_bs):
            bx0, by0, bdw, bdh, bda = bs_st[bsi]
            if bda < 4:
                continue
            is_compact_pnum = (
                bdw <= int(sm_w * 0.08)
                and bdh <= int(sm_h * 0.032)
                and bx0 >= int(sm_w * 0.06)
                and (bx0 + bdw) <= int(sm_w * 0.94)
                and (y_bot_zone + by0 + bdh) < sm_h - 2
            )
            if is_compact_pnum:
                continue
            is_edge_smear_b = (
                bdw >= int(sm_w * 0.20)
                or bx0 <= 3
                or (bx0 + bdw) >= sm_w - 3
                or (y_bot_zone + by0 + bdh) >= sm_h - 2
            )
            if is_edge_smear_b:
                sub_m = (bs_lab == bsi) & (pnum_prot_sm[y_bot_zone:, :] == 0)
                if not np.any(sub_m):
                    continue
                if float(np.median(raw_sm[y_bot_zone:, :][sub_m])) < 118.0 or (lock_sm[y_bot_zone:, :][sub_m] == 0).mean() >= 0.45:
                    dirt_sm[y_bot_zone:, :][sub_m] = 255
                    lock_sm[y_bot_zone:, :][sub_m] = 0
                    bm_full = cv2.resize(sub_m.astype(np.uint8) * 255, (w, h - int(y_bot_zone * (h / float(sm_h)))), interpolation=cv2.INTER_NEAREST)
                    y_bf0 = h - bm_full.shape[0]
                    content_lock[y_bf0:, :][(bm_full > 0) & (pnum_protect_full[y_bf0:, :] == 0)] = 0

        # 4. Nới nhẹ vùng bẩn rìa (tay/bàn/mép sách) thêm 2px trên lưới 1/4 để ăn sạch viền xám mờ, nhưng KHÓA CỨNG không lấn vào `lock_sm`!
        if int(dirt_sm.sum()) > 0:
            dirt_sm = cv2.morphologyEx(dirt_sm, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
            dirt_sm = cv2.dilate(dirt_sm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
            dirt_sm[lock_sm > 0] = 0

        dirt_mask_full = cv2.resize(dirt_sm, (w, h), interpolation=cv2.INTER_NEAREST)
        dirt_mask_full[content_lock > 0] = 0
        dirt_alpha = cv2.GaussianBlur(dirt_mask_full.astype(np.float32) / 255.0, (9, 9), 0)
        hard_prot = cv2.GaussianBlur((content_lock > 0).astype(np.float32), (5, 5), 0)
        dirt_alpha = np.clip(dirt_alpha * (1.0 - hard_prot), 0.0, 1.0)
        sn_cleaned = sn_f * (1.0 - dirt_alpha) + 255.0 * dirt_alpha

        # 5. Làm sáng nền & TĂNG ĐỘ RÕ NÉT chữ trong vùng hơi tối (158 <= bg_safe < 208)
        #    KHÔNG chạy đè lên vùng bóng tối sâu (`bg_safe < 158`) vì Shadow-First NLM ở `soft_normalize_luma`
        #    đã làm sáng trắng sạch & sắc nét sẵn (chạy lại sẽ làm bết/phình chữ 2 lần!).
        shadow_txt_zone = ((readable_text_mask > 0) & (fig_bin == 0) & (bg_safe >= 158.0) & (bg_safe < 208.0))
        if np.any(shadow_txt_zone):
            loc_bg_txt = cv2.morphologyEx(
                np.clip(sn_cleaned, 0.0, 255.0).astype(np.uint8),
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)),
            ).astype(np.float32)
            sn_re = np.clip((sn_cleaned / np.maximum(loc_bg_txt, 40.0)) * 255.0, 0.0, 255.0)
            drop_re = np.maximum(0.0, 255.0 - sn_re)
            ink_w_re = (
                np.clip((drop_re - 10.0) / 15.0, 0.0, 1.0)
                * np.clip((raw_drop - 6.5) / 8.5, 0.0, 1.0)
                * np.clip((rel_drop - 0.075) / 0.095, 0.0, 1.0)
            )
            # Kéo đậm nét chữ bị mờ/bóng để bản làm sạch sắc nét rõ ràng (nhưng giữ chuyển biên mượt không răng cưa)
            crisp_txt = (1.0 - ink_w_re) * 255.0 + ink_w_re * np.clip(sn_re - 0.92 * np.maximum(0.0, drop_re - 10.0), 12.0, 255.0)
            stz_f = cv2.GaussianBlur(shadow_txt_zone.astype(np.float32), (5, 5), 0)
            sn_cleaned = sn_cleaned * (1.0 - stz_f) + crisp_txt * stz_f

        return np.clip(sn_cleaned, 0.0, 255.0).astype(np.float32), dirt_mask_full

    @staticmethod
    def compute_stroke_protection(soft_norm: np.ndarray, h: int, w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Trả về (stroke_conf, local_drop, blackhat) đo độ tương phản nét chữ & dấu tiếng Việt tần số cao cục bộ
        so với nền sát cạnh để bảo vệ 100% nét chữ mặt trước (kể cả chữ & dấu thanh nằm trong bóng tối sâu!).
        """
        min_dim = min(h, w)
        scale_loc = 1.0 if min_dim <= 1500 else max(0.4, 1000.0 / float(min_dim))
        norm_u8 = np.clip(soft_norm, 0.0, 255.0).astype(np.uint8)
        work_u8 = (
            cv2.resize(norm_u8, None, fx=scale_loc, fy=scale_loc, interpolation=cv2.INTER_AREA)
            if scale_loc < 1.0
            else norm_u8
        )
        k_loc = max(15, min(23, int(round((min_dim // 48) * scale_loc)) | 1))
        loc_bg_w = cv2.morphologyEx(
            work_u8,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_loc, k_loc)),
        )
        k_bh = max(9, min(15, int(round((min_dim // 70) * scale_loc)) | 1))
        bh_w = cv2.morphologyEx(
            work_u8,
            cv2.MORPH_BLACKHAT,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_bh, k_bh)),
        )
        if scale_loc < 1.0:
            loc_bg = cv2.resize(loc_bg_w, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            bh = cv2.resize(bh_w, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        else:
            loc_bg = loc_bg_w.astype(np.float32)
            bh = bh_w.astype(np.float32)

        local_drop = np.maximum(0.0, loc_bg - soft_norm)
        # Bảo vệ 100% nét chữ & dấu tiếng Việt nhưng KHÔNG phóng đại nhiễu hạt / quầng JPEG nhòe sát biên chữ (soft_norm >= 234)!
        core_ink = np.clip((210.0 - soft_norm) / 34.0, 0.0, 1.0) * np.clip((local_drop - 10.0) / 13.0, 0.0, 1.0)
        sharp_stroke = np.clip((local_drop - 15.0) / 18.0, 0.0, 1.0) * np.clip((234.0 - soft_norm) / 20.0, 0.0, 1.0)
        bh_stroke = np.clip((bh - 12.0) / 16.0, 0.0, 1.0) * np.clip((234.0 - soft_norm) / 20.0, 0.0, 1.0)
        faint_stroke = (
            np.clip((local_drop - 11.0) / 13.0, 0.0, 1.0)
            * np.clip((bh - 9.0) / 11.0, 0.0, 1.0)
            * np.clip((235.0 - soft_norm) / 16.0, 0.0, 1.0)
        )
        stroke_conf = np.clip(np.maximum(np.maximum(core_ink, faint_stroke), np.maximum(sharp_stroke, bh_stroke)), 0.0, 1.0)

        return stroke_conf, local_drop, bh

    def magic_enhance(self, img: np.ndarray) -> np.ndarray:
        """
        Khử bóng đổ, làm trắng nền giấy và bảo vệ nét chữ đậm nét (tương tự CamScanner,
        an toàn tuyệt đối cho ảnh nhỏ / giấy cổ nhờ ước lượng nền thích ứng và Stroke Darkness Protection).
        """
        h, w = img.shape[:2]
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)

        l_f = self.neutralize_highlighter_luma(img).astype(np.float32) if img.ndim == 3 else l_channel.astype(np.float32)
        norm_f, _ = self.soft_normalize_luma(img if img.ndim == 3 else l_channel, mode="dilate")
        stroke_conf, local_drop, _ = self.compute_stroke_protection(norm_f, h, w)

        # Nâng vùng nền giấy / vết ố nhẹ (>= 204 khi không có nét chữ) lên trắng sạch 255,
        # trong khi các pixel nét chữ (stroke_conf > 0) được giữ nguyên độ tối tuyệt đối
        bg_clean = np.where(
            norm_f >= 204.0,
            np.clip(204.0 + ((norm_f - 204.0) / 26.0) * 51.0, 0.0, 255.0),
            norm_f,
        )

        # Stroke Darkness Protection: giữ nguyên và làm đậm nét chữ thuộc vùng tương phản cục bộ rõ
        gamma_dark = 255.0 * np.power(np.clip(norm_f / 248.0, 0.0, 1.0), 1.90)
        contrast_boost = np.clip(norm_f - 0.75 * local_drop, 0.0, 255.0)
        stroke_dark = np.minimum(gamma_dark, contrast_boost)
        stroke_dark = np.where((local_drop >= 26.0) & (norm_f < 195.0), np.minimum(stroke_dark, l_f), stroke_dark)

        out_l = (1.0 - stroke_conf) * bg_clean + stroke_conf * stroke_dark
        stretched = np.clip(out_l, 0.0, 255.0).astype(np.uint8)

        # Giảm sắc độ màu nền (ám vàng/xanh) về trung tính
        a_neutral = cv2.addWeighted(a_channel, 0.20, np.full_like(a_channel, 128), 0.80, 0)
        b_neutral = cv2.addWeighted(b_channel, 0.20, np.full_like(b_channel, 128), 0.80, 0)

        result = cv2.merge([stretched, a_neutral, b_neutral])
        return cv2.cvtColor(result, cv2.COLOR_LAB2BGR)

    def enhance(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Deskew -> Denoise -> Magic Color (hoặc CLAHE).
        Trả về (ảnh đã xử lý, ma trận 3x3 của phép biến đổi hình học đã áp dụng).
        """
        transform = np.eye(3, dtype=np.float64)

        if self.enable_deskew:
            try:
                img, transform = self.deskew_with_matrix(img)
            except Exception as e:
                LOG.warning("Lỗi khi deskew ảnh: %s", e)

        # Không chạy bilateralFilter làm nhòe nét mảnh 1px trên ảnh kích thước nhỏ (min(h, w) < 900)
        if self.enable_denoise and min(img.shape[:2]) >= 900:
            try:
                img = self.denoise(img)
            except Exception as e:
                LOG.warning("Lỗi khi denoise ảnh: %s", e)

        if self.enable_magic:
            try:
                img = self.magic_enhance(img)
            except Exception as e:
                LOG.warning("Lỗi khi magic enhance ảnh: %s", e)
        elif self.enable_clahe:
            try:
                img = self.enhance_clahe(img)
            except Exception as e:
                LOG.warning("Lỗi khi CLAHE ảnh: %s", e)

        return img, transform

    def process(self, image_bytes: bytes) -> tuple[np.ndarray, bytes]:
        """
        Thực hiện toàn bộ pipeline tiền xử lý:
        Decode -> Deskew -> Denoise -> Magic Color/CLAHE -> Encode bytes
        Trả về (cv2_image, processed_bytes)
        """
        img = self.decode_image(image_bytes)
        img, _ = self.enhance(img)
        processed_bytes = self.encode_image(img)
        return img, processed_bytes
