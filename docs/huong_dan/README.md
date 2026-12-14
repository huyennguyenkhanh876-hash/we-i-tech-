# Hướng dẫn biên dịch tài liệu

Tài liệu được viết bằng LaTeX (XeLaTeX để hiển thị đúng dấu tiếng Việt), sau đó mới sinh PDF.

```bash
cd docs/huong_dan
xelatex -interaction=nonstopmode Huong_dan_su_dung_web.tex   # lần 1: dựng mục lục
xelatex -interaction=nonstopmode Huong_dan_su_dung_web.tex   # lần 2: mục lục đúng số trang
```

Kết quả: `Huong_dan_su_dung_web.pdf` (A4, 17 trang).

## Yêu cầu môi trường

- TeX Live có `xelatex`, `fontspec`, `polyglossia`, `tikz`, `tcolorbox`, `booktabs`.
- Font **Noto Sans** (Regular/Bold/Italic) — đường dẫn đang dùng: `/usr/share/fonts/google-noto/`.
  Trên macOS/Windows, sửa dòng `Path=...` trong tệp `.tex` hoặc cài Noto Sans và bỏ tham số `Path`.

## Ảnh minh hoạ

`img/*.png` là ảnh chụp từng trang của website, đã vẽ **khoanh tròn và mũi tên đỏ** đúng phần tử cần thao tác.
Toạ độ lấy từ `getBoundingClientRect()` của chính ứng dụng khi cửa sổ app rộng 1200 px, nên không phải ước lượng
bằng mắt. Khi giao diện thay đổi bố cục, cần chụp lại ảnh và cập nhật toạ độ.

## Ký tự đặc biệt

Font Noto Sans thiếu một số glyph (→, ★, ≥). Trong `.tex` các ký tự này đã được thay bằng lệnh LaTeX
(`$\rightarrow$`, `$\star$`, `$\geq$`) để PDF không bị mất chữ.
