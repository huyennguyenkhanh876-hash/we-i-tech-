# Hướng dẫn biên dịch tài liệu

Tài liệu được viết bằng LaTeX (XeLaTeX để hiển thị đúng dấu tiếng Việt), sau đó mới sinh PDF.

```bash
cd docs/huong_dan
rm -f *.aux *.log *.toc *.lof *.lot *.out
xelatex -interaction=nonstopmode Huong_dan_su_dung_web.tex   # lần 1: dựng mục lục, danh mục hình/bảng
xelatex -interaction=nonstopmode Huong_dan_su_dung_web.tex   # lần 2: điền đúng số trang
```

Chạy **hai lần** là bắt buộc: lần đầu `\tableofcontents`, `\listoffigures`, `\listoftables`
chưa có số trang; lần hai mới resolve hết (kể cả số hiệu hình/bảng trong tham chiếu `\ref`).

Kết quả: `Huong_dan_su_dung_web.pdf` (A4, 16 trang: bìa + mục lục/danh mục hình/bảng + 13 trang nội dung).

## Cấu trúc hình thức

- Bìa theo bố cục văn bản học thuật (Bộ GD&ĐT, trường, logo FTU, khoa, tên tài liệu, đề tài,
  nhóm, giảng viên hướng dẫn, thành viên, địa chỉ web, nơi và năm). Bìa nằm gọn trong trang 1.
- Trang thứ hai trở đi: `MỤC LỤC` → `DANH MỤC HÌNH` → `DANH MỤC BẢNG` (đánh số La Mã i, ii),
  sau đó nội dung đánh số Ả Rập từ 1.
- Ba tên mục này được đặt lại **sau** `\begin{document}` vì `polyglossia` ghi đè tên mặc định
  ngay khi bắt đầu tài liệu. Đừng chuyển các lệnh `\renewcommand{\contentsname}` lên preamble.

## Ảnh minh hoạ: quy tắc ghép `\shot` + `\shotlegend`

Mỗi hình là một lệnh `\shot` đi liền với **đúng một** lệnh `\shotlegend`:

```latex
\shot{overview}{Trang Tổng quan thị trường với menu nhóm kết quả nghiên cứu}
\shotlegend{(1) menu nhóm ``Kết quả nghiên cứu (cho hội đồng)''.}
```

- Đối số 1 (tuỳ chọn) là tỉ lệ rộng, mặc định `0.9`; ảnh bị giới hạn thêm bởi
  `height=0.42\textheight` nên ảnh dọc 1200×1700 luôn do chiều cao quyết định.
- Đối số 2 là **tên tệp trong `img/`** (không có `.png`), đồng thời là nhãn `fig:<tên tệp>`.
- Đối số 3 là **caption** in dưới hình và là dòng trong `DANH MỤC HÌNH`.
- `\shotlegend{...}` in dòng "Khoanh đỏ: ..." ngay dưới ảnh rồi mới đóng hình bằng
  `\caption` + `\label` + `\end{figure}`. Vì vậy **không được xoá** `\shotlegend` sau `\shot`;
  hình không có khoanh đỏ thì dùng `\shotlegend{}` (xem mục "Về mô hình").
- Hình dùng `\begin{figure}[H]` (gói `float`) để ảnh không trôi khỏi mục của nó.

### Thay 11 ảnh chụp mới

Chỉ cần ghi đè 11 tệp PNG cùng tên trong `img/` (`overview.png`, `trade.png`, `market.png`,
`forecast.png`, `multih.png`, `signals.png`, `perf.png`, `strategy.png`, `model.png`,
`module6.png`, `upload.png`). Caption, nhãn và danh mục hình giữ nguyên, không phải sửa `.tex`.
Nếu muốn sửa câu caption thì sửa đối số thứ ba của `\shot`; nếu số khoanh đỏ đổi thì sửa
đối số của `\shotlegend` cho khớp.

## Yêu cầu môi trường

- TeX Live có `xelatex`, `fontspec`, `polyglossia`, `tikz`, `tcolorbox`, `booktabs`, `caption`, `float`.
- Font **Noto Sans** (Regular/Bold/Italic) — đường dẫn đang dùng: `/usr/share/fonts/google-noto/`.
  Trên macOS/Windows, sửa dòng `Path=...` trong tệp `.tex` hoặc cài Noto Sans và bỏ tham số `Path`.
- Logo bìa: `img/logo_ftu.png` (chỉ đọc, không sửa).

## Ảnh minh hoạ được đo toạ độ

`img/*.png` là ảnh chụp từng trang của website, đã vẽ **khoanh tròn và mũi tên đỏ** đúng phần tử cần thao tác.
Toạ độ lấy từ `getBoundingClientRect()` của chính ứng dụng khi cửa sổ app rộng 1200 px, nên không phải ước lượng
bằng mắt. Khi giao diện thay đổi bố cục, cần chụp lại ảnh và cập nhật toạ độ.

## Ký tự đặc biệt

Font Noto Sans thiếu một số glyph (→, ★, ≥). Trong `.tex` các ký tự này đã được thay bằng lệnh LaTeX
(`$\rightarrow$`, `$\star$`, `$\geq$`) để PDF không bị mất chữ. Sau khi biên dịch, kiểm tra nhanh:

```bash
grep -cE "^! |Missing character" Huong_dan_su_dung_web.log   # phải bằng 0
```
