# Hướng dẫn biên dịch tài liệu

Thư mục này có **hai tài liệu LaTeX** dùng chung `preamble.tex`:

- `Bao_cao_ky_thuat_Web_demo.tex` → `Bao_cao_ky_thuat_Web_demo.pdf` — **báo cáo kỹ thuật của web demo**: toàn bộ nội dung học thuật và kỹ thuật
  (giới thiệu, sơ đồ luồng, hướng dẫn từng trang, câu hỏi thường gặp + giới hạn, phụ lục thuật ngữ).
- `Huong_dan_su_dung_web.tex` → `Huong_dan_su_dung_web.pdf` — **tài liệu hướng dẫn sử dụng gọn**: chỉ "mở trang →
  bấm vào đâu → thấy gì", không có chi tiết kỹ thuật nội bộ (checksum, tên gói mô hình, engine, bảng kết quả).

Cả hai viết bằng LaTeX, biên dịch bằng **XeLaTeX** (để hiển thị đúng dấu tiếng Việt với `polyglossia`), font
**Times New Roman** trong `/usr/share/fonts/msttcore/`.

```bash
cd docs/huong_dan
rm -f *.aux *.log *.toc *.lof *.lot *.out
for f in Bao_cao_ky_thuat_Web_demo Huong_dan_su_dung_web; do
  xelatex -interaction=nonstopmode -halt-on-error $f.tex   # lần 1: dựng mục lục, danh mục hình/bảng
  xelatex -interaction=nonstopmode -halt-on-error $f.tex   # lần 2: điền đúng số trang
done
```

Chạy **hai lần** là bắt buộc: lần đầu `\tableofcontents`, `\listoffigures`, `\listoftables`
chưa có số trang; lần hai mới resolve hết (kể cả số hiệu hình/bảng trong tham chiếu `\ref`).

Kiểm tra sau khi biên dịch:

```bash
for f in Bao_cao_ky_thuat_Web_demo Huong_dan_su_dung_web; do
  echo -n "$f lỗi/glyph: "; grep -cE "^! |Missing character" $f.log
done   # cả hai phải bằng 0
```

## Cấu trúc hình thức

- `preamble.tex` (dùng chung): `\documentclass`, font Times New Roman (`fontspec` + `polyglossia`), macro
  `\shot`/`\shotlegend`/`\caution`/`\note`, bìa `\makecover{...}`, tên mục tiếng Việt `\vietnamesenames`.
  Hai tệp gốc chỉ cần `\input{preamble.tex}` và chọn `\makecover{BÁO CÁO NGHIÊN CỨU KHOA HỌC}` hoặc
  `\makecover{TÀI LIỆU HƯỚNG DẪN SỬ DỤNG}`.
- Bìa theo mẫu báo cáo nhà trường: TRƯỜNG ĐẠI HỌC NGOẠI THƯƠNG / TRƯỜNG CÔNG NGHỆ VÀ KHOA HỌC ỨNG DỤNG, loại tài liệu,
  tên đề tài, sản phẩm, nhóm, chương trình We, i-Tech Innovators, giảng viên hướng dẫn, logo FTU, bảng
  STT/Họ và tên/MSSV, "Hà Nội, tháng 12 năm 2026". Bìa nằm gọn trong trang 1.
- Trang thứ hai trở đi: `MỤC LỤC` → `DANH MỤC HÌNH` → `DANH MỤC BẢNG` (đánh số La Mã), sau đó nội dung đánh số
  Ả Rập từ 1.
- Tên mục tiếng Việt được đặt lại **sau** `\begin{document}` (macro `\vietnamesenames`) vì `polyglossia` ghi đè tên
  mặc định ngay khi bắt đầu tài liệu.
- Phụ lục thuật ngữ của báo cáo bắt đầu bằng `\clearpage` để tiêu đề và bảng luôn đi cùng một trang.

## Ảnh minh hoạ: quy tắc ghép `\shot` + `\shotlegend`

Mỗi hình là một lệnh `\shot` đi liền với **đúng một** lệnh `\shotlegend`:

```latex
\shot{overview}{Trang Tổng quan thị trường với menu nhóm kết quả nghiên cứu}
\shotlegend{(1) menu nhóm ``Kết quả nghiên cứu (cho hội đồng)''.}
```

- Đối số 1 (tuỳ chọn) là tỉ lệ rộng, mặc định `0.9`; ảnh bị giới hạn thêm bởi
  `height=0.52\textheight` nên ảnh dọc 1200×1700 luôn do chiều cao quyết định.
- Đối số 2 là **tên tệp trong `img/`** (không có `.png`), đồng thời là nhãn `fig:<tên tệp>`.
- Đối số 3 là **caption** in dưới hình và là dòng trong `DANH MỤC HÌNH`.
- `\shotlegend{...}` in dòng "Khoanh đỏ: ..." ngay dưới ảnh rồi mới đóng hình bằng
  `\caption` + `\label` + `\end{figure}`. Vì vậy **không được xoá** `\shotlegend` sau `\shot`;
  hình không có khoanh đỏ thì dùng `\shotlegend{}` (xem mục "Về mô hình").
- Hình dùng `\begin{figure}[H]` (gói `float`) để ảnh không trôi khỏi mục của nó.

### Thay 11 ảnh chụp mới

Cả hai tài liệu cùng đọc 11 tệp trong `img/` (`overview.png`, `trade.png`, `market.png`, `forecast.png`,
`multih.png`, `signals.png`, `perf.png`, `strategy.png`, `model.png`, `module6.png`, `upload.png`).
Chỉ cần ghi đè 11 tệp PNG cùng tên rồi biên dịch lại **cả hai** PDF. Caption, nhãn và danh mục hình giữ nguyên,
không phải sửa `.tex`. Nếu muốn sửa câu caption thì sửa đối số thứ ba của `\shot` trong từng tệp; nếu số khoanh đỏ
đổi thì sửa đối số của `\shotlegend` cho khớp.

## Yêu cầu môi trường

- TeX Live có `xelatex`, `fontspec`, `polyglossia`, `tikz`, `tcolorbox`, `booktabs`, `caption`, `float`, `needspace`.
- Font **Times New Roman** (Regular/Bold/Italic/BoldItalic) tại `/usr/share/fonts/msttcore/`
  (`times.ttf`, `timesbd.ttf`, `timesi.ttf`, `timesbi.ttf`). Trên macOS/Windows, sửa dòng `Path=...` trong
  `preamble.tex` cho đúng vị trí font hoặc bỏ `Path` để dùng tên font hệ thống.
- Logo bìa: `img/logo_ftu.png` (chỉ đọc, không sửa).

## Ảnh minh hoạ được đo toạ độ

`img/*.png` là ảnh chụp từng trang của website, đã vẽ **khoanh tròn và mũi tên đỏ** đúng phần tử cần thao tác.
Toạ độ lấy từ `getBoundingClientRect()` của chính ứng dụng khi cửa sổ app rộng 1200 px, nên không phải ước lượng
bằng mắt. Khi giao diện thay đổi bố cục, cần chụp lại ảnh và cập nhật toạ độ.

## Ký tự đặc biệt

Trong `.tex` các ký tự khó (→, ★, ≥) được viết bằng lệnh LaTeX (`$\rightarrow$`, `$\star$`, `$\geq$`) để PDF không bị
mất chữ. Kiểm tra nhanh sau khi biên dịch:

```bash
grep -cE "^! |Missing character" Bao_cao_ky_thuat_Web_demo.log Huong_dan_su_dung_web.log   # phải bằng 0
```
