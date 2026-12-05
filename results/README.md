# results

Đầu ra đầy đủ của từng lần chạy chính thức (không đưa lên git; bảng tóm tắt nằm ở `reports/ket_qua/`).

```
results/
└── eX/
    ├── TEST_LOCK.json            # khóa: Test của eX đã chạy với thiết kế nào
    └── run_<dấu vân tay>/        # lần chạy thật: cấu hình, nhật ký, dự báo từng nến, bảng kết quả, kết luận
```

Cùng thiết kế thì cùng thư mục, nên chạy lại sau khi bị ngắt sẽ chạy tiếp, không làm lại từ đầu.
Chạy thử (`--quick`) tạo `quick_<dấu vân tay>/`, không dùng cho báo cáo.
