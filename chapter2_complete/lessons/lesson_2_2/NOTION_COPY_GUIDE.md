# Hướng dẫn copy Lesson 2.2 vào Notion

## Cách 1: Copy-Paste trực tiếp (Khuyến nghị)

1. **Mở file HTML trong browser:**
   ```bash
   # Linux
   xdg-open lesson_2_2_notion_ready.html
   
   # macOS
   open lesson_2_2_notion_ready.html
   
   # Windows
   start lesson_2_2_notion_ready.html
   ```

2. **Select All (Ctrl+A / Cmd+A)**

3. **Copy (Ctrl+C / Cmd+C)**

4. **Paste vào Notion (Ctrl+V / Cmd+V)**

Notion sẽ tự động convert:
- ✅ Headings (H1, H2, H3)
- ✅ Tables
- ✅ Code blocks
- ✅ Lists (ordered/unordered)
- ✅ Bold/Italic
- ✅ Images (nếu file PNG tồn tại)
- ✅ Math (KaTeX render sẵn)
- ⚠️ Interactive elements → hiển thị như static content

## Cách 2: Import Markdown

Nếu muốn clean hơn, dùng file markdown gốc:
1. Copy nội dung từ bài markdown ban đầu
2. Paste vào Notion
3. Notion sẽ auto-format

## Lưu ý

### Images
- HTML tham chiếu images qua relative path: `../../outputs/02_*.png`
- Khi copy vào Notion, images sẽ được embed tự động
- Đảm bảo các file PNG tồn tại trong `chapter2_complete/outputs/`

### Interactive Elements
- Histogram Explorer có JS interactive
- Khi copy vào Notion, chỉ hiển thị static version
- Để xem interactive, mở HTML trong browser

### Math
- Math render bằng KaTeX (pre-rendered thành HTML)
- Notion sẽ giữ format khi paste
- Nếu muốn Notion native math, dùng `$$...$$` blocks

## Kiểm tra sau khi paste

- [ ] Headings hiển thị đúng cấp
- [ ] Tables có format đẹp
- [ ] Code blocks có syntax highlighting
- [ ] Images hiển thị
- [ ] Math formulas render đúng
- [ ] Callout boxes có màu sắc

## Troubleshooting

### Images không hiển thị?
→ Đảm bảo đã copy từ browser (không phải từ source code)
→ Kiểm tra file PNG tồn tại: `ls ../../outputs/02_*.png`

### Math không render?
→ Thử copy từng section một
→ Hoặc dùng Notion native math: `/math` rồi paste LaTeX

### Format bị lỗi?
→ Paste vào Notion như "Plain Text" trước
→ Sau đó format lại bằng Notion blocks
