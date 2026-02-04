from PIL import Image
import pytesseract

# 讀取圖像
image_path = "text.tif"  # 填入實際的圖片路徑
image = Image.open(image_path)

# 進行 OCR
extracted_text = pytesseract.image_to_string(image, config='--psm 6')

# 清理提取的文字，過濾掉過短的行
cleaned_text = "\n".join([line for line in extracted_text.split("\n") if len(line.strip()) > 2])

# 輸出到文件
output_file = "output_text.txt"
with open(output_file, "w", encoding="utf-8") as file:
    file.write(cleaned_text)

print("文本提取完成，已保存至:", output_file)