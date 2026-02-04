from ultralytics import YOLO
import cv2
import os

# 載入訓練好的 YOLO 模型
model = YOLO("yolov8l.pt")

# 定義影片檔案路徑
source = "new_input3/car_dog_V3.mp4"

# 開啟影片檔案
cap = cv2.VideoCapture(source)

# 取得影片的基本參數
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

# 定義輸出影片的路徑
output_directory = "new_output"
os.makedirs(output_directory, exist_ok=True)
output_path = os.path.join(output_directory, "output_video.mp4")

fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 使用 MP4V 編碼
out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

target_class_ids = [2, 16]  

colors = {
    2: (0, 255, 0),  
    16: (0, 0, 255)  
}

confidence_threshold = 0.01  

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, iou=0.01)

    boxes = results[0].boxes
    
    car_count = 0
    dog_count = 0

    for box in boxes:
        class_id = int(box.cls[0].cpu().numpy())
        confidence = box.conf[0].cpu().numpy()  # 信心值

        if class_id in target_class_ids and confidence >= confidence_threshold:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy() 

            label_text = f"car: {confidence:.2f}" if class_id == 2 else f"dog: {confidence:.2f}"
            color = colors[class_id]

            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.putText(frame, label_text, (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            if class_id == 2:
                car_count += 1
            elif class_id == 16:
                dog_count += 1

    cv2.putText(frame, "312512068", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    cv2.putText(frame, f"car: {car_count}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    cv2.putText(frame, f"dog: {dog_count}", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    out.write(frame)

    cv2.imshow('YOLO Object Detection', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

print(f"Processed video saved to: {output_path}")