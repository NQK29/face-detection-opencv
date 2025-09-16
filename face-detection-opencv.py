import cv2
import time

# Load ảnh vào bằng OpenCV
image = cv2.imread('D:\python\PTPM/1.jpg')

# Tạo một bộ phân lớp Haar Cascade để nhận dạng khuôn mặt
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Chuyển ảnh thành ảnh xám vì Haar Cascades yêu cầu ảnh xám
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Phát hiện khuôn mặt trong ảnh
faces = face_cascade.detectMultiScale(gray_image, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

# Vẽ hộp bao xung quanh các khuôn mặt phát hiện được
for (x, y, w, h) in faces:
    cv2.rectangle(image, (x, y), (x+w, y+h), (255, 0, 0), 2)

# Hiển thị ảnh kết quả
cv2.imwrite('D:/python/PTPM/Face Detection.jpg', image)
time.sleep(1)
