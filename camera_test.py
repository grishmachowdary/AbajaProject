import cv2

cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)  # try 1,2,3

while True:
    ret, frame = cap.read()

    if not ret:
        print("Frame not received")
        break

    print("Frame shape:", frame.shape)  # DEBUG

    cv2.imshow("Camera Test", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()