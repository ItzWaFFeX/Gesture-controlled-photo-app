import cv2, time, numpy as np
import mediapipe as mp

H = mp.solutions.hands
TIP = H.HandLandmark

ids = {
    "index" : TIP.INDEX_FINGER_TIP,
    "ring" : TIP.RING_FINGER_TIP,
    "pinky" : TIP.PINKY_TIP
}

hands = H.Hands(max_num_hands= 1, min_detection_confidence = 0.7, min_tracking_confidence = 0.7)
draw = mp.solutions.drawing_utils

filters = {
    "index" : "RED",
    "ring" : "GREEN",
    "pinky" : "BLUE"
}

cur = "RED" #current filter
DEB = 0.6 #Debounce time(time between filter change)
la = 0 #last action time

def apply(img, t):
    b,g,r = cv2.split(img)
    if t == "RED":
        return cv2.merge([b * 0, g * 0, r])
    if t == "GREEN":
        return cv2.merge([b * 0, g, r * 0])
    if t == "BLUE":
        return cv2.merge([b, g * 0, r * 0])
    return img

cap = cv2.VideoCapture(0) #web
if not cap.isOpened():
    print("Error: Could not access the webcam")
    exit()

cv2.namedWindow("Gesture Controlled PhotoAPP", cv2.WINDOW_NORMAL)


while True:
    ret, img = cap.read()
    if not ret:
        break

    img = cv2.flip(img, 1)
    h,w = img.shape[:2]

while True:
    ret, img = cap.read()
    if not ret:
        break

    img = cv2.flip(img, 1)
    h,w = img.shape[:2]

    res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    now = time.now()

    if res.multi_hand_landmarks:
        hand = res.multi_hand_landmarks[0]
        draw.draw_landmarks(img, hand, H.HAND_CONNECTIONS)

        lm = hand.landmark

        for finger, color in filter.items():
            tip = ids[finger]
            pip = tip - 2

            if lm[tip].y < lm[pip].y and now - la > DEB:
                cur = color
                la = now
                print("Filter:", cur)
                break

    out = apply(img, cur)
    cv2.imshow("Gesture Controlled Photo APP", out)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()