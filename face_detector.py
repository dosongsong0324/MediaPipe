import cv2
import mediapipe as mp

# =========================================
# 🧩 Mediapipe 얼굴 감지 초기화
# =========================================
mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils

face_detection = mp_face_detection.FaceDetection(
    model_selection=0,             # 0: 일반 모드 (멀리 있는 얼굴), 1: 근거리 얼굴에 최적화
    min_detection_confidence=0.5  # 탐지 신뢰도
)

# =========================================
# 📸 카메라 연결
# =========================================
cap = cv2.VideoCapture(0)  # 기본 카메라 사용

print("📷 카메라 스트림 시작 — ESC를 눌러 종료합니다.")

while cap.isOpened():
    success, image = cap.read()
    if not success:
        print("⚠️ 프레임을 읽지 못했습니다. 카메라 연결을 확인하세요.")
        break

    # 좌우 반전 (셀카 뷰)
    image = cv2.flip(image, 1)

    # BGR → RGB 변환
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # 얼굴 검출 수행
    results = face_detection.process(image_rgb)

    # 얼굴 위치 표시
    if results.detections:
        for detection in results.detections:
            mp_drawing.draw_detection(image, detection)

    # 화면 표시
    cv2.imshow('😀 MediaPipe Face Detector', image)

    # ESC 키로 종료
    if cv2.waitKey(5) & 0xFF == 27:
        print("👋 종료합니다.")
        break

# =========================================
# 🔚 종료 처리
# =========================================
cap.release()
cv2.destroyAllWindows()
