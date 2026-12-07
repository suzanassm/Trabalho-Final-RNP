import cv2
import mediapipe as mp
import numpy as np

BaseOptions = mp.tasks.BaseOptions
HolisticLandmarker = mp.tasks.vision.HolisticLandmarker
HolisticLandmarkerOptions = mp.tasks.vision.HolisticLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

MODEL_PATH = "/mediapipe/holistic_landmarker.task"

def extract_keypoints(result):
    """transforma 1 frame em 1 vetor"""

    def flat(landmarks, n_points, n_dims=3):
        """recebe os pontos de uma parte do corpo e devolve [x1,y1,z1,x2,y2,z2,...].
        se a parte não apareceu no frame, devolve zeros do mesmo tamanho, pro vetor ter sempre a mesma dimensão.
        """
        arr = np.zeros((n_points, n_dims), dtype=np.float32)
        if landmarks:
            for i, p in enumerate(landmarks[:n_points]):
                arr[i] = [p.x, p.y, p.z]
        return arr.flatten()

    pose = flat(result.pose_landmarks, 33)
    face = flat(result.face_landmarks, 478)  # 468 do rosto + 10 da íris
    lh = flat(result.left_hand_landmarks, 21)
    rh = flat(result.right_hand_landmarks, 21)  # 21 pontos por mão
    return np.concatenate([pose, face, lh, rh])  # junta pose + rosto + mão esq. + mão dir. num vetor só

def video_to_tokens(video_path, model_path=MODEL_PATH):
    """transforma o vídeo inteiro numa sequência de vetores (1 por frame)"""
    options = HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),  # caminho do modelo
        running_mode=VisionRunningMode.VIDEO, # modo vídeo
        min_pose_detection_confidence=0.5,
        min_hand_landmarks_confidence=0.5,
        min_face_detection_confidence=0.5,
    )
    cap = cv2.VideoCapture(video_path) # abre o vídeo
    fps = cap.get(cv2.CAP_PROP_FPS) or 30  # fps do vídeo (30 se não vier no arquivo)
    frame_duration_ms = int(1000 / fps)  # o modo VIDEO pede o timestamp de cada frame, em ms
    tokens = []
    with HolisticLandmarker.create_from_options(options) as landmarker:
        timestamp_ms = 0
        while True:  # lê o próximo frame
            ret, frame = cap.read()
            if not ret:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # o OpenCV lê em BGR e o MediaPipe quer RGB
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)  # detecta os landmarks, vira vetor e avança o relógio
            tokens.append(extract_keypoints(result))
            timestamp_ms += frame_duration_ms
    cap.release()
    return np.array(tokens)
tokens = video_to_tokens("/data/videos_surdos_palavras/1/pessoa1video1-01.mp4")
print(tokens.shape)  # (282, 1659): 282 frames, 1659 números por frame
