"""
AI FATIGUE MONITOR — NO PHONE DETECTION (FINAL FAST VERSION)

Features:
- Drowsiness detection (EAR)
- Yawn detection (MAR)
- Head tilt detection
- Hand-on-face detection (after 4 seconds)
- Voice alerts with "sir"
- Focus score + emoji
- User ID based CSV + TXT logs
- Camera view like mobile selfie (1280x720 + flip)
"""

import cv2
import mediapipe as mp
import numpy as np
import csv
import time
import winsound
import matplotlib.pyplot as plt
import threading  # for non-blocking beep

# ----------------- Offline voice (TTS) -----------------
try:
    import pyttsx3
    tts_engine = pyttsx3.init()
except Exception:
    tts_engine = None


def _beep_alert():
    """Run beep in a separate thread so it doesn't freeze video."""
    try:
        winsound.Beep(5000, 1500)
        winsound.Beep(5000, 1500)
    except Exception:
        pass


def speak(message: str):
    """Non-blocking double beep + optional text-to-speech with 'sir'."""
    # Run beep in background
    threading.Thread(target=_beep_alert, daemon=True).start()

    # Text-to-speech
    try:
        if tts_engine and message:
            tts_engine.say(message)
            tts_engine.runAndWait()
    except Exception:
        pass


# ----------------- USER ID & log file names -----------------
USER_ID = input("Enter your ID: ")
CSV_LOG = f"{USER_ID}_fatigue_log.csv"
TXT_REPORT = f"{USER_ID}_fatigue_report.txt"

# ----------------- Mediapipe setup -----------------
mp_face = mp.solutions.face_mesh
mp_hands = mp.solutions.hands

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [263, 387, 385, 362, 380, 373]
MOUTH = [13, 14, 87, 317, 78, 308]

EAR_THRESHOLD = 0.23            # lower -> more sensitive to eye closing
MAR_THRESHOLD = 0.37            # HIGHER -> less false yawns on normal mouth
DROWSY_TIME = 2.0               # seconds eyes must stay closed to count drowsy
HEAD_TILT_DROP = 40             # pixels nose drops from baseline
HAND_FACE_DIST = 55             # distance to consider hand "near" face
HAND_FACE_TRIGGER_FRAMES = 120  # ~4 seconds at ~30 fps
FOCUS_REMINDER_TIME = 60        # seconds between motivation reminders
YAWN_COOLDOWN = 4.0             # seconds between two yawn alerts
YAWN_FRAMES_REQUIRED = 12       # continuous frames mouth must be wide open


# ----------------- EAR & MAR computation -----------------
def calculate_ear(lm, eye):
    """
    Eye Aspect Ratio (EAR):
    lm: landmarks array (N x 2)
    eye: indices of the 6 points of one eye
    """
    a = np.linalg.norm(lm[eye[1]] - lm[eye[5]])
    b = np.linalg.norm(lm[eye[2]] - lm[eye[4]])
    c = np.linalg.norm(lm[eye[0]] - lm[eye[3]])
    return (a + b) / (2.0 * c)


def calculate_mar(lm, mouth):
    """
    Mouth Aspect Ratio (MAR):
    Normalised by face width to make scale independent.
    """
    a = np.linalg.norm(lm[mouth[1]] - lm[mouth[0]])
    b = np.linalg.norm(lm[mouth[2]] - lm[mouth[3]])
    c = np.linalg.norm(lm[mouth[4]] - lm[mouth[5]])
    raw = (a + b + c) / 3.0
    face_width = np.linalg.norm(lm[263] - lm[33])
    return raw / face_width


def main():
    # --------- Camera setup (mobile-like view) ---------
    cap = cv2.VideoCapture(0)
    # Set 16:9 aspect ratio like mobile (720p)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    sleep_count = 0
    yawn_count = 0
    tilt_count = 0
    hand_face_count = 0

    hand_frames = 0
    drowsy_start = None
    baseline_nose = None
    base_frames = 0

    logs = []           # (time_sec, event)
    ear_hist = []
    mar_hist = []
    t_hist = []

    start = time.time()
    last_focus_alert = time.time()
    last_yawn_time = 0.0  # for cooldown
    yawn_frames = 0       # continuous frames where mouth is wide open

    print("Running... Press ESC to exit.")

    with mp_face.FaceMesh(max_num_faces=1, refine_landmarks=True) as face_mesh, \
         mp_hands.Hands(max_num_hands=1) as hands:

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # Flip like selfie camera
            frame = cv2.flip(frame, 1)

            h, w, _ = frame.shape
            elapsed = time.time() - start

            # Convert to RGB for Mediapipe
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            faces = face_mesh.process(frame_rgb)
            hands_res = hands.process(frame_rgb)

            ear = None
            mar = None
            head_tilt = False
            hand_on_face = False

            if faces.multi_face_landmarks:
                face = faces.multi_face_landmarks[0]
                lm = np.array([(p.x * w, p.y * h) for p in face.landmark])

                # EAR & MAR
                ear = (calculate_ear(lm, LEFT_EYE) + calculate_ear(lm, RIGHT_EYE)) / 2
                mar = calculate_mar(lm, MOUTH)

                # Nose reference for head tilt
                nose_x, nose_y = lm[1]

                # Build baseline nose height while user is normal
                if base_frames < 30 and ear > EAR_THRESHOLD and mar < MAR_THRESHOLD:
                    baseline_nose = nose_y if baseline_nose is None else (0.9 * baseline_nose + 0.1 * nose_y)
                    base_frames += 1

                # Check head tilt
                if baseline_nose and (nose_y - baseline_nose) > HEAD_TILT_DROP:
                    head_tilt = True

                # ---------- Hand near face detection ----------
                hand_near_now = False
                if hands_res.multi_hand_landmarks:
                    for hand in hands_res.multi_hand_landmarks:
                        index_tip = hand.landmark[8]
                        ix = int(index_tip.x * w)
                        iy = int(index_tip.y * h)

                        if abs(ix - nose_x) < HAND_FACE_DIST and abs(iy - nose_y) < HAND_FACE_DIST:
                            if (nose_y - 30) < iy < (nose_y + 100):
                                hand_near_now = True

                hand_frames = hand_frames + 1 if hand_near_now else 0
                hand_on_face = hand_frames > HAND_FACE_TRIGGER_FRAMES

                # ---------- Drowsiness logic ----------
                if ear < EAR_THRESHOLD:
                    if drowsy_start is None:
                        drowsy_start = time.time()
                    dtime = time.time() - drowsy_start

                    overlay = frame.copy()
                    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 255), -1)
                    alpha = min(0.45, dtime / 2)
                    frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

                    cv2.putText(frame, f"DROWSY {dtime:.1f}s", (30, 140),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3)

                    if dtime >= DROWSY_TIME:
                        sleep_count += 1
                        speak("You look sleepy sir. Please take a short break.")
                        logs.append((elapsed, "sleep"))
                        drowsy_start = None
                else:
                    drowsy_start = None

                # ---------- Yawning (continuous frames + cooldown) ----------
                now = time.time()
                if mar > MAR_THRESHOLD:
                    yawn_frames += 1
                else:
                    yawn_frames = 0

                if yawn_frames >= YAWN_FRAMES_REQUIRED and (now - last_yawn_time) > YAWN_COOLDOWN:
                    yawn_count += 1
                    speak("You are yawning sir. Please stay alert.")
                    logs.append((elapsed, "yawn"))
                    last_yawn_time = now
                    yawn_frames = 0  # reset frames so same yawn not counted again

                # ---------- Head tilt ----------
                if head_tilt:
                    tilt_count += 1
                    speak("Your head is tilting down sir. Sit straight please.")
                    logs.append((elapsed, "tilt"))

                # ---------- Hand on face ----------
                if hand_on_face:
                    hand_face_count += 1
                    speak("Please avoid resting your face on your hand sir, stay active.")
                    logs.append((elapsed, "hand_face"))

                # ---------- Focus score ----------
                total_events = sleep_count + yawn_count + tilt_count + hand_face_count
                penalty = min(total_events * 6, 60)
                focus_score = max(100 - penalty, 40)

                # Emoji & state based on focus score
                if focus_score >= 85:
                    emoji, state = "🙂", "Focused"
                elif focus_score >= 70:
                    emoji, state = "😐", "Mild fatigue"
                elif focus_score >= 55:
                    emoji, state = "😪", "Sleepy"
                else:
                    emoji, state = "😴", "Fatigue"

                # If eyes below threshold -> highlight critical state
                if ear is not None and ear < EAR_THRESHOLD:
                    emoji, state = "🔔", "Critical drowsiness"

                cv2.putText(frame, f"{emoji} {state}", (w - 330, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.putText(frame, f"Focus: {focus_score}/100", (w - 330, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                # Motivation reminder
                if focus_score < 70 and time.time() - last_focus_alert > FOCUS_REMINDER_TIME:
                    speak("This is your study time sir. Please stay focused.")
                    last_focus_alert = time.time()

                # For graph
                if ear is not None and mar is not None:
                    ear_hist.append(ear)
                    mar_hist.append(mar)
                    t_hist.append(elapsed)

                # Debug text for EAR & MAR
                cv2.putText(frame, f"EAR: {ear:.2f}", (30, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(frame, f"MAR: {mar:.2f}", (30, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

            # ---------- Counters at bottom ----------
            cv2.putText(frame, f"Sleep: {sleep_count}", (30, h - 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Yawn: {yawn_count}", (30, h - 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, f"Tilt: {tilt_count}", (30, h - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
            cv2.putText(frame, f"Hand: {hand_face_count}", (200, h - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

            # ---------- Show frame ----------
            cv2.imshow("AI FATIGUE MONITOR — NO PHONE VERSION", frame)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC key
                break

    # ------------- Cleanup -------------
    cap.release()
    cv2.destroyAllWindows()

    # ------------- Save CSV log -------------
    with open(CSV_LOG, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time_sec", "event"])
        for t, e in logs:
            writer.writerow([round(t, 1), e])

    # ------------- Save TXT summary -------------
    with open(TXT_REPORT, "w") as f:
        f.write(f"AI FATIGUE REPORT — USER: {USER_ID}\n\n")
        f.write(f"Sleep events    : {sleep_count}\n")
        f.write(f"Yawn events     : {yawn_count}\n")
        f.write(f"Head tilt events: {tilt_count}\n")
        f.write(f"Hand-on-face    : {hand_face_count}\n")

    # ------------- Plot EAR & MAR vs time -------------
    if t_hist:
        plt.figure()
        plt.plot(t_hist, ear_hist, label="EAR")
        plt.plot(t_hist, mar_hist, label="MAR")
        plt.xlabel("Time (s)")
        plt.ylabel("Value")
        plt.title("EAR & MAR over time")
        plt.legend()
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
