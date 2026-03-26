import cv2
import mediapipe as mp
import numpy as np
import pyttsx3
import time
import threading
import os

# ---------- VOICE ----------
engine = pyttsx3.init()

def speak(text):
    threading.Thread(target=_speak, args=(text,), daemon=True).start()

def _speak(text):
    engine.say(text)
    engine.runAndWait()

# ---------- MUSIC ----------
def play_music():
    try:
        path = os.path.join(os.getcwd(), "music", "yoga_music.mp3")
        os.startfile(path)
    except:
        print("Music error")

threading.Thread(target=play_music, daemon=True).start()

# ---------- MEDIAPIPE ----------
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
mp_draw = mp.solutions.drawing_utils

# ---------- ANGLE ----------
def calculate_angle(a,b,c):
    a=np.array(a); b=np.array(b); c=np.array(c)
    radians=np.arctan2(c[1]-b[1],c[0]-b[0]) - np.arctan2(a[1]-b[1],a[0]-b[0])
    angle=np.abs(radians*180.0/np.pi)
    if angle>180: angle=360-angle
    return angle

# ---------- POSES ----------
poses = [
    "Mountain Pose","Tree Pose","Hands Up Pose","T Pose","Chair Pose",
    "Forward Bend","Warrior Pose","One Leg Balance","Side Stretch","Relax Pose"
]

pose_images = {
    "Mountain Pose": "images/mountain.jpg",
    "Tree Pose": "images/tree.jpg",
    "T Pose": "images/tpose.jpg",
    "Chair Pose": "images/chair.jpg",
    "One Leg Balance": "images/oneleg.jpg"
}

pose_index = 0
pose_start = time.time()
correct_start = None
last_spoken = ""

# ---------- START FLOW ----------
start_time = time.time()
session_started = False
spoken_relax = False
spoken_breathe = False
spoken_start = False

cap = cv2.VideoCapture(0)

speak("Welcome to Smart Yoga Trainer")

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    imgRGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose.process(imgRGB)

    # ---------- CALM START ----------
    if not session_started:
        elapsed = int(time.time() - start_time)

        if elapsed < 5:
            cv2.putText(frame,"Relax - Stand Straight",(40,50),
                        cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,0),2)
            if not spoken_relax:
                speak("Relax... stand straight")
                spoken_relax = True

        elif elapsed < 12:
            cv2.putText(frame,"Breathe Slowly...",(40,50),
                        cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,255),2)
            if not spoken_breathe:
                speak("Take a deep breath in... and slowly breathe out")
                spoken_breathe = True

        elif elapsed < 16:
            cv2.putText(frame,"Get Ready...",(40,50),
                        cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

        else:
            if not spoken_start:
                speak("Now let's do yoga")
                spoken_start = True
            session_started = True
            pose_start = time.time()

        cv2.imshow("Smart Yoga Trainer", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        continue

    pose_name = "Unknown"

    if result.pose_landmarks:
        mp_draw.draw_landmarks(frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS)
        lm = result.pose_landmarks.landmark

        l_hip=[lm[23].x,lm[23].y]
        l_knee=[lm[25].x,lm[25].y]
        l_ankle=[lm[27].x,lm[27].y]

        r_hip=[lm[24].x,lm[24].y]
        r_knee=[lm[26].x,lm[26].y]
        r_ankle=[lm[28].x,lm[28].y]

        l_sh=[lm[11].x,lm[11].y]
        l_el=[lm[13].x,lm[13].y]
        l_wr=[lm[15].x,lm[15].y]

        r_sh=[lm[12].x,lm[12].y]
        r_el=[lm[14].x,lm[14].y]
        r_wr=[lm[16].x,lm[16].y]

        left_knee = calculate_angle(l_hip,l_knee,l_ankle)
        right_knee = calculate_angle(r_hip,r_knee,r_ankle)
        left_elbow = calculate_angle(l_sh,l_el,l_wr)
        right_elbow = calculate_angle(r_sh,r_el,r_wr)

        # ---------- DETECTION ----------
        if left_knee > 170 and right_knee > 170:
            pose_name = "Mountain Pose"

        elif (left_knee < 100 and right_knee > 160) or (right_knee < 100 and left_knee > 160):
            pose_name = "Tree Pose"

        elif left_elbow > 160 and right_elbow > 160 and l_wr[1] < l_sh[1]:
            pose_name = "Hands Up Pose"

        elif left_elbow > 160 and right_elbow > 160:
            pose_name = "T Pose"

        elif left_knee < 120 and right_knee < 120:
            pose_name = "Chair Pose"

        elif l_sh[1] > l_hip[1]:
            pose_name = "Forward Bend"

        elif left_knee < 120 and right_knee > 160:
            pose_name = "Warrior Pose"

        elif abs(l_sh[0] - r_sh[0]) > 0.3:
            pose_name = "Side Stretch"

        elif abs(l_sh[1] - l_hip[1]) < 0.05:
            pose_name = "Relax Pose"

    current_pose = poses[pose_index]

    cv2.putText(frame,f"Do: {current_pose}",(40,50),
                cv2.FONT_HERSHEY_SIMPLEX,1,(255,0,0),2)

    cv2.putText(frame,f"Detected: {pose_name}",(40,100),
                cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

    cv2.putText(frame,"Press N for Next Pose",(40,200),
                cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)

    # ---------- IMAGE ----------
    if current_pose in pose_images:
        try:
            path = os.path.join(os.getcwd(), pose_images[current_pose])
            if os.path.exists(path):
                ref_img = cv2.imread(path)
                ref_img = cv2.resize(ref_img, (120,120))
                h, w, _ = frame.shape
                frame[10:130, w-130:w-10] = ref_img
        except:
            pass

    # ---------- STABLE CHECK ----------
    if pose_name == current_pose:
        if correct_start is None:
            correct_start = time.time()

        if time.time() - correct_start > 3:
            cv2.putText(frame,"Correct Pose!",(40,150),
                        cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,255),2)

            if last_spoken != pose_name:
                speak("Good. Your " + pose_name + " is correct")
                last_spoken = pose_name

    else:
        correct_start = None

    # ---------- KEY CONTROL ----------
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    if key == ord('n'):
        pose_index += 1
        if pose_index >= len(poses):
            pose_index = 0
        pose_start = time.time()
        correct_start = None
        last_spoken = ""
        speak("Next pose")

    cv2.imshow("Smart Yoga Trainer", frame)

cap.release()
cv2.destroyAllWindows()