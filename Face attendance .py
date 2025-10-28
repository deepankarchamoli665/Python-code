import cv2
import numpy as np
import face_recognition
import os
from datetime import datetime
import csv

# Path to dataset folder
dataset_path = 'images'

# Load images and class names
images = []
classNames = []
myList = os.listdir(dataset_path)

for cl in myList:
    curImg = cv2.imread(f'{dataset_path}/{cl}')
    images.append(curImg)
    classNames.append(os.path.splitext(cl)[0])

# Encode faces
def findEncodings(images):
    encodeList = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encodes = face_recognition.face_encodings(img)
        if encodes:  # Only if face found
            encodeList.append(encodes[0])
    return encodeList

encodeListKnown = findEncodings(images)
print("Encoding Complete")

# ---------------- CSV FILE SECTION ---------------- #

# Create/Open attendance CSV file
csv_filename = "attendance.csv"

# Create file and header if not exist
if not os.path.exists(csv_filename):
    with open(csv_filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Date", "Time"])

# Function to mark attendance
def markAttendance(name):
    now = datetime.now()
    dateStr = now.strftime("%Y-%m-%d")
    timeStr = now.strftime("%H:%M:%S")

    # Read existing entries to prevent duplicate same-day entries
    with open(csv_filename, 'r+', newline='') as f:
        existing_data = f.readlines()
        logged_names = [line.split(',')[0] for line in existing_data]

        # Mark attendance only once per day per person
        if name not in logged_names:
            writer = csv.writer(f)
            writer.writerow([name, dateStr, timeStr])
            print(f"{name} attendance marked at {timeStr}")

# ---------------- FACE RECOGNITION SECTION ---------------- #

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    if not success:
        break

    # Resize for faster processing
    imgS = cv2.resize(img, (0, 0), fx=0.25, fy=0.25)
    imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)

    # Detect faces and encodings
    facesCurFrame = face_recognition.face_locations(imgS)
    encodesCurFrame = face_recognition.face_encodings(imgS, facesCurFrame)

    for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):
        matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
        faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)
        matchIndex = np.argmin(faceDis)

        if matches[matchIndex]:
            name = classNames[matchIndex].upper()
            y1, x2, y2, x1 = faceLoc
            y1, x2, y2, x1 = y1*4, x2*4, y2*4, x1*4  # Scale back up

            # Draw rectangle & name
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, name, (x1+6, y2-6),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            # Mark attendance in CSV
            markAttendance(name)

    cv2.imshow('Webcam', img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
