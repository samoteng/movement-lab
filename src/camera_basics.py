import cv2 

CAMERA_INDEX = 1
WINDOW_NAME = "Movement Lab"


def main() -> None:

    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        raise RuntimeError("Could not open camera. Check System Settings → Privacy & Security → Camera.")

    try: 
        while True: 
            ok, frame = cap.read()
            if not ok: 
                print("Could not read frame from camera. Exiting.")
                break 

            frame = cv2.flip(frame, 1)
            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break 
        
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

