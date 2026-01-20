import math
import time
import sys
from typing import Callable, NamedTuple, Optional, Tuple

import cv2
from cv2 import aruco
import numpy as np

from app.dimensions import STYLUS_LENGTH, idealMarkerPositions

FPS = 30
FRAME_WIDTH = 1920
FRAME_HEIGHT = 1080
TEXT_COL = (0, 0, 255)

CAMERA_DEVICE = (
    "/dev/v4l/by-id/usb-SN0002_1080P_USB_Camera_46435000_P030C00_SN0002-video-index0"
)
USE_HARDWARE_AUTOFOCUS = True


class CameraReading(NamedTuple):
    position: np.ndarray
    orientation_mat: np.ndarray


def read_camera_parameters(filename: str) -> Tuple[np.ndarray, np.ndarray]:
    fs = cv2.FileStorage(filename, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise Exception("Couldn't open file")
    camera_matrix = fs.getNode("camera_matrix").mat()
    dist_coeffs = fs.getNode("distortion_coefficients").mat()
    fs.release()
    return (camera_matrix, dist_coeffs)


def get_webcam():
    webcam = cv2.VideoCapture(CAMERA_DEVICE, cv2.CAP_V4L2)
    if not webcam.isOpened():
        raise Exception(f"Couldn't open webcam: {CAMERA_DEVICE}")
    webcam.set(cv2.CAP_PROP_FPS, 60)
    webcam.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    webcam.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    webcam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    if USE_HARDWARE_AUTOFOCUS:
        webcam.set(cv2.CAP_PROP_AUTOFOCUS, 1)
    else:
        webcam.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        webcam.set(cv2.CAP_PROP_FOCUS, 30)
    webcam.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
    webcam.set(cv2.CAP_PROP_EXPOSURE, -9)
    webcam.set(cv2.CAP_PROP_BRIGHTNESS, 127)
    webcam.set(cv2.CAP_PROP_CONTRAST, 140)
    webcam.set(cv2.CAP_PROP_GAIN, 200)
    webcam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return webcam


def get_aruco_params():
    p = aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_CONTOUR
    p.cornerRefinementWinSize = 2
    p.adaptiveThreshWinSizeMin = 15
    p.adaptiveThreshWinSizeMax = 15
    p.useAruco3Detection = False
    p.minMarkerPerimeterRate = 0.02
    p.maxMarkerPerimeterRate = 2
    p.minSideLengthCanonicalImg = 16
    p.adaptiveThreshConstant = 7
    return p


aruco_dic = aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
aruco_params = get_aruco_params()
detector = aruco.ArucoDetector(aruco_dic, aruco_params)
reprojection_error_threshold = 3  # px


def vector_rms(arr: np.ndarray, axis: int):
    return math.sqrt(np.mean(np.sum(np.square(arr), axis=axis)))


def solve_pnp(
    initialized,
    prev_rvec,
    prev_tvec,
    object_points,
    image_points,
    camera_matrix,
    dist_coeffs,
) -> Tuple[bool, np.ndarray, np.ndarray]:
    if initialized:
        rvec, tvec = cv2.solvePnPRefineVVS(
            object_points,
            image_points,
            cameraMatrix=camera_matrix,
            distCoeffs=dist_coeffs,
            rvec=prev_rvec.copy(),
            tvec=prev_tvec.copy(),
        )
        projected_image_points, _ = cv2.projectPoints(
            object_points, rvec, tvec, camera_matrix, dist_coeffs, None
        )
        projected_image_points = projected_image_points[:, 0, :]
        reprojection_error = vector_rms(projected_image_points - image_points, axis=1)

        if reprojection_error < reprojection_error_threshold:
            return (True, rvec, tvec)
        else:
            print(f"Reprojection error too high: {reprojection_error}")

    success, rvec, tvec = cv2.solvePnP(
        object_points,
        image_points,
        cameraMatrix=camera_matrix,
        distCoeffs=dist_coeffs,
        flags=cv2.SOLVEPNP_SQPNP,
    )
    return (success, rvec, tvec)


MarkerDict = dict[int, tuple[np.ndarray, np.ndarray]]


def detect_markers_bounded(frame: np.ndarray, x0: int, x1: int, y0: int, y1: int):
    x0, y0 = max(x0, 0), max(y0, 0)
    frame_view = frame[y0:y1, x0:x1]
    ids = None
    allCornersIS = []
    rejected = []
    try:
        allCornersIS, ids, rejected = detector.detectMarkers(frame_view)
    except cv2.error as e:
        print(e)
        pass
    if ids is not None:
        for i in range(ids.shape[0]):
            allCornersIS[i][0, :, 0] += x0
            allCornersIS[i][0, :, 1] += y0
    return allCornersIS, ids, rejected


def bounds(x):
    return np.min(x), np.max(x)


def clamp(x, xmin, xmax):
    return max(min(x, xmax), xmin)


class MarkerTracker:
    def __init__(
        self,
        camera_matrix: np.ndarray,
        dist_coeffs: np.ndarray,
        marker_positions: dict[int, np.ndarray],
    ):
        self.cameraMatrix = camera_matrix
        self.distCoeffs = dist_coeffs
        self.rvec: Optional[np.ndarray] = None
        self.tvec: Optional[np.ndarray] = None
        self.initialized = False
        self.markerPositions = marker_positions
        self.allObjectPoints = np.concatenate(list(marker_positions.values()))
        self.lastValidMarkers: MarkerDict = {}
        self.lastVelocity = np.zeros(2)

    def get_search_area(self, rvec: np.ndarray, tvec: np.ndarray, velocity: np.array):
        projected_image_points, _ = cv2.projectPoints(
            self.allObjectPoints, rvec, tvec, self.cameraMatrix, self.distCoeffs, None
        )
        projected_image_points = projected_image_points[:, 0, :]

        x0, x1 = bounds(projected_image_points[:, 0] + velocity[0] / FPS)
        y0, y1 = bounds(projected_image_points[:, 1] + velocity[1] / FPS)
        w = x1 - x0
        h = y1 - y0

        expand = max(0.5 * (w + h), 200) + 1.0 * np.abs(velocity) / FPS

        return (
            int(clamp(x0 - expand[0], 0, FRAME_WIDTH)),
            int(clamp(x1 + expand[0], 0, FRAME_WIDTH)),
            int(clamp(y0 - expand[1], 0, FRAME_HEIGHT)),
            int(clamp(y1 + expand[1], 0, FRAME_HEIGHT)),
        )

    def process_frame(self, frame: np.ndarray):
        ids: np.ndarray
        if self.initialized:
            x0, x1, y0, y1 = self.get_search_area(
                self.rvec, self.tvec, self.lastVelocity
            )
            cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 100, 0, 0.3), 2)
            allCornersIS, ids, rejected = detect_markers_bounded(frame, x0, x1, y0, y1)
        else:
            allCornersIS, ids, rejected = detector.detectMarkers(frame)
        aruco.drawDetectedMarkers(frame, allCornersIS, ids)
        valid_markers: MarkerDict = {}
        if ids is not None:
            for i in range(ids.shape[0]):
                id, cornersIS = (ids[i, 0], allCornersIS[i][0, :, :])
                if id in self.markerPositions:
                    cornersPS = self.markerPositions[id]
                    valid_markers[id] = (cornersPS, cornersIS)

        if len(valid_markers) < 1:
            self.initialized = False
            self.lastValidMarkers = {}
            return None

        point_deltas = []
        for id, (cornersPS, cornersIS) in valid_markers.items():
            if id in self.lastValidMarkers:
                velocity = cornersIS - self.lastValidMarkers[id][1]
                point_deltas.append(np.mean(velocity, axis=0))

        if point_deltas:
            meanVelocity = np.mean(point_deltas, axis=0) * FPS  # px/second
        else:
            meanVelocity = np.zeros(2)

        mean_position_IS = np.mean(
            [cornersIS for _, cornersIS in valid_markers.values()],
            axis=(0, 1),
        )

        screen_corners = []
        pen_corners = []
        delay_per_image_row = 1 / FPS / FRAME_HEIGHT  # seconds/row

        for id, (cornersPS, cornersIS) in valid_markers.items():
            pen_corners.append(cornersPS)
            if point_deltas:
                timeDelay = (
                    cornersIS[:, 1] - mean_position_IS[1]
                ) * delay_per_image_row
                cornersISCompensated = (
                    cornersIS - meanVelocity * timeDelay[:, np.newaxis]
                )
                screen_corners.append(cornersISCompensated)
            else:
                screen_corners.append(cornersIS)

        self.initialized, self.rvec, self.tvec = solve_pnp(
            self.initialized,
            self.rvec,
            self.tvec,
            object_points=np.concatenate(pen_corners),
            image_points=np.concatenate(screen_corners),
            camera_matrix=self.cameraMatrix,
            dist_coeffs=self.distCoeffs,
        )

        self.lastValidMarkers = valid_markers
        self.lastVelocity = meanVelocity
        return (self.rvec, self.tvec)


def array_to_str(arr):
    return ",".join(map(lambda x: f"{x:+2.2f}", list(arr.flat)))


def run_tracker(on_estimate: Optional[Callable[[CameraReading], None]] = None):
    cv2.namedWindow("Tracker", cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow("Tracker", 1050, int(1050 * 1080 / 1920))
    camera_matrix, dist_coeffs = read_camera_parameters(
        "params/camera_params_c922_f30.yml"
    )
    marker_positions = idealMarkerPositions
    print("Opening webcam..")
    webcam = get_webcam()

    avg_fps = FPS
    use_hw_autofocus = USE_HARDWARE_AUTOFOCUS
    current_focus = int(webcam.get(cv2.CAP_PROP_FOCUS)) or 30

    tracker = MarkerTracker(camera_matrix, dist_coeffs, marker_positions)
    tip_offset = np.array([0, -STYLUS_LENGTH, 0], dtype=np.float64)

    try:
        while True:
            frame_start_time = time.perf_counter()
            keypress = cv2.waitKey(1) & 0xFF
            if keypress == ord("q"):
                break
            elif keypress == ord("a"):
                use_hw_autofocus = not use_hw_autofocus
                webcam.set(cv2.CAP_PROP_AUTOFOCUS, 1 if use_hw_autofocus else 0)
            elif keypress == ord("u"):
                if use_hw_autofocus:
                    use_hw_autofocus = False
                    webcam.set(cv2.CAP_PROP_AUTOFOCUS, 0)
                current_focus = clamp(current_focus + 5, 0, 255)
                webcam.set(cv2.CAP_PROP_FOCUS, current_focus)
            elif keypress == ord("d"):
                if use_hw_autofocus:
                    use_hw_autofocus = False
                    webcam.set(cv2.CAP_PROP_AUTOFOCUS, 0)
                current_focus = clamp(current_focus - 5, 0, 255)
                webcam.set(cv2.CAP_PROP_FOCUS, current_focus)

            ret, frame = webcam.read()
            if not ret:
                continue

            processing_start_time = time.perf_counter()

            result = tracker.process_frame(frame)
            processing_end_time = time.perf_counter()
            if result is not None:
                rvec, tvec = result
                rvec_tip, tvec_tip, *_ = cv2.composeRT(
                    np.zeros(3), tip_offset, rvec, tvec
                )
                R_tip = cv2.Rodrigues(rvec_tip)[0]
                cv2.drawFrameAxes(frame, camera_matrix, dist_coeffs, rvec, tvec, 0.01)
                cv2.drawFrameAxes(
                    frame, camera_matrix, dist_coeffs, rvec_tip, tvec_tip, 0.01
                )
                cv2.putText(
                    frame,
                    f"Tip(cam): [{array_to_str(tvec_tip*100)}]cm",
                    (10, 150),
                    cv2.FONT_HERSHEY_DUPLEX,
                    1,
                    TEXT_COL,
                )
                if on_estimate is not None:
                    on_estimate(CameraReading(tvec_tip, R_tip))

            frame_end_time = time.perf_counter()
            fps = 1 / (frame_end_time - frame_start_time)
            avg_fps = 0.9 * avg_fps + 0.1 * fps
            cv2.putText(
                frame,
                f"FPS: {avg_fps:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_DUPLEX,
                1,
                TEXT_COL,
            )
            cv2.putText(
                frame,
                f"Processing: {(processing_end_time - processing_start_time)*1000:.1f}ms",
                (10, 60),
                cv2.FONT_HERSHEY_DUPLEX,
                1,
                TEXT_COL,
            )
            if use_hw_autofocus:
                current_focus = int(webcam.get(cv2.CAP_PROP_FOCUS)) or current_focus
            cv2.putText(
                frame,
                f"Focus: {current_focus} (auto={'on' if use_hw_autofocus else 'off'})",
                (10, 90),
                cv2.FONT_HERSHEY_DUPLEX,
                1,
                TEXT_COL,
            )

            cv2.imshow("Tracker", frame)
    finally:
        webcam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__" and sys.flags.interactive == 0:
    run_tracker()
