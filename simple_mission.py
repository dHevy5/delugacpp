import json
import math
import time
from pathlib import Path
from tempfile import mkdtemp

import cv2
import numpy as np
from clover2 import Clover2
from cv_bridge import CvBridge
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener

LOGO_SPAN = 0.30
SEARCH_Z = 1.0
HOVER_Z = 1.0
SPEED = 0.5
MERGE = 0.14
LOGO = np.float32([(375,541),(391,526),(427,566),(492,508),(542,509),(577,551),
                   (512,609),(570,675),(530,711),(480,708),(423,642),(381,679),
                   (366,663),(369,616),(386,601),(372,584)])


def contours(image):
    mask = cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), (1,100,65), (24,255,255))
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(c)
        if x <= 1 or y <= 1 or x+w >= mask.shape[1]-1 or y+h >= mask.shape[0]-1:
            continue
        if cv2.contourArea(c) >= 140 and cv2.matchShapes(c, LOGO, cv2.CONTOURS_MATCH_I1, 0) < .065:
            yield c


def center(c, K, D, transform):
    q, t = transform.rotation, transform.translation
    axis = np.array([q.x, q.y, q.z])
    norm = np.linalg.norm(axis)
    rotation = cv2.Rodrigues(axis * (2*math.atan2(norm, q.w) / max(norm, 1e-12)))[0]
    pixels = cv2.undistortPoints(np.float32(c), K, D).reshape(-1, 2)
    rays = np.column_stack((pixels, np.ones(len(c)))) @ rotation.T
    if np.any(rays[:, 2] >= -.2):
        raise ValueError("Check downward optical frame")
    plane = np.float32(rays[:, :2] / -rays[:, 2:3])
    hull = cv2.convexHull(plane).reshape(-1, 2)
    span = max(np.linalg.norm(hull-p, axis=1).max() for p in hull)
    m = cv2.moments(plane)
    if span <= 0 or m["m00"] <= 0:
        raise ValueError("Degenerate contour")
    offset = np.array([m["m10"], m["m01"]]) / m["m00"]
    return np.array([t.x, t.y]) + offset * LOGO_SPAN / span


def mission():
    drone = Clover2()
    cam, led, bridge = drone.camera(), drone.led(), CvBridge()
    node, tf = Node("simple_mission_tf"), Buffer()
    listener = TransformListener(tf, node, spin_thread=True)
    info = cam.get_camera_info()
    K, D = np.array(info.k).reshape(3, 3), np.array(info.d)
    if min(K[0,0], K[1,1]) <= 0 or info.distortion_model not in ("plumb_bob","rational_polynomial",""):
        raise ValueError("Check camera calibration")
    folder = Path(mkdtemp(prefix="flight_", dir="."))
    print(folder.resolve(), flush=True)
    objects, visited = [], []
    previous_stamp = -1

    def pose():
        p = drone.get_position("map")
        if not np.isfinite([p.x, p.y, p.z]).all():
            raise ValueError("No map position")
        return np.array([p.x, p.y, p.z])

    def observe():
        nonlocal previous_stamp
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            msg = cam.get_image_msg()
            stamp = Time.from_msg(msg.header.stamp)
            age = node.get_clock().now().nanoseconds - stamp.nanoseconds
            if stamp.nanoseconds > previous_stamp and 0 <= age < 500_000_000:
                break
            time.sleep(.025)
        else:
            raise TimeoutError("No fresh image")
        previous_stamp = stamp.nanoseconds
        if (msg.width, msg.height) != (info.width, info.height):
            raise ValueError("Image and calibration sizes differ")
        transform = tf.lookup_transform("map", msg.header.frame_id, stamp, Duration(seconds=1)).transform
        image = bridge.imgmsg_to_cv2(msg, "bgr8")
        found = [(center(c, K, D, transform), c) for c in contours(image)]
        return image, [(p,c) for p,c in found if 0 <= p[0] <= 4.38 and 0 <= p[1] <= 3]

    def check_mode():
        if not drone.is_armed() or drone.flight_mode().upper() != "OFFBOARD":
            raise RuntimeError("Flight mode changed")

    def go(x, y, z, takeoff=False):
        if not takeoff:
            check_mode()
        task = drone.navigate(frame_id="map", x=float(x), y=float(y), z=z, speed=SPEED, yaw=0.)
        if not task.wait(timeout=35):
            task.cancel()
            raise TimeoutError("Navigation timed out")
        check_mode()
        if math.dist(pose(), (x,y,z)) > .13:
            raise RuntimeError("Waypoint not reached")
        time.sleep(.25)

    def visit(target):
        go(*target, SEARCH_Z)
        if HOVER_Z != SEARCH_Z:
            go(*target, HOVER_Z)
        samples = []
        start = None
        corrections = 0
        try:
            while start is None or time.monotonic()-start < 3.2 or len(samples) < 3:
                check_mode()
                image, found = observe()
                if not found:
                    return
                p, c = min(found, key=lambda item: math.dist(item[0], target))
                if math.dist(p, target) > MERGE or any(math.dist(p,v) <= MERGE for v in visited):
                    return
                if math.dist(pose(), (*p, HOVER_Z)) > .10:
                    if start is not None or corrections == 2:
                        return
                    go(*p, HOVER_Z)
                    target = p
                    corrections += 1
                    continue
                if start is None:
                    led.fill(255, 100, 0)
                    start = time.monotonic()
                samples.append(p)
            xy = np.median(samples, axis=0)
            if any(math.dist(xy,v) <= MERGE for v in visited):
                return
            n = len(objects)+1
            name = f"object_{n}.jpg"
            image = cv2.drawContours(image.copy(), [c], -1, (0,255,0), 2)
            if not cv2.imwrite(str(folder/name), image):
                raise OSError(name)
            objects.append(dict(id=n, color="orange", x=round(float(xy[0]),3),
                                y=round(float(xy[1]),3), image=name))
            visited.append(xy)
        finally:
            led.fill(255,255,255)

    home = pose()[:2]
    if drone.is_armed():
        raise RuntimeError("Start disarmed")
    observe()
    led.fill(255,255,255)
    start = time.monotonic()
    report_name = "partial.json"
    try:
        go(*home, SEARCH_Z, takeoff=True)
        for row in range(4):
            xs = np.linspace(0, 4.38, 6)
            for x in (xs if row % 2 == 0 else xs[::-1]):
                go(x, row, SEARCH_Z)
                _, found = observe()
                for target, _ in found:
                    if all(math.dist(target,v) > MERGE for v in visited):
                        visit(target)
                        if SEARCH_Z != HOVER_Z:
                            go(*pose()[:2], SEARCH_Z)
        go(*home, SEARCH_Z)
        drone.land()
        deadline = time.monotonic()+35
        while drone.is_armed():
            if time.monotonic() > deadline:
                raise TimeoutError("Landing not confirmed")
            time.sleep(.1)
        report_name = "report.json"
    finally:
        try:
            if drone.is_armed() and drone.flight_mode().upper()=="OFFBOARD":
                drone.land()
        finally:
            data = dict(objects_count=len(objects), objects=objects, flight_time_s=round(time.monotonic()-start))
            text = json.dumps(data, indent=2, allow_nan=False)
            (folder/report_name).write_text(text+"\n", encoding="utf-8")
            print(text)


if __name__ == "__main__":
    mission()
