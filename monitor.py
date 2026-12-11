import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np


FIELD = (3 * 1.46, 3 * 1.00)
LOGO = np.float32([(375, 541), (391, 526), (427, 566), (492, 508),
                    (542, 509), (577, 551), (512, 609), (570, 675),
                    (530, 711), (480, 708), (423, 642), (381, 679),
                    (366, 663), (369, 616), (386, 601), (372, 584)])


def centroid(contour):
    m = cv2.moments(np.asarray(contour, dtype=np.float32))
    if m["m00"] < 1e-10:
        raise ValueError("Empty contour")
    return np.array([m["m10"], m["m01"]]) / m["m00"]


def silhouette(points, angle):
    points = np.float32(points).reshape(-1, 2) - centroid(points)
    points *= 44 / np.linalg.norm(points, axis=1).max()
    c, s = math.cos(angle), math.sin(angle)
    points = points @ np.array([[c, s], [-s, c]]) + 47
    mask = np.zeros((96, 96), np.uint8)
    cv2.fillPoly(mask, [np.int32(np.rint(points))], 1)
    return mask


TEMPLATES = np.stack([silhouette(LOGO, math.radians(a)) for a in range(0, 360, 5)])


def detect(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (1, 100, 65), (24, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = mask.shape
    found = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if min(w, h) < 14 or cv2.contourArea(contour) < 140:
            continue
        if x <= 1 or y <= 1 or x+w >= width-1 or y+h >= height-1:
            continue
        candidate = silhouette(contour, 0)
        intersection = (TEMPLATES & candidate).sum(axis=(1, 2))
        union = (TEMPLATES | candidate).sum(axis=(1, 2))
        if (intersection / union).max() >= .80:
            found.append(contour)
    return found


def rotation(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    if abs(x*x+y*y+z*z+w*w-1) > .01:
        raise ValueError("Invalid TF quaternion")
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def unit_plane(pixels, intrinsic, distortion, rot):
    xy = cv2.undistortPoints(np.float32(pixels).reshape(-1, 1, 2),
                             intrinsic, distortion).reshape(-1, 2)
    rays = np.column_stack((xy, np.ones(len(xy)))) @ rot.T
    if not np.isfinite(rays).all() or np.any(rays[:, 2] >= -.2):
        raise ValueError("Check downward optical TF")
    return np.float32(rays[:, :2] / -rays[:, 2:3])


def locate(contour, span, intrinsic, distortion, rot, camera):
    plane = unit_plane(contour, intrinsic, distortion, rot)
    hull = cv2.convexHull(plane).reshape(-1, 2)
    diameter = max(np.linalg.norm(hull-p, axis=1).max() for p in hull)
    depth = span / diameter
    return np.r_[camera[:2] + depth*centroid(plane), camera[2]-depth]


def route(step):
    nx, ny = (math.ceil(length / step) for length in FIELD)
    for row in range(ny+1):
        for col in (range(nx+1) if row % 2 == 0 else range(nx, -1, -1)):
            yield col * FIELD[0] / nx, row * FIELD[1] / ny


def nearest(points, xy, radius):
    distances = [math.dist(p[:2], xy[:2]) for p in points]
    if not distances or min(distances) > radius:
        return None
    return int(np.argmin(distances))


class Camera:
    def __init__(self, drone, args):
        from cv_bridge import CvBridge
        from rclpy.node import Node
        from tf2_ros import Buffer, TransformListener
        self.client = drone.camera()
        self.node = Node("clover_monitor_tf")
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self.node, spin_thread=True)
        self.bridge = CvBridge()
        self.args = args
        info = self.client.get_camera_info()
        self.intrinsic = np.array(info.k, dtype=float).reshape(3, 3)
        self.distortion = np.array(info.d, dtype=float)
        self.size = (info.width, info.height)
        if min(self.intrinsic[0, 0], self.intrinsic[1, 1]) <= 0:
            raise ValueError("Camera calibration missing")
        if info.distortion_model not in ("plumb_bob", "rational_polynomial", ""):
            raise ValueError("Unsupported camera distortion model")
        self.last_stamp = -1

    def observe(self):
        from rclpy.time import Time
        from rclpy.duration import Duration
        from tf2_ros import TransformException
        deadline = time.monotonic() + 4
        reason = "No fresh camera frame"
        while time.monotonic() < deadline:
            msg = self.client.get_image_msg()
            stamp = Time.from_msg(msg.header.stamp)
            ns = stamp.nanoseconds
            age = (self.node.get_clock().now().nanoseconds-ns)*1e-9
            if ns <= self.last_stamp or not 0 <= age < .5:
                time.sleep(.025)
                continue
            if (msg.width, msg.height) != self.size:
                raise ValueError("CameraInfo resolution mismatch")
            try:
                tf = self.tf.lookup_transform("map", self.args.optical_frame or
                    msg.header.frame_id, stamp, timeout=Duration(seconds=.15)).transform
            except TransformException as exc:
                reason = str(exc)
                time.sleep(.025)
                continue
            self.last_stamp = ns
            image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            rot = rotation(tf.rotation)
            camera = np.array([tf.translation.x, tf.translation.y, tf.translation.z])
            unit_plane([[self.intrinsic[0,2], self.intrinsic[1,2]]],
                       self.intrinsic, self.distortion, rot)
            observed = []
            for contour in detect(image):
                p = locate(contour, self.args.span, self.intrinsic,
                           self.distortion, rot, camera)
                if (np.isfinite(p).all() and 0 <= p[0] <= FIELD[0]
                    and 0 <= p[1] <= FIELD[1]
                    and -.10 <= p[2] <= self.args.max_support+.10):
                    observed.append((p, contour))
            return image, observed
        raise RuntimeError(reason)


class Mission:
    def __init__(self, drone, camera, args, folder):
        self.drone, self.camera, self.args, self.folder = drone, camera, args, folder
        self.objects = []
        self.cruise = 1.0 + args.max_support
        self.started = None
        self.active = False
        self.task = None

    def pose(self):
        p = self.drone.get_position("map")
        xyz = np.array([p.x, p.y, p.z])
        if not np.isfinite(xyz).all():
            raise ValueError("Invalid map pose")
        return xyz

    def authority(self):
        if not self.drone.is_armed() or self.drone.flight_mode().upper() != "OFFBOARD":
            raise RuntimeError("Flight mode changed")

    def go(self, x, y, z):
        if self.active:
            self.authority()
        self.task = self.drone.navigate(frame_id="map", x=float(x), y=float(y),
                                        z=float(z), yaw=0., speed=.30)
        if not self.task.wait(timeout=35):
            raise TimeoutError("Navigation did not finish")
        self.task = None
        self.authority()
        self.active = True
        if math.dist(self.pose(), (x, y, z)) > .13:
            raise RuntimeError("Waypoint not confirmed")
        time.sleep(.20)

    def sample(self):
        tracks = []
        for _ in range(3):
            self.authority()
            _, observations = self.camera.observe()
            used = set()
            for p, _ in observations:
                available = [i for i in range(len(tracks)) if i not in used]
                i = nearest([np.median(tracks[j], axis=0) for j in available],
                            p, self.args.merge)
                if i is None:
                    used.add(len(tracks))
                    tracks.append([p])
                else:
                    j = available[i]
                    tracks[j].append(p)
                    used.add(j)
        return [np.median(t, axis=0) for t in tracks if len(t) >= 2]

    def known(self, p):
        return nearest([(o["x"], o["y"]) for o in self.objects], p,
                       self.args.merge) is not None

    def record(self, target):
        begin = None
        try:
            samples = []
            while begin is None or time.monotonic()-begin < 3.2 or len(samples) < 3:
                self.authority()
                image, obs = self.camera.observe()
                i = nearest([p for p, _ in obs], target, self.args.merge)
                if i is None:
                    return False
                p, contour = obs[i]
                pos = self.pose()
                z = self.hover_z(p)
                if np.linalg.norm(p[:2]-pos[:2]) > .10 or abs(pos[2]-z) > .10:
                    return False
                if begin is None:
                    self.drone.led().fill(255, 100, 0)
                    begin = time.monotonic()
                samples.append(p)
                time.sleep(.06)
            p = np.median(samples, axis=0)
            if self.known(p):
                return True
            n = len(self.objects)+1
            name = f"object_{n}.jpg"
            pic = image.copy()
            cv2.drawContours(pic, [contour], -1, (0, 255, 0), 2, cv2.LINE_AA)
            if not cv2.imwrite(str(self.folder/name), pic):
                raise OSError(name)
            self.objects.append(dict(id=n, color="orange", x=round(float(p[0]), 3),
                                     y=round(float(p[1]), 3), image=name))
            self.report("partial.json")
            return True
        finally:
            self.drone.led().fill(255, 255, 255)

    def hover_z(self, p):
        if self.args.height_ref == "surface":
            return 1.0 + float(np.clip(p[2], 0, self.args.max_support))
        return 1.0

    def visit(self, p):
        self.go(*p[:2], self.cruise)
        confirmed = False
        for _ in range(3):
            seen = self.sample()
            i = nearest(seen, p, self.args.merge)
            if i is None:
                continue
            p = seen[i]
            if self.known(p):
                confirmed = True
                break
            self.go(*p[:2], self.hover_z(p))
            if self.record(p):
                confirmed = True
                break
        if not confirmed:
            print("Unconfirmed target", p, flush=True)
        pos = self.pose()
        self.go(*pos[:2], self.cruise)
        return confirmed

    def report(self, filename):
        elapsed = round(time.monotonic()-self.started) if self.started is not None else 0
        data = dict(objects_count=len(self.objects), objects=self.objects,
                    flight_time_s=elapsed)
        text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
        tmp = self.folder/"report.tmp"
        tmp.write_text(text+"\n", encoding="utf-8")
        tmp.replace(self.folder/filename)
        return text

    def run(self):
        home = self.pose()
        if self.drone.is_armed():
            raise RuntimeError("Start on the ground with motors disarmed")
        self.camera.observe()
        self.drone.led().fill(255, 255, 255)
        try:
            self.started = time.monotonic()
            self.go(*home[:2], self.cruise)
            retry = []
            for x, y in route(self.args.step):
                self.go(x, y, self.cruise)
                for target in self.sample():
                    if not self.known(target) and not self.visit(target):
                        if nearest(retry, target, self.args.merge) is None:
                            retry.append(target)
            for target in retry:
                if not self.known(target) and not self.visit(target):
                    print("Still unconfirmed at", target, flush=True)
            self.go(*home[:2], self.cruise)
            self.drone.land()
            deadline = time.monotonic()+35
            while self.drone.is_armed():
                if time.monotonic() > deadline:
                    raise RuntimeError("Landing not confirmed")
                time.sleep(.1)
            print(self.report("report.json"), flush=True)
            (self.folder/"partial.json").unlink(missing_ok=True)
        except BaseException:
            try:
                if self.drone.is_armed() and self.drone.flight_mode().upper()=="OFFBOARD":
                    try:
                        if self.task is not None:
                            self.task.cancel()
                    finally:
                        if self.drone.flight_mode().upper()=="OFFBOARD":
                            self.drone.land()
            finally:
                print(self.report("partial.json"), flush=True)
            raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--photo", type=Path)
    parser.add_argument("--fly", action="store_true")
    parser.add_argument("--span", type=float)
    parser.add_argument("--max-support", type=float)
    parser.add_argument("--height-ref", choices=["map", "surface"])
    parser.add_argument("--step", type=float, default=.65)
    parser.add_argument("--merge", type=float, default=.14)
    parser.add_argument("--optical-frame")
    args = parser.parse_args()
    if args.photo and not args.fly:
        image = cv2.imread(str(args.photo))
        if image is None:
            parser.error("Cannot read photo")
        found = detect(image)
        cv2.drawContours(image, found, -1, (0, 255, 0), 2)
        out = args.photo.with_name(args.photo.stem+"_detected.jpg")
        if not cv2.imwrite(str(out), image):
            raise OSError(out)
        print(len(found), out)
        return
    if not args.fly or args.photo or args.height_ref is None or args.span is None or args.max_support is None:
        parser.error("Use --photo FILE or --fly --span M --max-support M --height-ref map|surface")
    if not all(map(math.isfinite, (args.span,args.max_support,args.step,args.merge))) or min(args.span,args.step,args.merge)<=0 or args.max_support<0:
        parser.error("Check dimensions in metres")
    if args.height_ref=="map" and args.max_support>=1:
        parser.error("A 1 m map hover intersects the supplied obstacle height")
    from clover2 import Clover2
    from tempfile import mkdtemp
    folder = Path(mkdtemp(prefix="monitor_", dir="."))
    print(folder.resolve(), flush=True)
    drone = Clover2()
    Mission(drone, Camera(drone,args), args, folder).run()


if __name__ == "__main__":
    main()
