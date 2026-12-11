import argparse
import json
import math
import sys
import time
from pathlib import Path
from tempfile import mkdtemp

import cv2
import numpy as np


FIELD = (3 * 1.46, 3 * 1.00)
WHITE = (255, 255, 255)
ORANGE = (255, 100, 0)
LOGO = np.float32([
    (375, 541), (391, 526), (427, 566), (492, 508),
    (542, 509), (577, 551), (512, 609), (570, 675),
    (530, 711), (480, 708), (423, 642), (381, 679),
    (366, 663), (369, 616), (386, 601), (372, 584),
])


def centroid(points):
    moments = cv2.moments(np.float32(points))
    if moments["m00"] < 1e-10:
        raise ValueError("Вырожденный контур")
    return np.array([moments["m10"], moments["m01"]]) / moments["m00"]


def silhouette(points, angle=0):
    points = np.float32(points).reshape(-1, 2) - centroid(points)
    points *= 44 / np.linalg.norm(points, axis=1).max()
    c, s = math.cos(angle), math.sin(angle)
    pixels = points @ np.array([[c, s], [-s, c]]) + 47
    mask = np.zeros((96, 96), np.uint8)
    cv2.fillPoly(mask, [np.int32(np.rint(pixels))], 1)
    return mask


TEMPLATES = np.stack([silhouette(LOGO, math.radians(a)) for a in range(0, 360, 5)])


def matches_logo(points):
    mask = silhouette(points)
    intersection = (TEMPLATES & mask).sum(axis=(1, 2))
    union = (TEMPLATES | mask).sum(axis=(1, 2))
    return (intersection / union).max() >= .80


def orange_contours(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (1, 100, 65), (24, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = mask.shape
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if min(w, h) < 12 or cv2.contourArea(contour) < 100:
            continue
        if x > 1 and y > 1 and x + w < width - 1 and y + h < height - 1:
            yield contour


def rotation(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    norm = x*x + y*y + z*z + w*w
    if not math.isfinite(norm) or abs(norm - 1) > .01:
        raise ValueError("Некорректный поворот камеры в TF")
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


def unit_plane(pixels, intrinsic, distortion, rot):
    rectified = cv2.undistortPoints(np.float32(pixels).reshape(-1, 1, 2),
                                    intrinsic, distortion).reshape(-1, 2)
    rays = np.column_stack((rectified, np.ones(len(rectified)))) @ rot.T
    if not np.isfinite(rays).all() or np.any(rays[:, 2] >= -.15):
        raise ValueError("Камера или контур не направлены вниз")
    return np.float32(rays[:, :2] / -rays[:, 2:3])


def locate(plane, camera, span):
    hull = cv2.convexHull(plane).reshape(-1, 2)
    diameter = max(np.linalg.norm(hull - point, axis=1).max() for point in hull)
    depth = span / diameter
    return np.r_[camera[:2] + depth * centroid(plane), camera[2] - depth]


def closest(points, target, radius):
    return min((i for i, point in enumerate(points)
                if math.dist(point[:2], target[:2]) <= radius),
               key=lambda i: math.dist(points[i][:2], target[:2]), default=None)


def sweep(home, step):
    width, height = FIELD
    rows = math.ceil(height / step)
    ys = np.linspace(0, height, rows + 1)
    if home[1] > height / 2:
        ys = ys[::-1]
    start, end = (0, width) if home[0] <= width / 2 else (width, 0)
    for y in ys:
        yield start, y
        yield end, y
        start, end = end, start


class Camera:
    def __init__(self, drone, optical_frame):
        from cv_bridge import CvBridge
        from rclpy.duration import Duration
        from rclpy.node import Node
        from rclpy.time import Time
        from tf2_ros import Buffer, TransformException, TransformListener

        self.client = drone.camera()
        if self.client is None:
            raise RuntimeError("Нижняя камера Clover2 недоступна")
        self.info = self.client.get_camera_info()
        self.k = np.array(self.info.k).reshape(3, 3)
        self.d = np.array(self.info.d, dtype=float)
        if not np.isfinite(self.k).all() or min(self.k[0, 0], self.k[1, 1]) <= 0:
            raise RuntimeError("Нет калибровки нижней камеры")
        if not np.isfinite(self.d).all() or self.info.distortion_model not in (
                "", "plumb_bob", "rational_polynomial"):
            raise RuntimeError("Неподдерживаемая калибровка нижней камеры")
        self.node = Node("contest_monitor_tf")
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self.node, spin_thread=True)
        self.bridge = CvBridge()
        self.optical_frame = optical_frame
        self.clock = drone.get_clock()
        self.Time, self.Duration, self.TransformException = Time, Duration, TransformException
        self.last_stamp = -1

    def frame(self):
        deadline = time.monotonic() + 2.0
        reason = "нет свежих кадров /main_camera/camera/image_raw"
        while time.monotonic() < deadline:
            try:
                msg = self.client.get_image_msg(timeout=.20)
            except TimeoutError:
                continue
            stamp = self.Time.from_msg(msg.header.stamp)
            ns = stamp.nanoseconds
            age = (self.clock.now().nanoseconds - ns) * 1e-9
            if ns <= self.last_stamp or ns == 0 or not -.05 <= age < .60:
                time.sleep(.015)
                continue
            if (msg.width, msg.height) != (self.info.width, self.info.height):
                raise RuntimeError("Разрешения image_raw и camera_info различаются")
            frame = self.optical_frame or msg.header.frame_id
            try:
                tf = self.tf.lookup_transform(
                    "map", frame, stamp, timeout=self.Duration(seconds=.12)
                ).transform
            except self.TransformException as exc:
                reason = f"нет TF map → {frame} на момент кадра: {exc}"
                time.sleep(.015)
                continue
            rot = rotation(tf.rotation)
            unit_plane([self.k[:2, 2]], self.k, self.d, rot)
            center = np.array([tf.translation.x, tf.translation.y, tf.translation.z])
            if not np.isfinite(center).all():
                raise RuntimeError("Некорректная позиция камеры в map")
            self.last_stamp = ns
            return self.bridge.imgmsg_to_cv2(msg, "bgr8"), rot, center
        raise RuntimeError(reason)

    def scan_step(self, span):
        cx, cy = self.k[:2, 2]
        width, height = self.info.width, self.info.height
        sides = np.float32([(cx, 2), (cx, height-3), (2, cy), (width-3, cy)])
        rays = cv2.undistortPoints(sides.reshape(-1, 1, 2), self.k, self.d)
        edge = np.linalg.norm(rays.reshape(-1, 2), axis=1).min()
        step = min(.65, 1.5 * (edge - span / 2 - .07))
        if not math.isfinite(step) or step < .10:
            raise RuntimeError("Фигурка слишком велика для поля зрения на высоте 1 м")
        return step

    def observe(self, span, max_support):
        image, rot, camera = self.frame()
        found = []
        for contour in orange_contours(image):
            try:
                plane = unit_plane(contour, self.k, self.d, rot)
                if not matches_logo(plane * (1, -1)):
                    continue
                point = locate(plane, camera, span)
            except ValueError:
                continue
            x, y, z = point
            if (np.isfinite(point).all() and -.08 <= x <= FIELD[0] + .08
                    and -.08 <= y <= FIELD[1] + .08 and -.12 <= z <= max_support + .12):
                found.append((point, contour))
        return image, found


class Mission:
    def __init__(self, drone, camera, led, args, folder):
        self.drone, self.camera, self.led = drone, camera, led
        self.args, self.folder = args, folder
        self.cruise = 1.0 + args.max_support
        self.merge = min(.18, max(.10, args.span * .45))
        self.tracks = []
        self.objects = []
        self.started = None
        self.task = None
        self.active = False

    def pose(self):
        p = self.drone.get_position("map")
        xyz = np.array([p.x, p.y, p.z])
        if not np.isfinite(xyz).all():
            raise RuntimeError("Некорректная позиция дрона в map")
        return xyz

    def authority(self):
        if not self.drone.is_armed() or self.drone.flight_mode().upper() != "OFFBOARD":
            raise RuntimeError("Дрон вышел из OFFBOARD")

    def observe(self):
        self.authority()
        return self.camera.observe(self.args.span, self.args.max_support)

    def scan(self):
        _, detections = self.observe()
        used = set()
        for point, _ in detections:
            indices = [i for i in range(len(self.tracks)) if i not in used]
            i = closest([self.tracks[j][0] for j in indices], point, self.merge)
            if i is None:
                used.add(len(self.tracks))
                self.tracks.append((point, 1))
            else:
                j = indices[i]
                center, count = self.tracks[j]
                self.tracks[j] = (center + (point-center) / (count+1), count+1)
                used.add(j)

    def go(self, xy, z, survey=False):
        if self.active:
            self.authority()
        target = float(xy[0]), float(xy[1]), float(z)
        self.task = self.drone.navigate("map", x=target[0], y=target[1], z=target[2],
                                        speed=.45)
        deadline = time.monotonic() + 30.0
        while self.task.status.name in ("PENDING", "ACTIVE"):
            if time.monotonic() >= deadline:
                raise TimeoutError("Не достигнута точка маршрута")
            if survey:
                self.scan()
            else:
                if self.active:
                    self.authority()
                time.sleep(.05)
        if not self.task.wait(timeout=1):
            raise RuntimeError("Навигация прервана")
        self.task = None
        self.authority()
        self.active = True
        if math.dist(self.pose(), target) > .20:
            raise RuntimeError("Clover2 не подтвердил точку маршрута")

    def known(self, target):
        return closest([(o["x"], o["y"]) for o in self.objects], target,
                       self.merge) is not None

    def hover_height(self, point):
        if self.args.height_ref == "map":
            return 1.0
        return 1.0 + float(np.clip(point[2], 0, self.args.max_support))

    def match(self, target):
        image, observations = self.observe()
        i = closest([point for point, _ in observations], target, self.merge)
        return None if i is None else (image, *observations[i])

    def hold(self, target):
        deadline = time.monotonic() + 6.0
        began = None
        samples = []
        try:
            while time.monotonic() < deadline:
                result = self.match(target)
                if result is None:
                    if began is not None:
                        self.led.fill(*WHITE)
                        began = None
                        samples.clear()
                    continue
                image, point, contour = result
                pose = self.pose()
                if (math.dist(point[:2], pose[:2]) > .12
                        or abs(pose[2] - self.hover_height(point)) > .12):
                    return False
                now = time.monotonic()
                if began is None:
                    self.led.fill(*ORANGE)
                    began = time.monotonic()
                samples.append(point)
                if now - began >= 3.2 and len(samples) >= 3:
                    self.save(image, contour, np.median(samples, axis=0))
                    return True
        finally:
            self.led.fill(*WHITE)
        return False

    def visit(self, target):
        for _ in range(2):
            self.go(target, self.cruise)
            points = []
            for _ in range(3):
                result = self.match(target)
                if result is not None:
                    points.append(result[1])
            if len(points) < 2:
                continue
            target = np.median(points, axis=0)
            if self.known(target):
                return
            self.go(target, self.hover_height(target))
            confirmed = self.hold(target)
            if not confirmed:
                refined = self.match(target)
                if refined is not None:
                    target = refined[1]
            self.go(self.pose(), self.cruise)
            if confirmed:
                return
        print(f"Цель не подтвердилась у ({target[0]:.2f}, {target[1]:.2f})",
              file=sys.stderr, flush=True)

    def save(self, image, contour, center):
        if self.known(center):
            return
        number = len(self.objects) + 1
        name = f"object_{number}.jpg"
        cv2.drawContours(image, [contour], -1, (0, 255, 0), 2, cv2.LINE_AA)
        if not cv2.imwrite(str(self.folder / name), image):
            raise OSError(f"Не удалось сохранить {name}")
        self.objects.append(dict(id=number, color="orange", x=round(float(center[0]), 3),
                                 y=round(float(center[1]), 3), image=name))
        self.report("partial.json")
        print(f"Цель {number}: ({center[0]:.3f}, {center[1]:.3f})",
              file=sys.stderr, flush=True)

    def report(self, filename):
        report = dict(objects_count=len(self.objects), objects=self.objects,
                      flight_time_s=round(time.monotonic() - self.started))
        text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        tmp = self.folder / "report.tmp"
        tmp.write_text(text + "\n", encoding="utf-8")
        tmp.replace(self.folder / filename)
        return text

    def land(self):
        if not self.drone.land():
            raise RuntimeError("Clover2 отклонил команду посадки")
        deadline = time.monotonic() + 40.0
        while self.drone.is_armed():
            if time.monotonic() >= deadline:
                raise TimeoutError("После команды посадки моторы остались включены")
            time.sleep(.10)

    def run(self):
        home = self.pose()
        if self.drone.is_armed() or not self.drone.flight_mode():
            raise RuntimeError("Нужен подключённый автопилот с выключенными моторами")
        self.camera.frame()
        step = self.camera.scan_step(self.args.span)
        self.led.fill(*WHITE)
        self.started = time.monotonic()
        try:
            self.go(home, self.cruise)
            for xy in sweep(home, step):
                self.go(xy, self.cruise, survey=True)
                self.scan()
            pending = [point for point, count in self.tracks if count >= 2]
            while pending:
                pos = self.pose()
                i = min(range(len(pending)), key=lambda j: math.dist(pos[:2], pending[j][:2]))
                point = pending.pop(i)
                if not self.known(point):
                    self.visit(point)
            self.go(home, self.cruise)
            self.land()
            print(self.report("report.json"), flush=True)
            (self.folder / "partial.json").unlink(missing_ok=True)
        except (Exception, KeyboardInterrupt):
            try:
                if self.drone.is_armed() and self.drone.flight_mode().upper() == "OFFBOARD":
                    self.land()
                elif not self.drone.is_armed() and self.task is not None:
                    self.task.cancel()
            except Exception as error:
                print(f"Посадка после сбоя: {error}", file=sys.stderr, flush=True)
            print(self.report("partial.json"), flush=True)
            raise


def main():
    parser = argparse.ArgumentParser(description="Мониторинг полигона Клевер 5")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--photo", type=Path, help="Проверить детектор на снимке")
    mode.add_argument("--check", action="store_true", help="Проверить камеру, map и ленту")
    mode.add_argument("--fly", action="store_true", help="Выполнить автономный мониторинг")
    parser.add_argument("--span", type=float, help="Наибольший размер фигурки между краями, м")
    parser.add_argument("--max-support", type=float, help="Высота самой высокой опоры, м")
    parser.add_argument("--height-ref", choices=("surface", "map"), default="surface",
                        help="Откуда отсчитывать 1 м при зависании, по умолчанию от фигурки")
    parser.add_argument("--optical-frame", help="Оптический TF, если frame_id кадра неверен")
    args = parser.parse_args()
    if args.photo:
        image = cv2.imread(str(args.photo))
        if image is None:
            parser.error("Не удалось прочитать снимок")
        found = [c for c in orange_contours(image) if matches_logo(c)]
        cv2.drawContours(image, found, -1, (0, 255, 0), 2, cv2.LINE_AA)
        out = args.photo.with_name(args.photo.stem + "_detected.jpg")
        if not cv2.imwrite(str(out), image):
            raise OSError(out)
        print(f"{len(found)} {out}")
        return
    if args.fly:
        if (args.span is None or args.max_support is None
                or not math.isfinite(args.span) or not math.isfinite(args.max_support)
                or args.span <= 0 or args.max_support < 0):
            parser.error("Укажи --span и --max-support в метрах")
        if args.height_ref == "map" and args.max_support >= .85:
            parser.error("При высоте 1 м от карты не хватает просвета над опорой")

    from clover2 import Clover2

    drone = Clover2()
    camera = Camera(drone, args.optical_frame)
    led = drone.led()
    if led is None or not led.valid or led.led_count <= 0:
        raise RuntimeError("Светодиодная лента Clover2 недоступна")
    if args.check:
        image, _, _ = camera.frame()
        p = drone.get_position("map")
        if not all(map(math.isfinite, (p.x, p.y, p.z))) or not drone.flight_mode():
            raise RuntimeError("Нет позиции в map или связи с FCU")
        print(f"Камера {image.shape[1]}×{image.shape[0]}, "
              f"map ({p.x:.2f}, {p.y:.2f}, {p.z:.2f}), "
              f"FCU {drone.flight_mode()}, LED {led.led_count}")
        return
    folder = Path(mkdtemp(prefix="monitor_", dir=".")).resolve()
    print(f"Папка отчёта {folder}", file=sys.stderr, flush=True)
    Mission(drone, camera, led, args, folder).run()


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as error:
        sys.exit(f"Мониторинг остановлен: {error}")
