#!/usr/bin/env python3

'''
This script records video from an Azure Kinect camera, tracks specific points on a human arm and a robot using the CoTracker model,
and saves the processed video along with a CSV file containing 3D coordinates and calculated angles.
Mainly used to report Transformation matrices Tac, Tbc, and Tab between arm and robot.
Does not use ROS functionality.
'''


import os
import cv2
import math
import time
import torch
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from cotracker.utils.visualizer import Visualizer, read_video_from_path, draw_line, draw_circle
from cotracker.predictor import CoTrackerPredictor
from pyk4a import PyK4A, Config, ColorResolution, DepthMode
from spatialmath import SE3
from scipy.spatial.transform import Rotation as R_scipy

# New improts for ROS communication
import rospy
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Bool
from scipy.spatial.transform import Rotation as SciRot
import threading


_start_event = threading.Event()
def start_callback(msg: Bool):
    if msg.data:
        rospy.loginfo("Start signal received.")
        _start_event.set()
    else:
        rospy.loginfo("Stop signal received.")
        _start_event.clear()    


def publish_Tab(pub, T, frame_id="camera"):
    T = np.asarray(T, dtype=float)
    if T.shape != (4, 4):
        rospy.logwarn("[kw_semilive] publish_tab_from_T: T is not 4x4")
        return
    t = T[:3, 3].astype(float)
    quat_xyzw = SciRot.from_matrix(T[:3, :3]).as_quat()  # [x,y,z,w]

    msg = PoseStamped()
    msg.header.stamp = rospy.Time.now()
    msg.header.frame_id = frame_id
    msg.pose.position.x = float(t[0])
    msg.pose.position.y = float(t[1])
    msg.pose.position.z = float(t[2])
    msg.pose.orientation.x = float(quat_xyzw[0])
    msg.pose.orientation.y = float(quat_xyzw[1])
    msg.pose.orientation.z = float(quat_xyzw[2])
    msg.pose.orientation.w = float(quat_xyzw[3])

    pub.publish(msg)
    rospy.loginfo("[kw_semilive] Published /tab_pose")

# --- load CoTracker model and visualizer once to reuse across videos ----
# region
device = 'cuda' if torch.cuda.is_available() else 'cpu'
_model_checkpoint = os.path.join('./checkpoints/scaled_offline.pth')
print(f"Loading CoTracker model on {device} from {_model_checkpoint} ...")
_model = CoTrackerPredictor(checkpoint=_model_checkpoint).to(device)
# create one Visualizer instance to reuse
_vis = Visualizer(save_dir="./videos", pad_value=0, linewidth=2)
print("Model and visualizer loaded.")
# endregion

# Record video from Azure Kinect
def record_video(output_dir, duration, video_index = 1):
    # Initialize the Azure Kinect camera
    k4a = PyK4A(
        Config(
            color_resolution=ColorResolution.RES_1080P,
            depth_mode=DepthMode.NFOV_UNBINNED,
            synchronized_images_only=True
        )
    )    
    k4a.start()

    # Define the codec and create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    timestamp = int(time.time())
    output_path = os.path.join(output_dir, f"video_{video_index}.mp4")
    out = cv2.VideoWriter(output_path, fourcc, 30.0, (1920, 1080))

    depth_frames = []

    start_time = time.time()
    print("recording")
    while time.time() - start_time < duration:
        capture = k4a.get_capture()

        frame = capture.color
        print("RAW frame shape from k4a =", frame.shape)

        depth = capture.transformed_depth   #not using capture.depth because im mapping color to depth
    
        if frame is None:
            print("Error: Could not read frame from camera.")
            continue
        # Convert the frame to BGR for OpenCV
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        out.write(frame)
        depth_frames.append(depth)

    # Release everything if job is finished
    k4a.stop()
    out.release()
    print(f"Video saved to {output_path}")

    depth_path = output_path.replace("video_", "depth_").replace(".mp4", ".npy")
    np.save(depth_path, np.array(depth_frames))
    print(f"Depth data saved to {depth_path}")

    return output_path

# Draw arrow function requires PIL and two 2D pixel coordinates
def draw_arrow_pil(img_pil, start_xy, end_xy, color=(255,0,0), width=2, head_length=12, head_width=8):

    draw = ImageDraw.Draw(img_pil)

    x0, y0 = float(start_xy[0]), float(start_xy[1])
    x1, y1 = float(end_xy[0]), float(end_xy[1])
    dx = x1 - x0
    dy = y1 - y0
    L = math.hypot(dx, dy)
    if L < 1e-6:
        # nothing to draw
        return img_pil

    # Shaft length used for drawing line (so head doesn't double-draw)
    # Make sure head_length is not longer than the line
    hl = min(head_length, L * 0.6)
    # base point of the arrowhead (point on shaft where triangle starts)
    bx = x1 - (dx / L) * hl
    by = y1 - (dy / L) * hl

    # compute normalized perpendicular vector for head width
    ux = -dy / L
    uy = dx / L

    # two base corners of the triangular head
    left_x = bx + ux * head_width
    left_y = by + uy * head_width
    right_x = bx - ux * head_width
    right_y = by - uy * head_width

    # draw shaft line from start to base (so arrowhead not overlapped)
    draw.line([(x0, y0), (bx, by)], fill=color, width=width)

    # draw the triangular head
    draw.polygon([(x1, y1), (left_x, left_y), (right_x, right_y)], fill=color)

    return img_pil

# Build a R matrix from 2D pixel points based on camera frame
def planar_arm_rotation_from_pixels(point1_px, point2_px, enforce_right_handed=True, eps=1e-9):
    u1, v1 = float(point1_px[0]), float(point1_px[1])
    u2, v2 = float(point2_px[0]), float(point2_px[1])

    dx = u1 - u2
    dy = v1 - v2
    norm = math.hypot(dx, dy)
    if norm < eps:
        return None

    # x in camera coords (planar, z=0). Normalize.
    x_cam = np.array([dx / norm, dy / norm, 0.0], dtype=float)

    # z is camera forward (out of image)
    z_cam = np.array([0.0, 0.0, 1.0], dtype=float)

    # choose y: by default right-handed: y = z x x  (this is the CCW perp)
    # If you truly want CW perp (image plane), set enforce_right_handed=False
    if enforce_right_handed:
        y_cam = np.cross(z_cam, x_cam)   # = (-dy, dx, 0)/norm  -> CCW perp
    else:
        # CW perp: (-y, x) rotated opposite -> cross(x, z)
        y_cam = np.cross(x_cam, z_cam)   # = (dy, -dx, 0)/norm -> CW perp

    # normalize y (should already be unit length but safe)
    y_norm = np.linalg.norm(y_cam)
    if y_norm < eps:
        return None
    y_cam = y_cam / y_norm

    # assemble R: columns are x,y,z expressed in camera coordinates
    R = np.column_stack((x_cam, y_cam, z_cam))
    return R

# Build T Matrix from R and translational position P
def build_transformation_matrix(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t.flatten()
    return T

# copying process from kw_test.py line tracing with prerecorded video
def process_video(video_path, video_index, initial_points=None,model=_model,vis=_vis):
    # load video and push to device once
    video = read_video_from_path(video_path)
    if video is None:
        raise RuntimeError(f"Video failed to load or was None at {video_path}")
    video = torch.from_numpy(video).permute(0, 3, 1, 2)[None].float()
    device_local = 'cuda' if torch.cuda.is_available() else 'cpu'
    video = video.to(device_local)

    if video_index == 1:
        points = select_points()
    else:
        points = initial_points

    queries = torch.tensor([
        [0, points[0][0], points[0][1]],
        [0, points[1][0], points[1][1]],
        [0, points[2][0], points[2][1]],
        [0, points[3][0], points[3][1]],  #robot base
    ]).float()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        queries = queries.cuda()

    pred_tracks, pred_visibility = model(video, queries=queries[None])

    depth_path = video_path.replace("video_", "depth_").replace(".mp4", ".npy")
    depth_frames = np.load(depth_path)

    k4a = PyK4A(Config(color_resolution=ColorResolution.RES_1080P, depth_mode=DepthMode.NFOV_UNBINNED))
    
    k4a.start()
    # Get intrinsics for 3D projection (this allows me to measure 2D position at various depths, px to meters)
    calib = k4a.calibration
    intrinsics = calib.get_camera_matrix(0)
    #fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    fx, fy = 1050.0, 1050.0
    print("Camera intrinsics: \n", intrinsics)
    #cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    cx = 960.0
    cy = 540.0
    # Raw camera intrinsics
    k4a.stop()

    csv_data = []

    # returns 3D point in camera coords (meters) given pixel coordinate (x,y) and depth (m)
    def depthproject(x,y,depth):
        X = (x - cx) * depth / fx
        Y = (y - cy) * depth / fy
        Z = depth
        return X, Y, Z

    for t in range(pred_tracks.shape[1]):
        frame = video[0, t].permute(1, 2, 0).cpu().numpy() / 255
        frame = (frame * 255).astype(np.uint8)  # Ensure the frame is in uint8 format
        # print("image shape w/h:", frame.shape[1],frame.shape[0])
        # Extract predicted points (pixel) for this frame
        point1 = pred_tracks[0, t, 0].cpu().numpy()
        point2 = pred_tracks[0, t, 1].cpu().numpy()
        point3 = pred_tracks[0, t, 2].cpu().numpy()
        robot_base = pred_tracks[0, t, 3].cpu().numpy()

        # Draw on frame for human arm
        # region
        frame_pil = Image.fromarray(frame)
        # line connect shoulder to elbow 
        frame_pil = draw_line(frame_pil, point2, point3, color=(255, 255, 0), linewidth=1)
        # arrow from elbow to wrist
        frame_pil = draw_arrow_pil(frame_pil, start_xy=point2, end_xy=point1, color=(255,0,0), width=2, head_length=14, head_width=8)        # Arrow for x-axis
        # Compute direction vector from P2 → P1
        dx = point1[0] - point2[0]
        dy = point1[1] - point2[1]

        # Get the secondary perpendicular direction for y-axis
        norm = math.hypot(dx, dy)
        if norm > 1e-6:
            dx /= norm
            dy /= norm

            # Rotate 90° clockwise in image plane
            perp_dx = -dy
            perp_dy = dx
            arrow_length = 50  # pixels, adjust as needed
            # Compute endpoint of perpendicular arrow
            perp_end = (point2[0] + perp_dx * arrow_length, point2[1] + perp_dy * arrow_length)
            # Draw perpendicular arrow starting at P2 (z-axis)
            frame_pil = draw_arrow_pil(frame_pil, start_xy=point2, end_xy=perp_end, color=(0, 0, 255), width=2,head_length=14,head_width=8)
        # endregion
        if t == 0:
           point1_initial = point1


        #calculate angle between 2 lines that share a common point ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ (NEED EDITING) ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # region
        vec1x = 1045-1045
        vec1y = 400-100
        vec2x = point3[0]-point1[0]
        vec2y = point3[1]-point1[1]
        #dot product
        dot_product = vec1x * vec2x + vec1y * vec2y
        #magnitude
        mag1 = (vec1x**2 + vec1y**2)**0.5
        mag2 = (vec2x**2 + vec2y**2)**0.5
        #angle in degrees
        angle = np.degrees(np.arccos(dot_product / (mag1 * mag2)))
        #if angle is nan, set it to 0
        if np.isnan(angle):
            angle = 0
        # endregion
        
        # get depth values at those pixel locations
        depth1 = depth_frames[t][int(point1[1]), int(point1[0])]
        depth2 = depth_frames[t][int(point2[1]), int(point2[0])]
        depth3 = depth_frames[t][int(point3[1]), int(point3[0])]
        depth4 = depth_frames[t][int(robot_base[1]), int(robot_base[0])]
        # human arm points in meters
        X1, Y1, Z1 = depthproject(point1[0], point1[1], depth1)
        X2, Y2, Z2 = depthproject(point2[0], point2[1], depth2)
        print("X2, Y2, Z2 =", X2, Y2, Z2)
        X3, Y3, Z3 = depthproject(point3[0], point3[1], depth3)
        X4, Y4, Z4 = depthproject(robot_base[0], robot_base[1], depth4)
        print("Robot base X4, Y4, Z4 =", X4, Y4, Z4)
        depth_scale = 1e-3  # set to 1.0 if your depth is already in meters; use 1e-3 if depth in mm

        # convert to numpy vectors (meters) in camera frame
        P1 = np.array([X1, Y1, Z1], dtype=float) * depth_scale
        P2 = np.array([X2, Y2, Z2], dtype=float) * depth_scale
        P4 = np.array([X4, Y4, Z4], dtype=float) * depth_scale
        #print(P4)
        # Building Tac and Tbc matrices
        # region 
        Rac = planar_arm_rotation_from_pixels(point1_px=point1, point2_px=point2, enforce_right_handed=True)
        # swap second and third rows to match camera coordinate system
        Rac[1,:], Rac[2,:] = -Rac[2,:].copy(), Rac[1,:].copy()
        # print("Rac=\n", Rac)
        tempP2 = P2.copy()
        P2[1] = tempP2[2]
        P2[2] = tempP2[1]
        # print("P2 is at: ", P2)
        Tac = build_transformation_matrix(Rac, P2)
        Tac = SE3(Tac)

        Rbc = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])  # FIXED rotation from robot base to camera frame
        # PB_bc second value = P4 3rd value, 
        tempP4 = P4.copy()
        P4[0] = -tempP4[0]
        P4[1] = -tempP4[2]
        P4[2] = tempP4[1]
        P4[0] = P4[0] + .07
        # t_bc = Rbc.dot(P4)
        # t_bc[2] = -t_bc[2]
        # t_bc[0] = -P4[0]
        # t_bc[1] = -P4[1]
        #print("t_bc: ", t_bc) # expect [+x, -y, +z]
        Tbc = build_transformation_matrix(Rbc, P4)
        # print("new P4: ", P4)
        Tbc = SE3(Tbc)
        print("Tac" "=\n", Tac)
        print("Tbc" "=\n", Tbc)
        Tab = Tac * Tbc.inv()
        print("Tab" "=\n", Tab)
        
        # endregion
        
        csv_data.append([X1, Y1, Z1, X2, Y2, Z2, X3, Y3, Z3, X4, Y4, Z4, angle])

        # print (f"Frame {t}: Angle: {angle}")
        frame = np.array(frame_pil)
        video[0, t] = torch.from_numpy(frame).permute(2, 0, 1).float()
    

    vis.visualize(video.cpu(), pred_tracks.cpu(), pred_visibility.cpu(), query_frame=0, filename=f'line_tracing_{video_index}')
    print("Visualization complete")
    #exporting csv data file.
    csv_path = video_path.replace("video_", "line_tracing_").replace(".mp4", ".csv")
    df = pd.DataFrame(csv_data, columns=['X1', 'Y1', 'Z1', 'X2', 'Y2', 'Z2', 'X3', 'Y3', 'Z3', 'X4', 'Y4', 'Z4', 'angle'])
    df.to_csv(csv_path, index=False)
    print(f"CSV data saved to {csv_path}")

    visibility_path = video_path.replace("video_", "visibility_").replace(".mp4", ".npy")
    np.save(visibility_path, pred_visibility.cpu().numpy())
    print(f"Visibility data saved to {visibility_path}")
    try:
        Tab_mat = np.asarray(Tab.A)
    except Exception:
        Tab_mat = np.asarray(Tab)
    points_out = [point1, point2, point3, robot_base]
    return points_out, Tab_mat

# Select initial points for arm and robot
def select_points():
    #Panda Robot arm
    point1 = (820, 600)    #wrist 
    point2 = (840, 600)    #elbow
    point3 = (860, 600)    #shoulder

    #Robot Base and End Effector
    # robot_base = (400, 930)
    robot_base = (475, 925)

    return torch.tensor([point1, point2, point3, robot_base])

def main_loop(record_duration, output_dir="./videos"):
    """
    Main loop: record -> process -> publish /tab_pose -> wait for /start_record True.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Initialize ROS node and pub/sub
    # NOTE: If you launched rospy elsewhere in the process, init_node will throw; ignore that case.
    try:
        rospy.init_node("kw_semilive_pc_node", anonymous=True)
    except rospy.ROSException:
        # node already initialized
        pass

    tab_pub = rospy.Publisher("/tab_pose", PoseStamped, queue_size=1)
    rospy.Subscriber("/start_record", Bool, start_callback)

    video_index = 1
    initial_points = None

    rospy.loginfo("[kw_semilive] Starting main loop (record/process/publish). Press Ctrl-C to stop.")

    while not rospy.is_shutdown():
        video_filename = os.path.join(output_dir, f"video_{video_index}.mp4")
        print("Recording video:", video_filename)
        # 1) Record (blocking)
        curr_video = record_video(output_dir, duration = 3, video_index=video_index)
        
        # 2) Process (should return points and Tab 4x4)
        res = process_video(curr_video, video_index=video_index, initial_points=initial_points)
        if isinstance(res, tuple) and len(res) == 2:
            points_out, Tab_mat = res
        else:
            # if your process_video returns only Tab, handle it
            try:
                Tab_mat = np.asarray(res)
                points_out = None
            except Exception:
                rospy.logerr("[kw_semilive] process_video returned unexpected result")
                Tab_mat = None

        # Update initial points if you use them
        initial_points = points_out

        # 3) Publish Tab (if available)
        if Tab_mat is not None:
            publish_Tab(tab_pub, Tab_mat, frame_id="camera")
        else:
            rospy.logwarn("[kw_semilive] No Tab to publish for this video.")

        # 4) WAIT for /start_record True from NUC
        rospy.loginfo("[kw_semilive] Waiting for /start_record=True from NUC before recording next video ...")
        _start_event.clear()
        # Block until event set or ROS shutdown. Use a short timeout to allow ctrl-c to work.
        while not rospy.is_shutdown():
            if _start_event.wait(timeout=0.1):
                break
        if rospy.is_shutdown():
            break

        video_index += 1
        rospy.sleep(0.01)  # small pause

    rospy.loginfo("[kw_semilive] main_loop exiting.")



if __name__ == "__main__":
    try:
        main_loop(record_duration=3.0, output_dir="./videos")
    except rospy.ROSInterruptException:
        pass

    #0.29995251 0.722      0.02142194
    # 0.18522995 0.426      0.01014161
