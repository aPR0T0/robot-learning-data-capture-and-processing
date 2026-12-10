"""rlcap: robot-learning data capture and processing.

    collect/    fast ALOHA-style bimanual teleop recording (leader -> follower, N cameras, HDF5 episodes)
    tracking/   human hand + finger tracking: Cartwheel Comic 4.6, Nano Banana 3 (Gemini), MediaPipe, synthetic
    retarget/   human hand -> parallel gripper (TCP pose + width) or dexterous hand joints
    export/     vlab-demo/2 bundles and generic rigs for robot-learning, LeRobot datasets

One-liners (see rlcap.api):

    from rlcap import api
    api.human_video_to_demo("hand.mp4", "runs/pick", tracker="cartwheel", robot="aloha_gripper")
    api.aloha_episode_to_demo("data/episode_0.hdf5", "runs/ep0")
"""

__version__ = "0.1.0"
