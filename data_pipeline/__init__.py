"""AI-Detector data pipeline (Member 1).

Modules:
    preprocessing - frame/audio extraction (shared with the backend)
    manifest      - scan raw datasets, labels, balancing
    split         - 80/20 video-level split
    augment       - training-only augmentation
    datasets      - PyTorch FrameDataset / AudioDataset (requires torch)

v2 (face crops + frames from the whole video, extra audio):
    frames               - YuNet face crop + frame sampling over the whole video
    build_frames_v2      - rebuild the frame dataset (same split as v1)  -> data_v2/
    add_videos           - more videos: unused raw, new datasets, social-media copies, AI-generated
    prepare_extra_audio  - In-the-Wild, FoR, MLAAD, unused FakeAVCeleb, codec copies, noise -> 16 kHz WAV
    verify_member1_v2    - PASS/FAIL checks before handing the data over
    copy_manifest_videos - move only the used videos to a new computer
"""
__version__ = "0.2.0"
