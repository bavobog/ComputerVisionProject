KITTI odometry data for IMLS-SLAM
=================================

Everything in this directory except this file is downloaded and ignored by git.

Source: the KITTI odometry benchmark, https://www.cvlibs.net/datasets/kitti/eval_odometry.php
The files come from the official zips on the KITTI mirror:

  https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_velodyne.zip  (Velodyne scans, 85 GB)
  https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_calib.zip     (calibration, 0.6 MB)
  https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_poses.zip     (ground-truth poses, 1.3 MB)

tools/fetch_kitti.py reads single files out of these zips with HTTP range requests, so it never
downloads a whole zip. For a sequence NN it writes:

  data/kitti/NN/velodyne/000000.bin ...  one scan per frame, only the frames you ask for (about 2 MB each)
  data/kitti/NN/calib.txt                camera projections and Tr, the Velodyne to camera 0 transform
  data/kitti/NN/poses.txt                ground truth in the camera 0 frame, sequences 00 to 10 only

Download steps, from the project root:

  1. Install python3. The fetch script needs no other package.
  2. Fetch the first 200 frames of sequence 00 with its calibration and ground truth:
       python3 tools/fetch_kitti.py --seq 0 --frames 0:200
     or, with just installed:
       just data 0 0:200
  3. Leave out --frames to fetch the whole sequence (4541 frames, about 9 GB for sequence 00).

If you already have frames in ~/.cache/imls-slam, link them instead of fetching again:

  ln -s ~/.cache/imls-slam/kitti data/kitti

A rerun downloads only the files that are missing. Set IMLS_DATA to make `just data` use another
directory.
