"""Source cells for tutorial 18. Run from this checkout with the experiment's Python 3.12 environment."""

from nbformat.v4 import new_code_cell as code, new_markdown_cell as md


def cells():
    return [
        md(
            """# 18. Follow one walking sequence from video to coordinates

A small box in the annotation identifies the person whose walk the dataset describes. In this notebook, we locate that box in the decoded image, estimate joints inside the box, and follow the positions of one ankle onto a shared clock. We first count uploads, because a single person can contribute many frames and many sequences."""
        ),
        code(
            """from pathlib import Path
import ast
import tempfile
import time
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from aaai_gait.draft04_cohort import ROOT, EXP, OUT, EXAMPLE, scan_interval, real_example
from aaai_gait.data import JOINTS, extract_sequence, file_sha256, load_pose
from aaai_gait.study_data import build_study_manifest
from ambient.pose.keypoint_extractor import SequenceKeypointExtractor

start = time.perf_counter()
manifest = build_study_manifest(ROOT)
summary = manifest.groupby('label').agg(uploads=('source_id','nunique'), sequences=('sequence_id','size'), annotated_frames=('n_frames','sum'))
display(summary)
print(f"{len(manifest):,} sequence files, {manifest.source_id.nunique()} distinct uploads and {manifest.n_frames.sum():,} annotated frames.")
assert (len(summary), len(manifest), manifest.source_id.nunique()) == (12, 1874, 348)"""
        ),
        md(
            """### Which recordings can be followed into the experiment?

The historical prediction study used poses with its original video fingerprints and quality rules. A later media manifest describes a different set of encodings. A matching upload name can lead to a different file, or even a container with no video stream. Compare the fingerprints and the outcomes of the decoding checks before using a local recording. The short panel takes one historically eligible sequence per recording. The full schedule considers every annotated interval and requires enough decoded time for a 32-sample window. Five marked images from each candidate interval were inspected for cuts, overlapping people, and assistance. Switches between these images remain possible."""
        ),
        code(
            """folders = pd.read_csv(OUT/'folders.csv').set_index('folder')
assert summary['uploads'].eq(folders.sources).all()
assert summary['sequences'].eq(folders.sequences).all()
focus = ['normal','parkinsons','stroke','cerebral palsy','myopathic']
seq = pd.read_csv(OUT/'sequences.csv', keep_default_na=False)
review = pd.read_csv(OUT/'focal_review_decisions.csv')
selected = folders.loc[focus, ['sources','sequences','media_sources','historical_eligible_sources','sample_sources']].copy()
selected['visually_aligned_with_clock_and_pose'] = review[review.included].groupby('label').source_id.nunique()
display(selected)
media = pd.read_csv(OUT/'media_sources.csv', keep_default_na=False)
focal_media = media[media.manifest_status.eq('available')]
print(len(focal_media), 'recorded as available in the focal media manifest.')
reconciliation = pd.read_csv(OUT/'encoding_reconciliation.csv', keep_default_na=False)
listed = reconciliation[reconciliation.manifest_status.eq('available')]
print(f"As found: {listed.as_found_decodable.sum()} decodable and {listed.as_found_manifest_match.sum()} fingerprint matches.")
print(f"After searching other paths: {listed.current_decodable.sum()} decodable and {listed.current_manifest_match.sum()} fingerprint matches.")
print(int(reconciliation.current_prediction_match.sum()), 'originals match the separate historical prediction registry.')
full = pd.read_csv(OUT/'full_focal_funnel.csv')
display(full.pivot(index='condition', columns='stage', values='uploads').loc[focus])
print('Each cell counts distinct uploads within one stage. Copies are combined at the recording-level endpoint.')
assert seq[seq.label.isin(focus)].source_id.nunique() == 103
assert seq.label.isin(focus).sum() == 666
display(seq.loc[seq.quarantined,['source_id','sequence_id','first_frame','last_frame']])"""
        ),
        md(
            """### Decode and inspect the original interval

The annotation calls this a right-side view. In the images, one walker approaches the camera at an angle. We inspected all 96 frames and saw a continuous walk without a visible helper or device. The first images fade in, and the detector missed the first three frames even though the decoder read them successfully. Each yellow rectangle follows the annotation, after scaling its coordinates to the size of this encoding. The two colored lines follow the joints on each leg where the estimator's confidence reaches 0.5."""
        ),
        code("""r = manifest[manifest.sequence_id.eq(EXAMPLE)].iloc[0]
trace = pd.read_csv(OUT/'example_trace.csv').iloc[0]
source = ROOT/trace.video_path
model = ROOT/'data/models/pose_landmarker_full.task'
assert file_sha256(source) == trace.video_sha256
ann = pd.read_csv(r.csv_path).sort_values('frame_num')
annotation_frames, seconds, frames = scan_interval(source, r.csv_path)
assert (np.diff(seconds)>0).all()
# An empty directory forces fresh inference for every annotated frame.
with tempfile.TemporaryDirectory() as pose_cache:
    output = extract_sequence(r, source, pose_cache, frame_number_base=1,
                              extractor=SequenceKeypointExtractor(), model_path=model)
    fresh = load_pose(output)
stored = load_pose(EXP/trace.pose_path)
print(f"{len(annotation_frames)} annotated frames, {fresh['decoded'].sum()} decoded, "
      f"{np.isfinite(fresh['raw_xy']).all(-1).any(-1).sum()} frames with landmarks.")
print('Largest pixel difference from the saved extraction:',
      round(float(np.nanmax(np.abs(fresh['raw_xy'] - stored['raw_xy']))), 4))
fig, axes = plt.subplots(1,3,figsize=(11,3.2),layout='constrained')
for ax, (i, frame) in zip(axes, frames):
    ax.imshow(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
    for side, color in [([23,25,27,29,31],'#38ef86'),([24,26,28,30,32],'#ea65db')]:
        leg = fresh['raw_xy'][i,side].copy()
        leg[fresh['confidence'][i,side] < .5] = np.nan
        ax.plot(leg[:,0],leg[:,1],color=color,linewidth=1.3)
    ax.set_title(f"CSV frame {annotation_frames[i]} · {seconds[i]:.2f} s")
    ax.axis('off')
plt.show()"""),
        md(
            """### Check the crop and the frame number

OpenCV begins counting frames at zero. The CSV starts at one. The adapter subtracts one when it seeks the image, expands the person box by five percent on each edge, and calls the pose extractor on that crop. Adding the crop origin to the estimated coordinates returns the joint to full-frame pixels. We repeat those operations for the middle image so that the coordinate units are visible."""
        ),
        code("""i = len(ann)//2
row = ann.iloc[i]
capture = cv2.VideoCapture(str(source))
capture.set(cv2.CAP_PROP_POS_FRAMES, int(row.frame_num)-1)
ok, image = capture.read()
capture.release()
assert ok
height, width = image.shape[:2]
box, info = ast.literal_eval(row.bbox), ast.literal_eval(row.vid_info)
sx, sy = width/info['width'], height/info['height']
left = max(0,int(np.floor((box['left']-.05*box['width'])*sx)))
top = max(0,int(np.floor((box['top']-.05*box['height'])*sy)))
right = min(width,int(np.ceil((box['left']+1.05*box['width'])*sx)))
bottom = min(height,int(np.ceil((box['top']+1.05*box['height'])*sy)))
pose = SequenceKeypointExtractor().extract_from_image(
    cv2.cvtColor(image[top:bottom,left:right],cv2.COLOR_BGR2RGB), model_path=str(model))
kp = next(k for k in pose.keypoints if k.id==27)
pixel = np.array([kp.x+left,kp.y+top])
print(f'CSV frame {row.frame_num} → decoder index {row.frame_num-1}.')
print(f'The decoded image is {width} × {height} pixels. The crop begins at ({left}, {top}).')
print(f'Left ankle in the crop ({kp.x:.2f}, {kp.y:.2f}); in the full image ({pixel[0]:.2f}, {pixel[1]:.2f}).')
np.testing.assert_allclose(pixel, fresh['raw_xy'][i,27], atol=.25)
print(f'Confidence {kp.confidence:.3f}.')"""),
        md(
            """### Trace four samples into one joint token

The sixteen joints include both shoulders, elbows, wrists, hips, knees, ankles, heels, and forefeet. We discard coordinates below the confidence threshold and points outside the decoded image bounds. Resampling interpolates only between adjacent valid frames on the decoded clock. For each window, the hips give the pelvis midpoint at each sample. The median shoulder-to-pelvis distance from the first sixteen samples supplies one scale. A coordinate is now expressed in torso lengths. A token for one joint requires valid positions at all four sample times.

The artificial gap is introduced later. The pose record retains the raw coordinates and confidence, which allows the subsequent notebooks to keep missing observations, hidden answers, and repairs in separate arrays."""
        ),
        code(
            """window_px, normalized, target_times = real_example()
joint = JOINTS.index(27)
patches = normalized[:,joint].reshape(8,4,2)
usable = np.isfinite(patches).all(axis=(1,2))
left_idx = np.searchsorted(seconds, target_times, side="right").clip(1,len(seconds)-1)-1
right_idx = left_idx+1
right_weight = (target_times-seconds[left_idx])/(seconds[right_idx]-seconds[left_idx])
middle = len(ann)//2
uses_middle = ((left_idx==middle)|(right_idx==middle)).reshape(8,4).any(axis=1)
p = int(np.flatnonzero(usable & uses_middle)[0])
idx = np.arange(4*p,4*p+4)
display(pd.DataFrame({'time_s':target_times[idx], 'CSV_frame_before':annotation_frames[left_idx[idx]],
                      'CSV_frame_after':annotation_frames[right_idx[idx]], 'weight_on_after':right_weight[idx], 'x_pixels':window_px[idx,joint,0],
                      'y_pixels':window_px[idx,joint,1], 'x_torso_lengths':normalized[idx,joint,0],
                      'y_torso_lengths':normalized[idx,joint,1]}))
print(f'BlazePose landmark 27 maps to column {joint} (zero-based). Four consecutive samples form patch {p}.')
print(f'Elapsed seconds including fresh pose estimation: {time.perf_counter()-start:.1f}.')"""
        ),
    ]
