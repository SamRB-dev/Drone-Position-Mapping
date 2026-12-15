# Project #2 — Multi-View Drone Detection, Tracking and Localization

**Planning window:** 16 December 2026 – 14 January 2027  
**Simulator:** CARLA-AIR  
**Initial setup:** Three synchronized, calibrated cameras  
**Existing detector:** Faster R-CNN (ResNet-50 + FPN), reused as the initial baseline  
**Stack:** Python, PyTorch/Torchvision, OpenCV

> This is an engineering plan. Confirm the installed CARLA-AIR version, APIs, ground-truth fields and hardware before implementation. Version-specific commands are intentionally not assumed.

## 1. Project objective

Build and evaluate a simulated multi-camera system that detects a drone in three camera views, associates observations of the same drone, estimates its 3D world position, and tracks that position over time. Investigate knowledge distillation/self-distillation to reduce model complexity while preserving useful perception performance.

The project is more than running a detector three times: it requires synchronized observations, cross-view association, calibrated geometry, 3D estimation, temporal tracking and evaluation against simulator ground truth.

### Research questions

1. How well does the existing detector perform on CARLA-AIR images?
2. How accurately can three calibrated views triangulate the drone's 3D position?
3. How do camera baseline, viewing angle, distance, occlusion and synchronization affect localization?
4. Does three-view geometry improve robustness over two-view geometry?
5. Can a distilled student preserve detection quality while reducing inference cost?
6. If time permits, can multi-view teacher information improve the student?

### Scope

**Core (must finish):** three-camera capture; synchronization and calibration; detector inference; cross-view association; triangulation; temporal tracking; ground-truth evaluation; code and documentation.

**Extension:** learned multi-view feature fusion, knowledge/self-distillation, robustness to changed camera configurations.

**Not a prerequisite:** real-world flight deployment, full 3D surface reconstruction, multi-drone tracking, or reproducing complete pedestrian-specific architectures.

## 2. Requirements

| ID | Requirement | Acceptance evidence | Priority |
|---|---|---|---|
| FR-01 | Spawn/configure one drone actor. | Repeatable scenario and actor transform. | Must |
| FR-02 | Configure three non-collinear cameras with overlapping views. | Saved configuration and sample frames. | Must |
| FR-03 | Capture all views at a common simulation tick. | Matching frame IDs/timestamps. | Must |
| FR-04 | Obtain camera intrinsics and extrinsics. | Calibration file and projection sanity test. | Must |
| FR-05 | Run the same Faster R-CNN checkpoint on each view. | Boxes, scores, labels and latency per camera. | Must |
| FR-06 | Associate detections of the same drone across views. | Validated correspondence results. | Must |
| FR-07 | Triangulate 3D position from valid views. | XYZ estimate, reprojection error and validity flag. | Must |
| FR-08 | Compare estimates with simulator ground truth. | Position-error tables and plots. | Must |
| FR-09 | Track the 3D position over time. | Trajectory and missing-detection handling. | Must |
| FR-10 | Save images, calibration, detections, estimates and metadata. | Documented dataset format. | Must |
| FR-11 | Compare one-, two- and three-camera settings. | Results on identical scenario frames. | Should |
| FR-12 | Train/evaluate a distilled student. | Teacher/student quality and efficiency comparison. | Research target |

### Non-functional requirements

- Reproducible runs: record simulator, Python, PyTorch/Torchvision and checkpoint versions.
- Traceability: every result links to scenario, frame, camera configuration and model.
- Coordinate consistency: define one world-coordinate convention and document transform directions.
- Robustness: missing detections must not silently produce fabricated positions.
- Performance: measure latency/FPS on stated hardware; do not assume real-time operation.
- Data integrity: preserve raw frames and ground truth.
- Modularity: separate capture, detection, association, geometry, tracking and evaluation.

### Day-1 assumptions to verify

1. CARLA-AIR exposes sensor frames and actor transforms.
2. All three cameras can be sampled on a common simulation tick.
3. Intrinsics and extrinsics can be retrieved or computed.
4. Drone actor ID and ground-truth position are accessible.
5. The current checkpoint, class mapping and preprocessing are available.
6. The installed Torch/Torchvision versions can load the model.

Record any failed assumption and agree on a fallback immediately.

## 3. Proposed system architecture

```text
CARLA-AIR scenario
  ├── Camera 1 RGB + timestamp + calibration
  ├── Camera 2 RGB + timestamp + calibration
  ├── Camera 3 RGB + timestamp + calibration
  └── Drone ground-truth pose + timestamp
                 |
       Synchronized frame bundle
                 |
    Shared Faster R-CNN weights on each view
                 |
      Per-camera boxes / scores / labels
                 |
          Cross-view association
                 |
       Calibrated multi-view triangulation
                 |
       3D position + reprojection residual
                 |
        Temporal tracking / filtering
                 |
      Evaluation against ground truth
                 |
       Optional teacher/student training
```

### Reuse the current model

Use the existing Faster R-CNN + ResNet-50 + FPN checkpoint as the first detector baseline. Apply the same model weights independently to all three synchronized images. This establishes consistent per-view detections before introducing any learned multi-view fusion. Keep preprocessing, confidence thresholds and class mapping identical across cameras.

Do not train three unrelated detectors for the initial experiment: it adds avoidable variation and complicates comparison.

## 4. Geometry and triangulation

For camera (i), define its intrinsic matrix (K_i), world-to-camera rotation (R_i), and translation (t_i). Its projection matrix is:

[
P_i = K_i [R_i mid t_i]
]

For a world point (X) (homogeneous coordinates) and its image observation (u_i):

[
u_i sim P_i X
]

With corresponding observations from at least two calibrated cameras, estimate (X) using a linear triangulation method such as DLT, then refine or validate it using reprojection error. The third camera provides redundancy and a consistency check.

**Important limitation:** the center of a detected bounding box is not guaranteed to correspond to the same physical point on the drone in every view. Perspective, drone orientation, partial occlusion and box tightness can shift that center. Start with box centers as a baseline, but quantify the error. Use a simulator-projected reference point for geometry debugging, and consider keypoints or a more stable object reference point if box-center bias is material.

Every triangulated sample should include:
- estimated world XYZ;
- contributing camera IDs and image points;
- reprojection error per camera and aggregate error;
- positive-depth/cheirality validity;
- synchronization/frame identifiers;
- an explicit validity flag (invalid observations must not be silently treated as positions).

Keep coordinate conventions explicit: image origin and axis directions, camera optical axes, world axes, units, and transform direction. A transform-direction mistake can produce plausible-looking but incorrect results.

## 5. CARLA-AIR setup and data acquisition

### Initial scene

1. Inspect the installed CARLA-AIR version and its example scenarios/API.
2. Spawn one drone and configure three cameras with overlapping views and a non-degenerate baseline.
3. Configure fixed sensor parameters (resolution, field of view, frame rate/tick settings).
4. Capture all camera images on the same simulation frame/tick.
5. Retrieve or compute each camera's intrinsics and world/camera extrinsics.
6. Save the drone's ground-truth world position for each captured frame.
7. Run a short capture and verify image timestamps, actor pose timestamps and calibration consistency before collecting a larger dataset.

No exact CARLA-AIR Python API calls are prescribed here because they must be matched to the installed version.

### Suggested data layout

```text
data/
  raw/
    scenario_001/
      frames/
        camera_0/
        camera_1/
        camera_2/
      calibration/
        camera_0.json
        camera_1.json
        camera_2.json
      ground_truth.csv
      metadata.json
  processed/
    detections/
    associations/
    triangulation/
    tracking/
```

Store frame IDs and timestamps with every observation. Save camera calibration and scenario configuration alongside the data, not in an unrelated notebook.

### Camera placement

Choose a non-collinear arrangement with useful overlap and distinct viewing angles. Avoid placing all cameras at nearly the same optical center or with nearly parallel/degenerate geometry. Begin with a simple stationary rig; vary baseline and orientation only after the pipeline passes a sanity test.

## 6. 30-day development roadmap

| Phase | Dates | Work | Exit criterion |
|---|---|---|---|
| 0. Environment audit | 16 Dec | Inspect CARLA-AIR, Python/PyTorch, detector checkpoint, APIs and GT access. | Version/API notes and a minimal scene run. |
| 1. Camera rig and capture | 17–19 Dec | Configure three cameras, synchronization, calibration and sample data capture. | Repeated synchronized triplets with valid calibration. |
| 2. Detector integration | 20–22 Dec | Load existing Faster R-CNN; run all views; save boxes/scores/latency. | Reproducible per-camera detections. |
| 3. Triangulation | 23–27 Dec | Implement projection matrices, association for controlled single-drone frames, DLT and reprojection checks. | 3D estimates compared with GT on a small sequence. |
| 4. Association and tracking | 28 Dec–1 Jan | Handle missed detections, cross-view matching and temporal filtering. | Stable trajectory on a repeatable scenario. |
| 5. Controlled experiments | 2–5 Jan | Evaluate 1/2/3 cameras, distance, baseline, angle and occlusion. | Result tables, plots and failure analysis. |
| 6. Knowledge distillation | 6–9 Jan | Only if core pipeline is stable: define teacher/student, train and measure quality/efficiency. | Student comparison or documented reason to defer. |
| 7. Final evaluation and handover | 10–14 Jan | Repeat experiments, clean code, document setup, limitations and results. | Reproducible deliverable and final report. |

### Daily operating rule

At the end of every work session, record:
- what now works (with command/run/commit evidence);
- what failed and the observed error;
- one measurable result;
- the next smallest task;
- any assumptions invalidated.

Protect the core pipeline. Distillation is explicitly conditional: do not sacrifice working synchronized capture, triangulation or GT evaluation to begin it early.

## 7. Learning roadmap

Study each concept immediately before the implementation milestone that needs it.

### Detection and deep learning

- Neural network training basics: forward pass, loss, backpropagation, optimizers and overfitting.
- CNN feature extraction and receptive fields.
- ResNet residual connections.
- Feature Pyramid Networks (FPN) and multi-scale features.
- Faster R-CNN pipeline: Region Proposal Network (RPN), RoI Align, classification/regression heads.
- IoU, confidence thresholds, NMS, precision/recall, AP and mAP.
- Inference mode, preprocessing and latency measurement.

### Multi-view geometry

- Pinhole camera model and perspective projection.
- Intrinsic/extrinsic parameters and coordinate transforms.
- Camera calibration and projection matrices.
- Epipolar geometry and correspondence.
- Linear triangulation (DLT), reprojection error and cheirality.
- Geometric conditioning: baseline, viewing angle and depth sensitivity.

### Tracking and fusion

- Detection association across cameras versus identity association over time (different problems).
- Nearest-neighbour matching and geometric/reprojection consistency.
- Kalman filtering and state estimation.
- SORT/DeepSORT concepts as optional tracking references.
- Late fusion (fuse positions/detections) versus early/feature-level fusion.

### Distillation

- Teacher/student design and capacity gap.
- Soft targets, temperature and KL-divergence loss.
- Response/logit distillation versus feature distillation.
- Compare accuracy and localization alongside latency, model size and compute.

## 8. Reference-paper reading plan

Use the uploaded papers as sources of methods and evaluation ideas, not as implementation specifications.

| Paper | Read for | Transfer caution |
|---|---|---|
| MV2GF — Multi-view Pedestrian Detection with a Visual Geometric Foundation Model | Multi-view geometric reasoning and visual foundation-model framing. | Pedestrian-specific priors/labels do not automatically transfer to small UAVs. |
| CoIn3D — Revisiting Configuration-Invariant Multi-Camera 3D Object Detection | Multi-camera 3D detection and camera-configuration sensitivity. | Check object assumptions, data requirements and compute before adopting. |
| DCHM — Depth-Consistent Human Modeling for Multiview Detection | Depth consistency and multi-view constraints. | Human-shape modeling is not a drone model; extract only transferable geometric ideas. |
| Faster R-CNN Towards Real-Time Object Detection | Detector architecture and baseline concepts. | Use the paper to understand the detector, not as evidence of this project's performance. |

Suggested reading order: Faster R-CNN first; then CoIn3D for camera configuration; MV2GF for geometric foundation-model concepts; DCHM for depth consistency. For each paper, write down the problem, inputs/outputs, assumptions, loss/objective, metrics, and what can realistically be reproduced in this project window.

## 9. Evaluation plan

### Detection

Report per-camera precision, recall, AP/mAP (where ground-truth image boxes are available), confidence threshold, and inference latency. Keep the evaluation split and preprocessing consistent.

### 3D localization

For valid paired estimates and ground-truth points:

[
e_k = |hat{X}_k - X_k^{GT}|_2
]

Report mean, median, RMSE and percentile position error in clearly stated world units. Include valid-triangulation rate and reprojection error. Break down by distance, viewing angle and occlusion when enough samples exist.

### Tracking

Report trajectory continuity, track fragmentation/missing intervals and position error over time. State the filter and parameters; do not tune on the final evaluation sequence.

### Efficiency and distillation

Measure model size, parameter count, inference latency and FPS on the same hardware and input settings. Compare teacher and student accuracy/localization performance, not speed alone.

### Essential ablations

1. One versus two versus three cameras.
2. Camera baseline or viewing-angle variation.
3. Bounding-box center versus a simulator-projected reference point (for triangulation validation).
4. Raw triangulated position versus filtered trajectory.
5. Teacher versus student (only if distillation is completed).

## 10. Risks and fallback strategies

| Risk | Effect | Response |
|---|---|---|
| CARLA-AIR API differs from assumptions | Setup delay | Inspect installed examples/version; build the smallest scene first. |
| Unsynchronized sensor frames | Invalid correspondences | Use simulation frame IDs/tick synchronization; reject mismatches. |
| Missing/ambiguous detections | Wrong cross-view match | Begin with one drone and controlled motion; gate by geometry and confidence. |
| Box-center parallax/bias | Systematic 3D error | Compare with projected GT reference point; test keypoints/reference-point alternatives. |
| Calibration or transform convention error | Large/biased position error | Validate projections and reprojection on known simulator points. |
| Occlusion or only one valid view | No triangulation | Mark sample invalid; maintain track prediction separately and do not fabricate measurements. |
| Distillation consumes project time | Core incomplete | Defer it; report as future work with a reason. |

## 11. Definition of done

The core project is complete when:
- A repeatable CARLA-AIR scene produces synchronized three-camera observations.
- Intrinsics/extrinsics and coordinate conventions are saved and validated.
- The same existing detector runs on all views with outputs saved.
- Cross-view detections are associated for the controlled single-drone scenario.
- Triangulated 3D positions include reprojection diagnostics and validity checks.
- Position estimates are evaluated against simulator ground truth.
- A temporal trajectory is generated and missing observations are handled explicitly.
- Experiments, metrics, limitations, setup steps and code are documented well enough to reproduce.

Distillation is a stretch deliverable, not a blocker for the core definition of done.

## 12. Engineering log template

```markdown
## YYYY-MM-DD
### Goal
### Work completed
### Evidence (run, commit, file, plot)
### Result / metric
### Failure / blocker
### Decision / assumption changed
### Next task
```

## 13. First-session checklist — 16 December 2026

- [ ] Record OS, GPU, Python, PyTorch and Torchvision versions.
- [ ] Identify CARLA-AIR installation/version and a working example.
- [ ] Run the smallest available simulator scenario.
- [ ] Confirm drone actor transform/ground-truth access.
- [ ] Confirm three camera sensors can be synchronized to one simulation frame.
- [ ] Locate detector checkpoint and document expected preprocessing/class mapping.
- [ ] Create a short engineering log and record blockers.

**Session exit criterion:** know exactly how to spawn the drone, attach/capture one camera, retrieve its frame ID and ground-truth transform, and identify the API path for adding the other two cameras.

## 14. Decision log

| Decision | Rationale | Revisit when |
|---|---|---|
| Reuse one Faster R-CNN checkpoint across all views | Stable baseline; avoids confounding camera comparisons with independent model training. | Baseline is measured and data supports retraining. |
| Geometry-first triangulation | Gives a measurable end-to-end localization baseline before complex fusion. | A reliable core system exists. |
| Box centers as initial image observations | Simple baseline, but known to be view-dependent. | Error analysis shows unacceptable bias. |
| Distillation is conditional | Protects completion of the mandatory multi-view pipeline. | Core milestone and schedule permit it. |
