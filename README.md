# TraffiX---AI-Traffic-Enforcement-System


                  [ Input Video Frame (1920x1080) ]
                                  │
                                  ▼
           ┌──────────────────────────────────────────────┐
           │        Model 1: yolov8s.pt + ByteTrack       │
           │  Detects: 'motorcycle', 'person', 'car' etc. │
           │  Assigns: Track ID (e.g. Bike #1, Bike #2)   │
           └──────────────────────┬───────────────────────┘
                                  │
                                  ▼
           ┌──────────────────────────────────────────────┐
           │             Model 2: best.pt                 │
           │  Classifies: 'helmet' vs 'nohelmet'          │
           └──────────────────────┬───────────────────────┘
                                  │
                                  ▼
           ┌──────────────────────────────────────────────┐
           │       violation_engine.py (Pure Logic)       │
           │  1. No Helmet: nohelmet > helmet?            │
           │  2. Triple Riding: 3 persons on 1 bike?      │
           │  3. Wrong Way: dy trajectory moving wrong?   │
           └──────────────────────┬───────────────────────┘
                                  │
                       Violations Found?
                               ├── NO ──► Next Frame
                               └── YES
                                  │
                                  ▼
           ┌──────────────────────────────────────────────┐
           │            Model 3: Plate.pt                 │
           │  Crops only the motorcycle region            │
           │  Finds the exact (x1, y1, x2, y2) plate box  │
           └──────────────────────┬───────────────────────┘
                                  │
                                  ▼
           ┌──────────────────────────────────────────────┐
           │         Engine 4: EasyOCR + plate_ocr.py     │
           │  - Otsu/Adaptive Thresholding filter         │
           │  - 2-line swapped halves fix                 │
           │  - State Code fix (e.g. HH -> MH)            │
           │  - Output: "KA03MX4521"                      │
           └──────────────────────┬───────────────────────┘
                                  │
                                  ▼
                    [ Legal Challan & Notifications ]
