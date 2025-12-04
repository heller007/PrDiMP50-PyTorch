# Dataset Setup

This directory contains interfaces for tracking datasets. The actual dataset files should be downloaded separately.

## GOT-10k

1. Download GOT-10k dataset from: http://got-10k.aitestunion.com/downloads
2. Extract to `data/got10k/`
3. Structure should be:
   ```
   data/got10k/
   ├── train/
   │   ├── list.txt
   │   └── [video_folders]/
   ├── val/
   │   ├── list.txt
   │   └── [video_folders]/
   └── test/
       ├── list.txt
       └── [video_folders]/
   ```

## OTB-100

1. Download OTB-100 dataset
2. Extract to `data/otb/`
3. Structure should be:
   ```
   data/otb/
   └── [sequence_folders]/
       ├── img/
       └── groundtruth_rect.txt
   ```

## LaSOT

1. Download LaSOT dataset
2. Extract to `data/lasot/`
3. Structure should be:
   ```
   data/lasot/
   └── [category_folders]/
       └── [sequence_folders]/
           ├── img/
           └── groundtruth.txt
   ```

